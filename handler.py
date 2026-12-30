"""RunPod Serverless worker for Resemble AI Chatterbox-Turbo (350M, English, zero-shot voice cloning).

Request (input):
{
  "ref_audio_url":     "https://... (presigned R2 GET URL)",   # or "ref_audio_base64"; > 5 s of clean speech
  "voice":             "default",                              # OR a preset voice instead of your own clip:
                                                               # "default" (model's built-in) or a file name in PRESET_VOICE_DIR
  "script":            [...emotion.json rows...],              # or "srt": "1\n00:00:01,000 --> ..." or "text": "..."
  "options":           {"temperature": 0.8, "speed": 1.25, "return_scene_clips": false, ...},   # see pipeline.DEFAULT_OPTIONS
  "output_upload_url": "https://... (presigned R2 PUT URL)",   # optional: voice_sections.zip or voice.mp3
  "clips_upload_url":  "https://... (presigned R2 PUT URL)",   # optional: scene_clips.zip
  "seed": 1895
}
No transcript of the reference clip is needed. Script rows with an integer `section` field produce
voice_sections.zip (s0.mp3, s1.mp3, ...); otherwise every line is joined into one voice.mp3.

Response (output):
{ "characters": 7612, "audio_seconds": 512.3, "generation_seconds": 410.2, "rtf": 0.80,
  "output_format": "zip" | "mp3", "uploaded": true, ... }   # or "output_base64" when no upload URL
Errors come back as {"error": "..."} so RunPod marks the job FAILED (charge no credits).
"""
import base64
import hashlib
import os
import random
import re
import time
import urllib.request
from collections import OrderedDict

import numpy as np
import runpod
import torch

import pipeline
from pipeline import InputError

MODEL_ID = os.environ.get("MODEL_ID", "ResembleAI/chatterbox-turbo")
MODEL_DIR = os.environ.get("MODEL_DIR", "/models/chatterbox-turbo")
MAX_CHARS = int(os.environ.get("MAX_CHARS_PER_JOB", "20000"))      # ~25 min of speech; protects your GPU bill
MAX_DOWNLOAD_MB = int(os.environ.get("MAX_DOWNLOAD_MB", "25"))
REF_MAX_SEC = float(os.environ.get("REF_MAX_SEC", "10"))
REF_MIN_SEC = 5.0                                                 # Turbo refuses clips of 5 s or less
T3_AUTOCAST = os.environ.get("T3_AUTOCAST", "").lower()           # "bf16" = try bfloat16 for the speech LM
VOICE_DIR = os.environ.get("VOICE_DIR", "/tmp/voices")
PRESET_VOICE_DIR = os.environ.get("PRESET_VOICE_DIR", "/voices")   # preset voices: <name>.mp3/.wav/...
PRESET_EXTENSIONS = (".wav", ".mp3", ".flac", ".m4a", ".ogg")
VOICE_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
MAX_CACHED_VOICES = 32


# ------------------------------------------------------------------------------
# float32 fixes from the notebook: some librosa/numpy stacks hand back float64 audio,
# which crashes prepare_conditionals ("double != float"). Harmless when not needed.
# ------------------------------------------------------------------------------
def apply_float32_patches():
    try:
        import librosa
        from chatterbox.models.s3tokenizer.s3tokenizer import S3Tokenizer
        from chatterbox.models.voice_encoder.voice_encoder import VoiceEncoder
    except Exception as e:  # noqa: BLE001
        print(f"[turbo] float32 patches skipped: {e}", flush=True)
        return
    orig_load, orig_resample = librosa.load, librosa.resample

    def load_f32(*a, **k):
        y, sr = orig_load(*a, **k)
        return np.asarray(y, dtype=np.float32), sr

    librosa.load = load_f32
    librosa.resample = lambda *a, **k: np.asarray(orig_resample(*a, **k), dtype=np.float32)

    orig_ve_forward = VoiceEncoder.forward
    VoiceEncoder.forward = lambda self, mels: orig_ve_forward(self, mels.float())

    orig_log_mel = S3Tokenizer.log_mel_spectrogram

    def log_mel_f32(self, audio, *a, **k):
        if not torch.is_tensor(audio):
            audio = torch.from_numpy(np.asarray(audio))
        audio = audio.float()
        for name in ("_mel_filters", "window"):
            t = getattr(self, name, None)
            if torch.is_tensor(t) and t.dtype != torch.float32:
                setattr(self, name, t.float())
        return orig_log_mel(self, audio, *a, **k)

    S3Tokenizer.log_mel_spectrogram = log_mel_f32


def resolve_model_dir():
    """Baked-in copy first (fastest), then a download (slow, billed)."""
    if os.path.isfile(os.path.join(MODEL_DIR, "t3_turbo_v1.safetensors")):
        return MODEL_DIR
    from huggingface_hub import snapshot_download
    print(f"[turbo] {MODEL_DIR} missing: downloading {MODEL_ID}", flush=True)
    return snapshot_download(repo_id=MODEL_ID)


def enable_t3_autocast(engine):
    """Optional speed-up: run the speech language model (T3) under bfloat16 autocast.
    Off by default; enable with env T3_AUTOCAST=bf16 and compare quality + speed."""
    if T3_AUTOCAST != "bf16" or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        return False
    orig = engine.t3.inference_turbo

    def inference_bf16(*a, **k):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return orig(*a, **k)

    engine.t3.inference_turbo = inference_bf16
    return True


# ------------------------------------------------------------------------------
# Load once per worker (this part of the cold start is billed, so do it only once)
# ------------------------------------------------------------------------------
t0 = time.time()
apply_float32_patches()
from chatterbox.tts_turbo import ChatterboxTurboTTS  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True   # faster fp32 matmuls on Ampere/Ada
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
ENGINE = ChatterboxTurboTTS.from_local(resolve_model_dir(), DEVICE)
SAMPLE_RATE = ENGINE.sr
GPU_NAME = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu"
BF16 = enable_t3_autocast(ENGINE)
DEFAULT_CONDS = ENGINE.conds   # the model's built-in voice (conds.pt), used for voice "default"
VOICE_CACHE = OrderedDict()   # sha256 of the reference file -> Conditionals (encoded voice)
os.makedirs(VOICE_DIR, exist_ok=True)
print(f"[turbo] model loaded in {time.time() - t0:.1f}s (device {GPU_NAME}, sr={SAMPLE_RATE}, "
      f"t3 bf16={BF16})", flush=True)


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(seed)


def download(url):
    if not str(url).startswith(("https://", "http://")):
        raise InputError("ref_audio_url must be an http(s) URL.")
    req = urllib.request.Request(url, headers={"User-Agent": "chatterbox-turbo-worker"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read(MAX_DOWNLOAD_MB * 1024 * 1024 + 1)
    if len(data) > MAX_DOWNLOAD_MB * 1024 * 1024:
        raise InputError(f"Reference audio is larger than {MAX_DOWNLOAD_MB} MB.")
    return data


def upload(url, data, content_type):
    req = urllib.request.Request(url, data=data, method="PUT", headers={"Content-Type": content_type})
    with urllib.request.urlopen(req, timeout=300) as r:
        if r.status >= 300:
            raise RuntimeError(f"Upload failed with HTTP {r.status}")


def list_preset_voices(folder=None):
    """Names usable as input "voice": "default" + every audio file in PRESET_VOICE_DIR."""
    folder = folder or PRESET_VOICE_DIR
    names = set()
    if os.path.isdir(folder):
        for f in os.listdir(folder):
            name, ext = os.path.splitext(f)
            if ext.lower() in PRESET_EXTENSIONS and VOICE_NAME.match(name.lower()):
                names.add(name.lower())
    return ["default"] + sorted(names - {"default"})


def read_preset_voice(name):
    """Preset voice name -> raw audio bytes, or None for the built-in "default" voice."""
    name = str(name).strip().lower()
    if name == "default":
        if DEFAULT_CONDS is None:
            raise InputError("This model has no built-in default voice: pick another 'voice'.")
        return None
    if not VOICE_NAME.match(name):
        raise InputError("'voice' must be a preset name (a-z, 0-9, - and _).")
    if os.path.isdir(PRESET_VOICE_DIR):
        for f in sorted(os.listdir(PRESET_VOICE_DIR)):   # case-insensitive match (Linux file names are not)
            stem, ext = os.path.splitext(f)
            if stem.lower() == name and ext.lower() in PRESET_EXTENSIONS:
                with open(os.path.join(PRESET_VOICE_DIR, f), "rb") as fh:
                    return fh.read()
    raise InputError(f"Unknown voice '{name}'. Available: {', '.join(list_preset_voices())}")


def load_voice(job_input):
    """Encodes the reference voice once per file (cached by content hash on a warm worker).
    Returns (reference seconds, was_cached)."""
    own = job_input.get("ref_audio_url") or job_input.get("ref_audio_base64")
    if job_input.get("voice") and own:
        raise InputError("Give either 'voice' (a preset) or your own clip ('ref_audio_url' / 'ref_audio_base64'), not both.")
    if job_input.get("voice"):
        raw = read_preset_voice(job_input["voice"])
        if raw is None:                       # built-in voice: nothing to encode
            ENGINE.conds = DEFAULT_CONDS
            return 0.0, True
    elif job_input.get("ref_audio_url"):
        raw = download(job_input["ref_audio_url"])
    elif job_input.get("ref_audio_base64"):
        try:
            raw = base64.b64decode(job_input["ref_audio_base64"], validate=False)
        except Exception:  # noqa: BLE001
            raise InputError("ref_audio_base64 is not valid base64.") from None
        if len(raw) > MAX_DOWNLOAD_MB * 1024 * 1024:
            raise InputError(f"Reference audio is larger than {MAX_DOWNLOAD_MB} MB.")
    else:
        raise InputError("Give a 'voice' (preset name, e.g. \"default\") or your own clip: "
                         "'ref_audio_url' or 'ref_audio_base64' (5-10 s of clean speech).")

    digest = hashlib.sha256(raw).hexdigest()[:24]
    if digest in VOICE_CACHE:
        VOICE_CACHE.move_to_end(digest)
        ENGINE.conds = VOICE_CACHE[digest]["conds"]
        return VOICE_CACHE[digest]["seconds"], True

    src = os.path.join(VOICE_DIR, f"{digest}.src")
    wav = os.path.join(VOICE_DIR, f"{digest}.wav")
    with open(src, "wb") as f:
        f.write(raw)
    try:
        seconds = pipeline.prepare_reference_audio(src, wav, max_seconds=REF_MAX_SEC, sr=SAMPLE_RATE)
        if seconds <= REF_MIN_SEC:
            raise InputError(f"Reference audio is only {seconds:.1f} s: Turbo needs more than "
                             f"{REF_MIN_SEC:.0f} s of speech (8-10 s works best).")
        with torch.inference_mode():
            ENGINE.prepare_conditionals(wav)
    finally:
        for p in (src, wav):
            if os.path.exists(p):
                os.remove(p)
    VOICE_CACHE[digest] = {"conds": ENGINE.conds, "seconds": seconds}
    while len(VOICE_CACHE) > MAX_CACHED_VOICES:   # keep GPU memory bounded
        VOICE_CACHE.popitem(last=False)
    return seconds, False


def make_synth(opts):
    def synth(text):
        with torch.inference_mode():
            wav = ENGINE.generate(text, temperature=opts["temperature"], top_p=opts["top_p"],
                                  top_k=opts["top_k"], repetition_penalty=opts["repetition_penalty"])
        return wav.squeeze().float().cpu().numpy().astype(np.float32)
    return synth


# ------------------------------------------------------------------------------
# Handler
# ------------------------------------------------------------------------------
def handler(job):
    job_input = job.get("input") or {}
    try:
        if not isinstance(job_input, dict):
            raise InputError("'input' must be an object.")
        opts = pipeline.resolve_options(job_input.get("options"))
        language = str(job_input.get("language", "English"))
        if language.lower() not in ("english", "en"):
            raise InputError("Chatterbox Turbo speaks English only.")
        try:
            seed = int(job_input.get("seed", 1895))
        except (TypeError, ValueError):
            raise InputError("'seed' must be an integer.") from None

        segments, has_sections = pipeline.build_segments(job_input, opts)
        characters = pipeline.count_billable_characters(segments)
        if characters > MAX_CHARS:
            raise InputError(f"Script has {characters} characters; the limit per job is {MAX_CHARS}.")

        ref_seconds, voice_cached = load_voice(job_input)

        seed_everything(seed)
        t_start = time.time()
        generated = pipeline.generate_all(segments, make_synth(opts), SAMPLE_RATE, opts)
        scaled = pipeline.common_gain(generated)
        if has_sections:
            data, sections, audio_seconds = pipeline.voice_sections_zip(segments, scaled, SAMPLE_RATE, opts)
            fmt, content_type = "zip", "application/zip"
        else:
            data, audio_seconds = pipeline.full_mp3(scaled, SAMPLE_RATE, opts)
            sections, fmt, content_type = {}, "mp3", "audio/mpeg"
        clips = pipeline.scene_clips_zip(segments, scaled, SAMPLE_RATE, opts) if opts["return_scene_clips"] else None
        gen_seconds = time.time() - t_start

        result = {
            "characters": characters,
            "segments": len(segments),
            "sections": sections,
            "audio_seconds": round(audio_seconds, 2),
            "generation_seconds": round(gen_seconds, 2),
            "rtf": round(gen_seconds / max(audio_seconds, 1e-6), 3),
            "ref_seconds": round(ref_seconds, 2),
            "voice_cached": voice_cached,
            "voice": str(job_input.get("voice") or "own clip").lower(),
            "speed": opts["speed"],
            "output_format": fmt,
            "gpu": GPU_NAME,
            "t3_bf16": BF16,
        }
        if job_input.get("output_upload_url"):
            upload(job_input["output_upload_url"], data, content_type)
            result["uploaded"] = True
        else:
            result["output_base64"] = base64.b64encode(data).decode()
        if clips is not None:
            if job_input.get("clips_upload_url"):
                upload(job_input["clips_upload_url"], clips, "application/zip")
                result["clips_uploaded"] = True
            else:
                result["clips_zip_base64"] = base64.b64encode(clips).decode()

        print(f"[turbo] job done: {characters} chars, {len(segments)} lines, {audio_seconds:.1f}s audio "
              f"in {gen_seconds:.1f}s (RTF {result['rtf']}, voice cached={voice_cached})", flush=True)
        return result

    except InputError as e:
        return {"error": str(e)}
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"error": "GPU out of memory: try a shorter script or lower max_chars_per_call."}
    except Exception as e:  # noqa: BLE001 - report anything else as a failed job
        return {"error": f"{type(e).__name__}: {e}"}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
