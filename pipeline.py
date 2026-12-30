"""Script parsing, synthesis loop and section/zip export for the Chatterbox Turbo worker.

Ported from chatterbox_turbo_tts_voice_clone_srt.ipynb (Steps 3, 5, 6, 7). Nothing in here
imports torch, so it can be tested without a GPU: the model is passed in as
`synth_fn(text) -> float32 numpy array` (one call per chunk of at most max_chars_per_call).
"""
import csv
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile

import numpy as np
import soundfile as sf

FFMPEG = os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg") or "ffmpeg"

# ------------------------------------------------------------------------------
# Defaults (every one can be overridden per request in input["options"])
# ------------------------------------------------------------------------------
DEFAULT_OPTIONS = {
    "temperature": 0.8,            # lower = steadier and closer to the voice
    "top_p": 0.95,
    "top_k": 1000,
    "repetition_penalty": 1.2,
    "max_chars_per_call": 280,     # longer lines are split at sentence ends
    "chunk_gap_seconds": 0.12,     # silence between split chunks of one line
    "trim_silence": True,          # cut silence at the start/end of each line
    "apply_pace": True,            # slow / fast lines are time-stretched (pitch kept)
    "merge_into_sentences": True,  # .srt only: join 2-3 word chunks into sentences
    "line_gap_seconds": 0.25,      # pause between two lines inside a section
    "mp3_bitrate": "192k",
    "return_scene_clips": False,   # also return scene_clips.zip (one MP3 per line)
    "speed": 1.0,                  # whole voice faster/slower, pitch kept: 1.25 = 25% faster, 0.9 = slower
}

# (min, max, type) for numeric options
OPTION_LIMITS = {
    "temperature": (0.05, 2.0, float),
    "top_p": (0.05, 1.0, float),
    "top_k": (1, 2000, int),
    "repetition_penalty": (1.0, 2.0, float),
    "max_chars_per_call": (80, 400, int),
    "chunk_gap_seconds": (0.0, 2.0, float),
    "line_gap_seconds": (0.0, 5.0, float),
    "speed": (0.5, 2.0, float),
}
ALLOWED_BITRATES = {"96k", "128k", "160k", "192k", "256k"}

PACE_RATE = {"slow": 0.92, "normal": 1.0, "fast": 1.08}   # < 1 = slower
SENTENCE_END = (".", "!", "?", "…")
TURBO_TAGS = ("laugh", "chuckle", "sigh", "gasp", "cough", "clear throat", "sniff", "groan", "shush")


class InputError(ValueError):
    """Bad request content: returned to the caller as an error, no credits charged."""


def resolve_options(user_opts):
    if user_opts is None:
        user_opts = {}
    if not isinstance(user_opts, dict):
        raise InputError("'options' must be an object.")
    opts = dict(DEFAULT_OPTIONS)
    for key, value in user_opts.items():
        if key not in DEFAULT_OPTIONS:
            raise InputError(f"Unknown option '{key}'. Allowed: {sorted(DEFAULT_OPTIONS)}")
        if key in OPTION_LIMITS:
            lo, hi, typ = OPTION_LIMITS[key]
            try:
                value = typ(value)
            except (TypeError, ValueError):
                raise InputError(f"Option '{key}' must be a number.") from None
            if not lo <= value <= hi:
                raise InputError(f"Option '{key}' must be between {lo} and {hi}.")
        elif key == "mp3_bitrate":
            if value not in ALLOWED_BITRATES:
                raise InputError(f"mp3_bitrate must be one of {sorted(ALLOWED_BITRATES)}")
        else:
            value = bool(value)
        opts[key] = value
    return opts


# ------------------------------------------------------------------------------
# Parsing (notebook Step 5)
# ------------------------------------------------------------------------------
def to_seconds(value):
    """'1:01.23', '00:01:01,230', '61.23' or 61.23 -> seconds."""
    if isinstance(value, (int, float)):
        return float(value)
    parts = str(value).strip().replace(",", ".").split(":")
    return sum(float(p) * 60 ** i for i, p in enumerate(reversed(parts)))


def clean_text(text):
    text = re.sub(r"<[^>]+>", "", text)
    # keep Turbo sound tags like [laugh], drop other [..] cues like [Music]
    text = re.sub(r"\[([^\]]*)\]", lambda m: f"[{m.group(1).strip().lower()}]"
                  if m.group(1).strip().lower() in TURBO_TAGS else "", text)
    text = re.sub(r"\([^)]*\)", "", text)
    return " ".join(text.split())


_SRT_BLOCK = re.compile(
    r"(\d+)\s*\n"
    r"(\d{1,2}:\d{2}:\d{2}[,\.]\d{1,3})\s*-->\s*(\d{1,2}:\d{2}:\d{2}[,\.]\d{1,3})[^\n]*\n"
    r"([\s\S]*?)(?=\n\s*\n|\Z)"
)


def parse_srt(raw_text):
    raw_text = raw_text.replace("\r\n", "\n").replace("\r", "\n").lstrip("﻿")
    cues = []
    for m in _SRT_BLOCK.finditer(raw_text.strip()):
        text = clean_text(m.group(4).strip())
        if text:
            cues.append({"index": int(m.group(1)), "start_s": to_seconds(m.group(2)),
                         "end_s": to_seconds(m.group(3)), "text": text, "pace": "normal", "section": None})
    return cues


def _as_section(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():   # CSV gives strings
        return int(value.strip())
    return None


def parse_script(rows):
    """emotion.json rows (list, {"scenes": [...]}, or a JSON/CSV string) -> cue dicts."""
    if isinstance(rows, str):
        raw = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", rows.strip().lstrip("﻿"))
        try:
            rows = json.loads(raw)
        except json.JSONDecodeError:
            rows = list(csv.DictReader(io.StringIO(raw)))
    if isinstance(rows, dict):
        rows = rows.get("scenes", [])
    if not isinstance(rows, list):
        raise InputError("'script' must be a list of rows or {\"scenes\": [...]}.")
    cues = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        text = clean_text(" ".join(str(row.get("text") or "").split()))
        if not text or not str(row.get("start", "")).strip():
            continue
        try:
            s = to_seconds(row["start"])
            e = (to_seconds(row["end"]) if str(row.get("end", "")).strip()
                 else s + to_seconds(row.get("seconds") or 3.0))
        except ValueError:
            continue
        pace = str(row.get("pace") or "normal").strip().lower()
        cues.append({"index": row.get("scene") or i + 1, "start_s": s, "end_s": max(e, s + 0.1),
                     "text": text, "pace": pace if pace in PACE_RATE else "normal",
                     "section": _as_section(row.get("section"))})
    return sorted(cues, key=lambda c: c["start_s"])


def parse_plain_text(text):
    """Plain text -> one line per paragraph, read back to back."""
    paras = [clean_text(p) for p in re.split(r"\n\s*\n", text.replace("\r\n", "\n"))]
    return [{"index": i + 1, "start_s": float(i), "end_s": float(i) + 0.1, "text": p,
             "pace": "normal", "section": None} for i, p in enumerate(paras) if p]


def merge_cues_into_sentences(cues, max_gap_s=0.35, max_len_s=15.0):
    merged = []
    for c in cues:
        if merged:
            m = merged[-1]
            ends = m["text"].rstrip().rstrip("\"'”’)]").endswith(SENTENCE_END)
            if not ends and c["start_s"] - m["end_s"] <= max_gap_s and c["end_s"] - m["start_s"] <= max_len_s:
                m["text"] = f'{m["text"]} {c["text"]}'
                m["end_s"] = c["end_s"]
                continue
        merged.append(dict(c))
    return merged


def build_segments(job_input, opts):
    """Returns (segments, has_sections)."""
    if job_input.get("script"):
        cues, is_srt = parse_script(job_input["script"]), False
    elif job_input.get("srt"):
        if not isinstance(job_input["srt"], str):
            raise InputError("'srt' must be the SRT file content as text.")
        cues, is_srt = parse_srt(job_input["srt"]), True
    elif job_input.get("text"):
        if not isinstance(job_input["text"], str):
            raise InputError("'text' must be a string.")
        cues, is_srt = parse_plain_text(job_input["text"]), False
    else:
        raise InputError("Give one of: 'script' (emotion.json rows), 'srt' (SRT text) or 'text'.")
    if not cues:
        raise InputError("No speakable lines found in the input.")
    if is_srt and opts["merge_into_sentences"]:
        cues = merge_cues_into_sentences(cues)
    has_sections = all(isinstance(c.get("section"), int) for c in cues)
    return cues, has_sections


def count_billable_characters(segments):
    """What the website charges: 1 credit per character actually spoken."""
    return sum(len(s["text"]) for s in segments)


def split_text(text, max_chars):
    chunks, cur = [], ""
    for s in re.split(r"(?<=[.!?…])\s+", text.strip()):
        if cur and len(cur) + 1 + len(s) > max_chars:
            chunks.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        chunks.append(cur)
    # a single sentence longer than max_chars: cut at the last space before the limit
    out = []
    for c in chunks:
        while len(c) > max_chars:
            cut = c.rfind(" ", 0, max_chars)
            cut = cut if cut > max_chars // 2 else max_chars
            out.append(c[:cut].strip())
            c = c[cut:].strip()
        if c:
            out.append(c)
    return out


# ------------------------------------------------------------------------------
# Audio helpers
# ------------------------------------------------------------------------------
def prepare_reference_audio(src_path, dst_path, max_seconds=10.0, sr=24000):
    """Any audio file -> mono WAV at `sr`, at most max_seconds long. Returns duration (s)."""
    r = subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", src_path, "-t", str(max_seconds),
                        "-ac", "1", "-ar", str(sr), dst_path], capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(dst_path):
        raise InputError(f"Could not read the reference audio: {r.stderr.strip()[:200]}")
    return sf.info(dst_path).duration


def trim_silence(wav, sr, thresh_db=-40.0, pad_ms=60):
    frame = max(1, int(sr * 0.02))
    n = len(wav) // frame
    if n == 0:
        return wav
    rms = np.sqrt(np.mean(wav[:n * frame].reshape(n, frame) ** 2, axis=1) + 1e-12)
    voiced = np.where(20 * np.log10(rms / (rms.max() + 1e-12)) > thresh_db)[0]
    if len(voiced) == 0:
        return wav
    pad = int(sr * pad_ms / 1000)
    return wav[max(0, voiced[0] * frame - pad):min(len(wav), (voiced[-1] + 1) * frame + pad)]


def time_stretch(wav, sr, rate):
    """FFmpeg atempo (pitch kept). rate > 1 = faster."""
    rate = float(min(max(rate, 0.5), 2.0))
    if abs(rate - 1.0) <= 0.001:
        return wav
    with tempfile.TemporaryDirectory() as td:
        src, dst = os.path.join(td, "in.wav"), os.path.join(td, "out.wav")
        sf.write(src, wav, sr)
        r = subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", src,
                            "-filter:a", f"atempo={rate:.4f}", dst], capture_output=True)
        if r.returncode != 0 or not os.path.exists(dst):
            return wav
        out, _ = sf.read(dst, dtype="float32")
    return out if out.ndim == 1 else out.mean(axis=1)


def encode_mp3(wav, sr, bitrate="192k"):
    with tempfile.TemporaryDirectory() as td:
        src, dst = os.path.join(td, "a.wav"), os.path.join(td, "a.mp3")
        sf.write(src, wav, sr)
        r = subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", src,
                            "-codec:a", "libmp3lame", "-b:a", bitrate, dst], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"MP3 encoding failed: {r.stderr[:200]}")
        with open(dst, "rb") as f:
            return f.read()


# ------------------------------------------------------------------------------
# Generation (notebook Steps 4 + 6)
# ------------------------------------------------------------------------------
def synth_line(text, synth_fn, sr, opts):
    """Speaks one line, splitting it into chunks the model handles well."""
    gap = np.zeros(int(opts["chunk_gap_seconds"] * sr), dtype=np.float32)
    pieces = []
    for chunk in split_text(text, opts["max_chars_per_call"]):
        pieces += [np.asarray(synth_fn(chunk), dtype=np.float32).reshape(-1), gap]
    return np.concatenate(pieces[:-1]) if pieces else np.zeros(0, dtype=np.float32)


def generate_all(segments, synth_fn, sr, opts):
    """Speaks every segment once (natural speech, no timeline fitting). Same order as segments."""
    out = []
    for seg in segments:
        wav = synth_line(seg["text"], synth_fn, sr, opts)
        if opts["trim_silence"]:
            wav = trim_silence(wav, sr)
        rate = opts["speed"] * (PACE_RATE.get(seg.get("pace", "normal"), 1.0) if opts["apply_pace"] else 1.0)
        wav = time_stretch(wav, sr, rate)   # no-op at 1.0
        out.append(np.asarray(wav, dtype=np.float32))
    return out


# ------------------------------------------------------------------------------
# Outputs (notebook Step 7)
# ------------------------------------------------------------------------------
def common_gain(generated):
    """One gain for every file, so the joined voice keeps a steady volume."""
    peak = max((float(np.max(np.abs(w))) for w in generated if len(w)), default=1.0) or 1.0
    return [(w * (0.95 / peak)).astype(np.float32) for w in generated]


def _join(wavs, sr, gap_seconds):
    gap = np.zeros(int(gap_seconds * sr), dtype=np.float32)
    parts = []
    for i, w in enumerate(wavs):
        if i:
            parts.append(gap)
        parts.append(w)
    return np.concatenate(parts) if parts else np.zeros(1, dtype=np.float32)


def voice_sections_zip(segments, scaled, sr, opts):
    """s0.mp3, s1.mp3, ...: each video section's lines joined back to back.
    Returns (zip bytes, {section: seconds}, total seconds)."""
    by_section = {}
    for seg, wav in zip(segments, scaled):   # segments are in time order
        by_section.setdefault(seg["section"], []).append(wav)
    buf, durations = io.BytesIO(), {}
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:   # MP3 is already compressed
        for sec in sorted(by_section):
            joined = _join(by_section[sec], sr, opts["line_gap_seconds"])
            durations[f"s{sec}"] = round(len(joined) / sr, 2)
            z.writestr(f"s{sec}.mp3", encode_mp3(joined, sr, opts["mp3_bitrate"]))
    return buf.getvalue(), durations, sum(durations.values())


def full_mp3(scaled, sr, opts):
    """No `section` field: every line joined into one MP3. Returns (mp3 bytes, seconds)."""
    joined = _join(scaled, sr, opts["line_gap_seconds"])
    return encode_mp3(joined, sr, opts["mp3_bitrate"]), len(joined) / sr


def clip_name(seg, k):
    name = str(seg.get("index", "")).strip()
    if re.fullmatch(r"s\d+\w*", name):
        return name
    if name.isdigit():
        return f"s{int(name):02d}"
    return f"s{k + 1:02d}"


def scene_clips_zip(segments, scaled, sr, opts):
    """One MP3 per line, named like the `scene` field (backup output)."""
    buf, used = io.BytesIO(), set()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for k, (seg, wav) in enumerate(zip(segments, scaled)):
            name = clip_name(seg, k)
            if name in used:
                name = f"{name}_{k + 1}"
            used.add(name)
            z.writestr(f"{name}.mp3", encode_mp3(wav, sr, opts["mp3_bitrate"]))
    return buf.getvalue()
