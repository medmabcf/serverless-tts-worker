r"""Chatterbox Turbo on Modal: same container and same code as the RunPod worker.

The image is built from the SAME Dockerfile (model baked in), and every job goes through the SAME
`handler.handler()` as on RunPod, so both platforms give identical results and errors.

One-time setup (PowerShell, in this folder; project venv, never the global Python):
    cd serverless-tts-worker
    python -m venv .venv
    .\.venv\Scripts\python -m pip install modal
    .\.venv\Scripts\modal setup          # opens the browser to log in

Make one voiceover (builds the image the first time, ~15-25 min; cached afterwards):
    .\.venv\Scripts\modal run modal_app.py --voice my_voice.mp3 --script MyVideo.emotion.json
    .\.venv\Scripts\modal run modal_app.py --voice my_voice.mp3 --script subtitles.srt --clips
    .\.venv\Scripts\modal run modal_app.py --voice my_voice.mp3 --script MyVideo.emotion.json --options '{"temperature": 0.7}'

Preset voice instead of your own clip, and speed (1.25 = 25% faster):
    .\.venv\Scripts\modal run modal_app.py --preset default --script MyVideo.emotion.json --speed 1.25

Web API with tokens (any PC with the URL + a token can use it; see API.md):
    .\.venv\Scripts\modal secret create chatterbox-api-keys API_KEYS="me:<long random token>,friend:<another one>"
    .\.venv\Scripts\modal deploy modal_app.py
    .\.venv\Scripts\modal volume put chatterbox-voices narrator.mp3 /narrator.mp3    # add a preset voice
"""
import base64
import json
import os
import time

import modal

GPU = os.environ.get("MODAL_GPU", "L4")          # L4 24 GB, ~$0.000222/s. Alternatives: "T4" (cheaper, slower), "A10"
PRICE_PER_SEC = {"T4": 0.000164, "L4": 0.000222, "A10": 0.000306}   # check modal.com/pricing

image = modal.Image.from_dockerfile("Dockerfile", context_dir=os.path.dirname(os.path.abspath(__file__)))
app = modal.App("chatterbox-turbo-tts", image=image)

# Preset voices: one 5-10 s clip per voice (<name>.mp3/.wav/...), usable as input "voice": "<name>".
voices_volume = modal.Volume.from_name("chatterbox-voices", create_if_missing=True)


# Usage log: one small JSON file per call in a Modal Volume shared by all models.
# Recorded here (server side), so every caller is counted. No lyrics, text or audio is stored.
usage_volume = modal.Volume.from_name("ai-usage", create_if_missing=True)


def record_usage(function, started, out, load_seconds=0.0, gpu=True, cpu=0.125, memory_gib=0.125, caller=""):
    """Never lets a logging problem fail a paid job."""
    try:
        import datetime
        import json
        import subprocess
        import uuid

        seconds = time.time() - started
        name = "cpu"
        if gpu:
            name = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                  capture_output=True, text=True).stdout.strip() or "unknown"
        now = datetime.datetime.now(datetime.timezone.utc)
        row = {"time": now.isoformat(timespec="seconds"), "app": "chatterbox-turbo-tts", "function": function, "gpu": name,
               "seconds": round(seconds, 1), "load_seconds": round(load_seconds, 1),
               "cpu": cpu, "memory_gib": memory_gib, "caller": caller,
               "status": "error" if "error" in out else "ok", "error": str(out.get("error", ""))[:300]}
        for key in ("audio_seconds", "characters", "generation_seconds", "rtf"):
            row[key] = out.get(key)
        folder = f"/usage/chatterbox-turbo-tts/{now:%Y-%m-%d}"
        os.makedirs(folder, exist_ok=True)
        with open(f"{folder}/{now:%H%M%S}-{uuid.uuid4().hex[:8]}.json", "w") as f:
            json.dump(row, f)
        usage_volume.commit()
        print(f"usage recorded in {time.time() - started - seconds:.2f} s")
    except Exception as e:
        print(f"usage log failed: {e}")


@app.cls(
    gpu=GPU,
    volumes={"/usage": usage_volume, "/voices": voices_volume},
    timeout=1800,            # a stuck job can't run up the bill (same as the RunPod execution timeout)
    scaledown_window=10,     # seconds a container stays up after a job (RunPod idle timeout equivalent)
    min_containers=0,        # scale to zero: $0 when idle
    max_containers=1,        # raise when several users overlap
    env={"MAX_CHARS_PER_JOB": "20000", "PRESET_VOICE_DIR": "/voices"},
)
class Turbo:
    @modal.enter()
    def load(self):
        import sys
        started = time.time()
        sys.path.insert(0, "/app")
        import handler            # loads the model once per container, like on RunPod
        self.handler = handler
        self.load_seconds = time.time() - started

    @modal.method()
    def run(self, job_input: dict, caller: str = "cli") -> dict:
        started = time.time()
        if isinstance(job_input, dict) and job_input.get("voice"):
            try:
                voices_volume.reload()       # see preset voices added after this container started
            except Exception as e:  # noqa: BLE001
                print(f"voices reload skipped: {e}")
        out = self.handler.handler({"input": job_input})
        record_usage("Turbo", started, out, self.load_seconds, caller=caller)
        self.load_seconds = 0.0
        return out


# ------------------------------------------------------------------------------
# Web API: token-protected HTTP endpoints, for any PC or program (see API.md).
# Runs on a tiny CPU container; the GPU (Turbo) only starts when a job is sent.
# Tokens live in the Modal secret "chatterbox-api-keys": API_KEYS="name1:token1,name2:token2".
# ------------------------------------------------------------------------------
api_image = modal.Image.debian_slim(python_version="3.11").pip_install("fastapi[standard]==0.115.12")
MAX_BODY_MB = 40
API_VOICE_DIR = "/voices"


@app.function(image=api_image, volumes={"/voices": voices_volume},
              secrets=[modal.Secret.from_name("chatterbox-api-keys")],
              cpu=0.25, memory=256, min_containers=0, scaledown_window=60, timeout=120)
@modal.concurrent(max_inputs=50)
@modal.asgi_app(label="chatterbox-api")
def api():
    import hmac
    import re

    from fastapi import Depends, FastAPI, Header, HTTPException, Request

    keys = {}
    for pair in os.environ.get("API_KEYS", "").split(","):
        name, _, token = pair.strip().partition(":")
        if name and len(token) >= 16:         # short tokens are refused: too easy to guess
            keys[token] = name

    def caller(authorization: str = Header(default="")) -> str:
        token = authorization.removeprefix("Bearer ").strip()
        for known, name in keys.items():
            if token and hmac.compare_digest(token, known):
                return name
        raise HTTPException(401, "Missing or wrong token: send header 'Authorization: Bearer <token>'.")

    web = FastAPI(title="Chatterbox Turbo TTS", version="1.0")

    @web.get("/voices")
    def voices(who: str = Depends(caller)):
        """Preset voices usable as "voice": "<name>" (no clip upload needed)."""
        voices_volume.reload()
        names = {os.path.splitext(f)[0].lower() for f in os.listdir(API_VOICE_DIR)
                 if f.lower().endswith((".wav", ".mp3", ".flac", ".m4a", ".ogg"))}
        return {"voices": ["default"] + sorted(n for n in names if n != "default")}

    @web.post("/jobs")
    async def create_job(request: Request, who: str = Depends(caller)):
        """Body = the worker input (see API.md). Returns a job_id at once; poll GET /jobs/{job_id}."""
        body = await request.body()
        if len(body) > MAX_BODY_MB * 1024 * 1024:
            raise HTTPException(413, f"Request is larger than {MAX_BODY_MB} MB.")
        try:
            job_input = json.loads(body)
        except ValueError:
            raise HTTPException(400, "Body must be JSON.") from None
        if not isinstance(job_input, dict):
            raise HTTPException(400, "Body must be a JSON object.")
        call = await Turbo().run.spawn.aio(job_input, who)
        return {"job_id": call.object_id, "status": "queued"}

    @web.get("/jobs/{job_id}")
    async def get_job(job_id: str, who: str = Depends(caller)):
        """status: running | done | failed. When done, the audio is in output_base64."""
        if not re.fullmatch(r"fc-[A-Za-z0-9]{10,40}", job_id):
            raise HTTPException(404, "Unknown job_id.")
        try:
            out = await modal.FunctionCall.from_id(job_id).get.aio(timeout=0)
        except TimeoutError:                  # Python's own TimeoutError = not finished yet
            return {"job_id": job_id, "status": "running"}
        except modal.exception.OutputExpiredError:
            raise HTTPException(410, "Result expired: run the job again.") from None
        except modal.exception.NotFoundError:
            raise HTTPException(404, "Unknown job_id.") from None
        except Exception as e:  # noqa: BLE001 - the GPU job crashed or ran past its timeout
            return {"job_id": job_id, "status": "failed", "error": f"{type(e).__name__}: {e}"[:300]}
        if "error" in out:
            return {"job_id": job_id, "status": "failed", "error": out["error"]}
        return {"job_id": job_id, "status": "done", **out}

    @web.get("/health")
    def health():
        return {"ok": True, "tokens_configured": len(keys)}

    return web


@app.local_entrypoint()
def main(script: str, voice: str = "", preset: str = "", speed: float = 1.0, clips: bool = False,
         options: str = "{}", out_dir: str = "."):
    """Runs on your PC: sends your voice clip (--voice) or a preset name (--preset) + the script,
    saves voice_sections.zip (or voice.mp3)."""
    opts = json.loads(options)
    if clips:
        opts["return_scene_clips"] = True
    if speed != 1.0:
        opts["speed"] = speed
    if bool(voice) == bool(preset):
        raise SystemExit("Give either --voice <your clip.mp3> or --preset <name> (e.g. default).")
    job = {"options": opts}
    if preset:
        job["voice"] = preset
    else:
        with open(voice, "rb") as f:
            job["ref_audio_base64"] = base64.b64encode(f.read()).decode()
    with open(script, encoding="utf-8-sig") as f:
        text = f.read()
    key = "srt" if script.lower().endswith(".srt") else "script" if script.lower().endswith((".json", ".csv")) else "text"
    job[key] = text

    t0 = time.time()
    out = Turbo().run.remote(job)
    wall = time.time() - t0
    if "error" in out:
        raise SystemExit(f"Error: {out['error']}")

    os.makedirs(out_dir, exist_ok=True)
    name = os.path.join(out_dir, "voice_sections.zip" if out["output_format"] == "zip" else "voice.mp3")
    with open(name, "wb") as f:
        f.write(base64.b64decode(out.pop("output_base64")))
    print(f"Saved {name}")
    if "clips_zip_base64" in out:
        clips_path = os.path.join(out_dir, "scene_clips.zip")
        with open(clips_path, "wb") as f:
            f.write(base64.b64decode(out.pop("clips_zip_base64")))
        print(f"Saved {clips_path}")
    for k, v in out.items():
        print(f"  {k}: {v}")

    price = PRICE_PER_SEC.get(GPU, PRICE_PER_SEC["L4"])
    print(f"\nWall time {wall:.0f}s (includes cold start + model load). "
          f"GPU cost about ${wall * price:.4f} at ${price}/s on {GPU} (+ small CPU/RAM charge); "
          f"exact figure on modal.com -> Usage.")
    print(f"Cost per minute of audio: ${wall * price / max(out['audio_seconds'] / 60, 1e-6):.4f}")
