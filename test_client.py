"""Send your voice + script to the RunPod endpoint and save the result.

Usage (Windows PowerShell):
    pip install requests
    $env:RUNPOD_API_KEY = "rpa_..."
    $env:RUNPOD_ENDPOINT_ID = "abc123xyz"
    python test_client.py my_voice.mp3 MyVideo.emotion.json            # -> voice_sections.zip
    python test_client.py my_voice.mp3 subtitles.srt --clips           # -> voice.mp3 + scene_clips.zip

Optional settings: --temperature 0.7  (any key of pipeline.DEFAULT_OPTIONS as --key value)

It prints the timing figures (rtf, generation_seconds) and the RunPod billed time, so you can
compare the real cost. Run it twice: cold start, then warm.
"""
import base64
import json
import os
import sys
import time

import requests

API_KEY = os.environ["RUNPOD_API_KEY"]
ENDPOINT = os.environ["RUNPOD_ENDPOINT_ID"]
BASE = f"https://api.runpod.ai/v2/{ENDPOINT}"
HEADERS = {"Authorization": f"Bearer {API_KEY}"}
PRICE_PER_SEC = float(os.environ.get("GPU_PRICE_PER_SEC", "0.000161"))   # 16 GB flex worker


def parse_args(argv):
    if len(argv) < 2:
        print(__doc__)
        sys.exit(1)
    voice, script, opts = argv[0], argv[1], {}
    rest = argv[2:]
    i = 0
    while i < len(rest):
        key = rest[i].lstrip("-").replace("-", "_")
        if key == "clips":
            opts["return_scene_clips"] = True
            i += 1
            continue
        value = rest[i + 1]
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            pass
        opts[key] = value
        i += 2
    return voice, script, opts


def main(argv):
    voice_path, script_path, opts = parse_args(argv)
    with open(voice_path, "rb") as f:
        payload = {"input": {"ref_audio_base64": base64.b64encode(f.read()).decode(), "options": opts}}
    with open(script_path, encoding="utf-8-sig") as f:
        script = f.read()
    if script_path.lower().endswith(".srt"):
        payload["input"]["srt"] = script
    elif script_path.lower().endswith((".json", ".csv")):
        payload["input"]["script"] = script
    else:
        payload["input"]["text"] = script

    job = requests.post(f"{BASE}/run", json=payload, headers=HEADERS, timeout=120).json()
    if "id" not in job:
        print("RunPod refused the job:", job)
        sys.exit(1)
    print(f"Job {job['id']} queued...")
    t0 = time.time()
    while True:
        status = requests.get(f"{BASE}/status/{job['id']}", headers=HEADERS, timeout=60).json()
        if status["status"] in ("COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"):
            break
        time.sleep(5)
    print(f"Finished in {time.time() - t0:.0f}s wall time: {status['status']}")

    out = status.get("output") or {}
    if status["status"] != "COMPLETED" or "error" in out:
        print("Error:", out.get("error") or status)
        sys.exit(1)

    name = "voice_sections.zip" if out["output_format"] == "zip" else "voice.mp3"
    with open(name, "wb") as f:
        f.write(base64.b64decode(out.pop("output_base64")))
    print(f"Saved {name}")
    if "clips_zip_base64" in out:
        with open("scene_clips.zip", "wb") as f:
            f.write(base64.b64decode(out.pop("clips_zip_base64")))
        print("Saved scene_clips.zip")
    for k, v in out.items():
        print(f"  {k}: {v}")

    # executionTime / delayTime are reported by RunPod in milliseconds
    exec_s = status.get("executionTime", 0) / 1000
    delay_s = status.get("delayTime", 0) / 1000
    cost = exec_s * PRICE_PER_SEC
    print(f"\nRunPod execution time: {exec_s:.1f}s -> about ${cost:.4f} "
          f"(queue/cold start delay {delay_s:.1f}s, part of it billed on a cold start)")
    print(f"Cost per minute of audio: ${cost / max(out['audio_seconds'] / 60, 1e-6):.4f}")


if __name__ == "__main__":
    main(sys.argv[1:])
