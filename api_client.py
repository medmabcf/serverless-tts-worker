r"""Calls the Chatterbox web API from any PC: only Python 3 needed, nothing to install.

Set the URL and your token once per PowerShell window (ask the owner for both):
    $env:CHATTERBOX_API_URL = "https://<workspace>--chatterbox-api.modal.run"
    $env:CHATTERBOX_API_TOKEN = "<your token>"

Examples:
    python api_client.py --list-voices
    python api_client.py --voice-file my_voice.mp3 --text "Hello, this is my cloned voice."
    python api_client.py --voice default --text-file story.txt --speed 1.25
    python api_client.py --voice-file my_voice.mp3 --script MyVideo.emotion.json --out-dir out
"""
import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request


def call(method, url, token, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:500]
        raise SystemExit(f"HTTP {e.code} from the API: {detail}") from None


def main():
    p = argparse.ArgumentParser(description="Chatterbox Turbo TTS web API client")
    p.add_argument("--url", default=os.environ.get("CHATTERBOX_API_URL", ""))
    p.add_argument("--token", default=os.environ.get("CHATTERBOX_API_TOKEN", ""))
    p.add_argument("--list-voices", action="store_true", help="show preset voice names and exit")
    who = p.add_mutually_exclusive_group()
    who.add_argument("--voice-file", help="your own 5-10 s voice clip to clone (mp3/wav/...)")
    who.add_argument("--voice", help="a preset voice name instead, e.g. default")
    what = p.add_mutually_exclusive_group()
    what.add_argument("--text", help="text to speak")
    what.add_argument("--text-file", help="plain .txt file to speak")
    what.add_argument("--script", help="emotion.json or .srt file")
    p.add_argument("--speed", type=float, default=1.0, help="1.0 normal, 1.25 = 25%% faster (0.5-2.0)")
    p.add_argument("--options", default="{}", help='extra options as JSON, e.g. \'{"temperature": 0.7}\'')
    p.add_argument("--out-dir", default=".")
    a = p.parse_args()

    if not a.url or not a.token:
        raise SystemExit("Set CHATTERBOX_API_URL and CHATTERBOX_API_TOKEN (or pass --url / --token).")
    base = a.url.rstrip("/")
    if a.list_voices:
        print("\n".join(call("GET", f"{base}/voices", a.token)["voices"]))
        return

    job = {"options": json.loads(a.options)}
    if a.speed != 1.0:
        job["options"]["speed"] = a.speed
    if a.voice_file:
        with open(a.voice_file, "rb") as f:
            job["ref_audio_base64"] = base64.b64encode(f.read()).decode()
    elif a.voice:
        job["voice"] = a.voice
    else:
        raise SystemExit("Give --voice-file <your clip> or --voice <preset name> (see --list-voices).")
    if a.text:
        job["text"] = a.text
    elif a.text_file or a.script:
        path = a.text_file or a.script
        with open(path, encoding="utf-8-sig") as f:
            content = f.read()
        key = "text" if a.text_file else ("srt" if path.lower().endswith(".srt") else "script")
        job[key] = content
    else:
        raise SystemExit("Give --text, --text-file or --script.")

    t0 = time.time()
    job_id = call("POST", f"{base}/jobs", a.token, job)["job_id"]
    print(f"Job {job_id} sent; waiting (first call of the day also starts the GPU, ~1 min)...")
    while True:
        time.sleep(3)
        out = call("GET", f"{base}/jobs/{job_id}", a.token)
        if out["status"] == "done":
            break
        if out["status"] == "failed":
            raise SystemExit(f"Job failed: {out.get('error')}")
        print(f"  {out['status']}... {time.time() - t0:.0f}s", end="\r", flush=True)

    os.makedirs(a.out_dir, exist_ok=True)
    name = os.path.join(a.out_dir, "voice_sections.zip" if out["output_format"] == "zip" else "voice.mp3")
    with open(name, "wb") as f:
        f.write(base64.b64decode(out.pop("output_base64")))
    if "clips_zip_base64" in out:
        with open(os.path.join(a.out_dir, "scene_clips.zip"), "wb") as f:
            f.write(base64.b64decode(out.pop("clips_zip_base64")))
    print(f"\nSaved {name} in {time.time() - t0:.0f}s")
    for k in ("voice", "speed", "characters", "audio_seconds", "generation_seconds", "rtf", "gpu"):
        print(f"  {k}: {out.get(k)}")


if __name__ == "__main__":
    sys.exit(main())
