# Chatterbox web API (token access)

Any PC or program with the **URL** and a **token** can make speech with Chatterbox Turbo (English only):
- with **your own cloned voice** (send a 5-10 s clip of clean speech), or
- with a **preset voice** (`default` = the model's built-in voice, plus any the owner adds),
- at any **speed** from 0.5 to 2.0 (`1.25` = 25% faster, pitch kept).

The API runs on Modal. It costs nothing while idle. Each job starts an L4 GPU, which is billed to the owner's Modal workspace.

## 1. Owner setup (once)

In PowerShell:

```powershell
cd serverless-tts-worker
python -m venv .venv
.\.venv\Scripts\python -m pip install modal
.\.venv\Scripts\modal setup
```

Make one long random token per person (run once per token, keep them private):

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Store them in a Modal secret as `name:token` pairs, then deploy:

```powershell
.\.venv\Scripts\modal secret create chatterbox-api-keys API_KEYS="me:<token1>,friend:<token2>"
.\.venv\Scripts\modal deploy modal_app.py
```

`modal deploy` prints the API URL, ending in `--chatterbox-api.modal.run`. Send each person the URL and **their own** token.
- Remove someone's access: recreate the secret without their pair (`modal secret create ... --force`), then `modal deploy` again.
- Each call is recorded with the caller's name (not the token) in the `ai-usage` volume.

Add a preset voice. Use one 5-10 s clip per voice, and only voices you have the right to use:

```powershell
.\.venv\Scripts\modal volume put chatterbox-voices narrator.mp3 /narrator.mp3
.\.venv\Scripts\modal volume ls chatterbox-voices
```

The file name without its extension (`narrator`) becomes the voice name. Use lowercase letters, digits, `-` and `_`.

## 2. Use it from any PC (Python 3, nothing to install)

Copy `api_client.py` to the other PC (or clone the repo):

```powershell
$env:CHATTERBOX_API_URL = "https://<workspace>--chatterbox-api.modal.run"
$env:CHATTERBOX_API_TOKEN = "<your token>"
python api_client.py --list-voices
python api_client.py --voice-file my_voice.mp3 --text "Hello, this is my cloned voice."
python api_client.py --voice default --text-file story.txt --speed 1.25
python api_client.py --voice-file my_voice.mp3 --script MyVideo.emotion.json --speed 1.25 --out-dir out
```

The result is `voice.mp3`. A script whose rows have `section` numbers gives `voice_sections.zip` instead.
The first job after a quiet time waits about 1 minute for the GPU to start.

## 3. HTTP reference (for your own programs)

Every request needs the header `Authorization: Bearer <token>`. A missing or wrong token gets HTTP 401.

| Method | Path | What it does |
|---|---|---|
| `GET` | `/voices` | `{"voices": ["default", "narrator", ...]}` |
| `POST` | `/jobs` | Starts a job and returns `{"job_id": "fc-...", "status": "queued"}` at once |
| `GET` | `/jobs/{job_id}` | `status`: `running`, `done` (with the audio) or `failed` (with `error`) |
| `GET` | `/health` | `{"ok": true}` (no token needed) |

`POST /jobs` body (JSON):

```json
{
  "voice": "default",
  "text": "Hello there. [chuckle] This is a preset voice, a bit faster.",
  "options": {"speed": 1.25}
}
```

- **Voice:** either `"voice": "<preset name>"`, or your own clip as `"ref_audio_base64": "<base64 of the mp3/wav>"`
  (or `"ref_audio_url": "https://..."`). Clips of 5 s or less are refused; 8-10 s works best. The API refuses a job that gives both kinds.
- **What to say:** `text` (plain text, paragraphs = lines), `srt` (SRT file content) or `script` (emotion.json rows).
- **Options** (all optional): `speed` (0.5-2.0, default 1.0), `temperature`, `top_p`, `top_k`,
  `repetition_penalty`, `mp3_bitrate`, `return_scene_clips`... (full list in `pipeline.py`, `DEFAULT_OPTIONS`).
- Limit: 20,000 characters per job, and 40 MB per request.

A `done` response looks like this:

```json
{"job_id": "fc-...", "status": "done", "output_format": "mp3", "output_base64": "<the MP3>",
 "voice": "default", "speed": 1.25, "characters": 61, "audio_seconds": 3.9, "generation_seconds": 2.1, "rtf": 0.54}
```

Keep polling every few seconds. Results stay available for a limited time on Modal, so collect them soon after they finish.

PowerShell, without Python:

```powershell
$h = @{ Authorization = "Bearer $env:CHATTERBOX_API_TOKEN" }
$job = Invoke-RestMethod -Method Post -Uri "$env:CHATTERBOX_API_URL/jobs" -Headers $h -ContentType "application/json" `
  -Body '{"voice": "default", "text": "Hello from PowerShell.", "options": {"speed": 1.25}}'
do { Start-Sleep 3; $r = Invoke-RestMethod -Uri "$env:CHATTERBOX_API_URL/jobs/$($job.job_id)" -Headers $h } while ($r.status -eq "running")
[IO.File]::WriteAllBytes("$PWD\voice.mp3", [Convert]::FromBase64String($r.output_base64))
```
