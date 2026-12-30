# Serverless TTS worker

A serverless GPU backend for open text to speech with voice cloning. It serves
[Chatterbox Turbo](https://huggingface.co/ResembleAI/chatterbox-turbo) (350M, English, by Resemble AI)
through a web API with access tokens, and it scales to zero, so there is no GPU cost between jobs.

It is deployed on Modal. The same container and the same handler are also prepared for RunPod Serverless
(not deployed there yet).

## How a job flows

```
client (api_client.py or any HTTP client)
   |  POST /jobs   Bearer token, voice clip or preset voice, text / SRT / script
   v
FastAPI on a small CPU container      checks the token and the request size, starts the job,
   |                                  returns a job ID at once
   v
GPU container (L4)                    model loaded once per container, weights built into the image,
   |                                  encoded voices cached in memory
   v
GET /jobs/{job_id}                    running, done (with the audio) or failed (with the error)
```

## Design choices

| Choice | Why |
|---|---|
| Weights built into the Docker image, pinned to one revision | No model download on a billed GPU, and every build gets the same weights |
| The model loads once on CPU during the build | A broken model setup fails in the build, not in the first paid job |
| CPU container for the API, GPU container for the model | A wrong token, invalid JSON, or an oversized request never starts a GPU |
| Scale to zero, at most 1 GPU container, 30 minute timeout | The cost has an upper limit |
| Limits of 20,000 characters per job and 40 MB per request | One job cannot use the GPU for hours |
| Voices cached by the SHA-256 of the clip, 32 at most | The same voice is encoded once per container, with bounded memory |
| One handler for Modal and RunPod | Only the launcher is different |
| `pipeline.py` has no PyTorch import | Parsing, chunking, and audio steps can be tested on a CPU |
| Every finished job on Modal writes a small usage record | Speed, GPU time, and errors per caller, without storing text or audio |

## Measured on Modal (L4, 18 December 2026)

RTF is generation time divided by audio length. Below 1 is faster than real time.

| Run | Audio | RTF | Wall time |
|---|---|---|---|
| Cold start, preset voice, speed 1.25 | 3.4 s | 5.78 | 60 s |
| Warm, own voice clip | 6.46 s | 0.58 | 14 s |
| Warm, own voice clip (cached), speed 1.25 | 5.18 s | 0.66 | 10 s |

These are single runs, not a benchmark. The cold start is the main thing to improve.

## Files

| File | Role |
|---|---|
| `handler.py` | GPU part: loads the model, caches voices, checks limits, returns or uploads the result |
| `pipeline.py` | Script and SRT parsing, chunking, trimming, pace, MP3 and ZIP output |
| `modal_app.py` | Modal deployment, web API with tokens, usage records |
| `api_client.py` | Client that needs only Python 3 |
| `Dockerfile` | PyTorch 2.6 and CUDA 12.4 image with the model inside |
| `tests/` | The real handler with a fake model, no GPU needed |
| `API.md` | Setup and HTTP reference |

## Run it

Deploy on your own Modal account (PowerShell):

```powershell
git clone https://github.com/medmabcf/serverless-tts-worker.git
cd serverless-tts-worker
python -m venv .venv
.\.venv\Scripts\python -m pip install modal
.\.venv\Scripts\modal setup
.\.venv\Scripts\modal secret create chatterbox-api-keys API_KEYS="me:<long random token>"
.\.venv\Scripts\modal deploy modal_app.py
```

Then call it as shown in [API.md](API.md).

For RunPod, create a Serverless endpoint from this repository. The `Dockerfile` starts `handler.py`.

Run the tests on a CPU (needs ffmpeg, or `imageio-ffmpeg`): see [tests/README.md](tests/README.md).

## Known limits

- English only.
- The worker downloads the URL given in `ref_audio_url`. Give tokens only to people you trust, or restrict the allowed hosts first.
- Long results are better sent to a presigned upload URL than returned as base64.
- Clone only voices you have the right to use. The audio carries Resemble AI's inaudible Perth watermark.
