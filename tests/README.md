CPU tests (no GPU, no model): fake `torch`, `runpod` and `chatterbox` in `stubs/` run the real `handler.py`.
Needs Python, `pip install numpy soundfile`, and ffmpeg (or `pip install imageio-ffmpeg`).

    cd tests
    python run_tests.py      # emotion.json sections, SRT, text, sound tags, chunking, voice cache, errors, limits
    python test_upload.py    # presigned URL download + upload (local HTTP server)
