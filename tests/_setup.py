"""Shared test setup: fake torch/chatterbox/runpod on sys.path, temp model + voice dirs, ffmpeg."""
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "stubs"), os.path.dirname(HERE)]

if not os.environ.get("FFMPEG_BIN") and not shutil.which("ffmpeg"):
    try:
        import imageio_ffmpeg   # pip install imageio-ffmpeg (bundles an ffmpeg binary)
        os.environ["FFMPEG_BIN"] = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("ffmpeg not found: install it or `pip install imageio-ffmpeg`")
FFMPEG = os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg")

WORK = tempfile.mkdtemp(prefix="turbo-tests-")
os.makedirs(os.path.join(WORK, "model"))
open(os.path.join(WORK, "model", "t3_turbo_v1.safetensors"), "w").close()
os.environ["MODEL_DIR"] = os.path.join(WORK, "model")
os.environ["VOICE_DIR"] = os.path.join(WORK, "voices")
os.environ["PRESET_VOICE_DIR"] = os.path.join(WORK, "presets")
os.makedirs(os.environ["PRESET_VOICE_DIR"])


def make_voice(seconds, name):
    path = os.path.join(WORK, name)
    subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"sine=frequency=300:duration={seconds}", "-ar", "44100", path], check=True)
    return path
