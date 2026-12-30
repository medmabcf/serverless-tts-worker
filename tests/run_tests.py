"""Runs the real handler.py end to end on CPU with a fake model."""
import base64
import io
import json
import os
import zipfile

import _setup
import handler
import pipeline
from chatterbox.tts_turbo import ChatterboxTurboTTS as Fake


def b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


voice = b64(_setup.make_voice(12, "voice.mp3"))
voice2 = b64(_setup.make_voice(8, "voice2.wav"))
short = b64(_setup.make_voice(3, "short.mp3"))


def run(inp):
    return handler.handler({"input": inp})


def zip_names(data):
    return sorted(zipfile.ZipFile(io.BytesIO(base64.b64decode(data))).namelist())


assert Fake.instances == 1 and Fake.loaded_from[1] == "cpu"

# 1. emotion.json with sections -> voice_sections.zip, sound tags, long-line chunking, pace, clips
long_line = " ".join(f"Sentence number {i} is here to make this line long enough." for i in range(12))
script = [
    {"scene": "s01", "section": 0, "start": "0:00.00", "end": "0:03.00",
     "text": "Hello <i>there</i>! [chuckle] [Music] (applause)", "pace": "slow", "emotion": "happy"},
    {"scene": "s02", "section": 0, "start": "0:03.20", "end": "0:06.00", "text": long_line},
    {"scene": "s03", "section": "1", "start": "0:06.20", "end": "0:08.00", "text": "Last section line.", "pace": "fast"},
    {"scene": "s04", "section": 1, "start": "", "text": "no start -> skipped"},
]
r = run({"ref_audio_base64": voice, "script": json.dumps(script),
         "options": {"return_scene_clips": True, "temperature": 0.7}})
assert "error" not in r, r
print("SCRIPT:", {k: v for k, v in r.items() if not k.endswith("base64")})
assert r["output_format"] == "zip" and r["segments"] == 3
assert zip_names(r["output_base64"]) == ["s0.mp3", "s1.mp3"], zip_names(r["output_base64"])
assert zip_names(r["clips_zip_base64"]) == ["s01.mp3", "s02.mp3", "s03.mp3"]
assert set(r["sections"]) == {"s0", "s1"}
texts = [c["text"] for c in Fake.generate_calls]
assert texts[0] == "Hello there! [chuckle]", texts[0]
assert len(texts) >= 4 and all(len(t) <= 280 for t in texts), [len(t) for t in texts]
assert all(c["temperature"] == 0.7 and c["top_k"] == 1000 for c in Fake.generate_calls)
segs = pipeline.build_segments({"script": script}, pipeline.DEFAULT_OPTIONS)[0]
assert r["characters"] == sum(len(s["text"]) for s in segs)
assert r["voice_cached"] is False and r["ref_seconds"] == 10.0, r   # cut to REF_MAX_SEC

# 2. same voice again -> cached (no new prepare_conditionals); SRT chunk merge -> one mp3
srt = ("1\n00:00:01,000 --> 00:00:02,000\nWelcome to this\n\n"
       "2\n00:00:02,100 --> 00:00:04,500\nautomated demo. [Music]\n\n"
       "3\n00:00:06,000 --> 00:00:07,000\nSecond sentence!\n")
n_prep = len(Fake.prepare_calls)
r = run({"ref_audio_base64": voice, "srt": srt})
assert "error" not in r, r
assert r["voice_cached"] is True and len(Fake.prepare_calls) == n_prep
assert r["output_format"] == "mp3" and r["segments"] == 2
mp3 = base64.b64decode(r["output_base64"])
assert mp3[:3] == b"ID3" or mp3[0] == 0xFF, mp3[:4]
assert Fake.generate_calls[-2]["text"] == "Welcome to this automated demo."
print("SRT:", r["segments"], "lines,", r["audio_seconds"], "s")

# 3. a different voice switches the conditionals; plain text
r = run({"ref_audio_base64": voice2, "text": "Para one.\n\nPara two is here.", "language": "en"})
assert "error" not in r and r["segments"] == 2 and r["voice_cached"] is False, r
assert Fake.generate_calls[-1]["conds"] != Fake.generate_calls[0]["conds"]
r = run({"ref_audio_base64": voice, "text": "Back to voice one."})
assert r["voice_cached"] is True and Fake.generate_calls[-1]["conds"] == Fake.generate_calls[0]["conds"]
print("TEXT + voice switching ok")

# 4. errors -> {"error"} (no credits charged)
bad_inputs = {
    "no voice": {"text": "hi"},
    "short voice": {"ref_audio_base64": short, "text": "hi"},
    "not audio": {"ref_audio_base64": base64.b64encode(b"notaudio" * 100).decode(), "text": "hi"},
    "no script": {"ref_audio_base64": voice},
    "empty script": {"ref_audio_base64": voice, "script": [{"text": "", "start": "0"}]},
    "unknown option": {"ref_audio_base64": voice, "text": "hi", "options": {"emotion": "happy"}},
    "bad temperature": {"ref_audio_base64": voice, "text": "hi", "options": {"temperature": 9}},
    "bad bitrate": {"ref_audio_base64": voice, "text": "hi", "options": {"mp3_bitrate": "1k"}},
    "language": {"ref_audio_base64": voice, "text": "hi", "language": "French"},
    "seed": {"ref_audio_base64": voice, "text": "hi", "seed": "abc"},
    "file url": {"ref_audio_url": "file:///etc/passwd", "text": "hi"},
    "srt not text": {"ref_audio_base64": voice, "srt": ["x"]},
}
for name, bad in bad_inputs.items():
    r = run(bad)
    assert "error" in r, (name, r)
    print(f"  error ok ({name}): {r['error'][:80]}")

# 5. character limit
handler.MAX_CHARS = 10
r = run({"ref_audio_base64": voice, "text": "This is longer than ten characters."})
assert "limit" in r["error"], r
handler.MAX_CHARS = 20000
print("  limit ok")

# 6. voice cache is bounded
handler.MAX_CACHED_VOICES = 1
r = run({"ref_audio_base64": b64(_setup.make_voice(7, "voice3.mp3")), "text": "hi there"})
assert r["voice_cached"] is False and len(handler.VOICE_CACHE) == 1, (r, len(handler.VOICE_CACHE))
print("  cache bound ok")

# 7. preset voices: built-in "default", a file in PRESET_VOICE_DIR, errors
r = run({"voice": "default", "text": "Built in voice."})
assert "error" not in r and r["voice"] == "default", r
assert Fake.generate_calls[-1]["conds"] == {"voice": "builtin"}
import shutil
shutil.copy(_setup.make_voice(9, "nar.mp3"), os.path.join(os.environ["PRESET_VOICE_DIR"], "Narrator.mp3"))
open(os.path.join(os.environ["PRESET_VOICE_DIR"], "notes.txt"), "w").close()
assert handler.list_preset_voices() == ["default", "narrator"], handler.list_preset_voices()
n_prep = len(Fake.prepare_calls)
r = run({"voice": "Narrator", "text": "Preset file voice."})
assert "error" not in r and r["voice"] == "narrator" and len(Fake.prepare_calls) == n_prep + 1, r
r = run({"voice": "narrator", "text": "Again, cached."})
assert r["voice_cached"] is True, r
for name, bad in {"unknown voice": {"voice": "nobody", "text": "hi"},
                  "path voice": {"voice": "../etc/passwd", "text": "hi"},
                  "voice and clip": {"voice": "default", "ref_audio_base64": voice, "text": "hi"},
                  "bad speed": {"voice": "default", "text": "hi", "options": {"speed": 3}}}.items():
    r = run(bad)
    assert "error" in r, (name, r)
    print(f"  error ok ({name}): {r['error'][:80]}")
print("  preset voices ok")

# 8. speed: 1.25 makes the same text ~20% shorter (pitch kept by atempo)
text = "This sentence is spoken at two different speeds to check the stretch."
normal = run({"voice": "default", "text": text})
fast = run({"voice": "default", "text": text, "options": {"speed": 1.25}})
assert "error" not in fast and fast["speed"] == 1.25 and normal["speed"] == 1.0, fast
ratio = fast["audio_seconds"] / normal["audio_seconds"]
assert 0.75 < ratio < 0.85, ratio
slow = run({"voice": "default", "text": text, "options": {"speed": 0.8, "apply_pace": False}})
assert 1.2 < slow["audio_seconds"] / normal["audio_seconds"] < 1.3, slow
print(f"  speed ok: 1.25x -> {ratio:.3f} of the length")

# 9. pure helpers
assert pipeline.split_text("a" * 500, 280) == ["a" * 280, "a" * 220]
assert pipeline.to_seconds("00:01:01,500") == 61.5 and pipeline.to_seconds("1:02.5") == 62.5
print("\nALL TESTS PASSED")
