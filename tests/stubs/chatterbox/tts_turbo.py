"""Fake ChatterboxTurboTTS: records calls, returns a sine wave as long as the text needs."""
import numpy as np
import soundfile as sf
import torch


class ChatterboxTurboTTS:
    generate_calls = []
    prepare_calls = []
    instances = 0

    def __init__(s):
        s.sr = 24000
        s.conds = {"voice": "builtin"}   # like the real model's conds.pt
        ChatterboxTurboTTS.instances += 1

    @classmethod
    def from_local(cls, ckpt_dir, device):
        cls.loaded_from = (str(ckpt_dir), device)
        return cls()

    def prepare_conditionals(s, wav_fpath, exaggeration=0.5, norm_loudness=True):
        info = sf.info(wav_fpath)
        assert info.samplerate == s.sr and info.channels == 1, info
        assert info.duration > 5.0, "Audio prompt must be longer than 5 seconds!"
        ChatterboxTurboTTS.prepare_calls.append(wav_fpath)
        s.conds = {"voice": len(ChatterboxTurboTTS.prepare_calls)}

    def generate(s, text, **kw):
        assert s.conds is not None
        ChatterboxTurboTTS.generate_calls.append({"text": text, "conds": s.conds, **kw})
        n = int(len(text) / 14 * s.sr)          # ~14 chars/s speech
        t = np.arange(n) / s.sr
        wav = np.concatenate([np.zeros(2400), 0.3 * np.sin(2 * np.pi * 220 * t), np.zeros(4800)]).astype(np.float32)
        return torch.from_numpy(wav).unsqueeze(0)
