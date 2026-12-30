"""Fake torch: just enough for handler.py to run on a CPU-only test machine."""
import numpy as _np


class _T:
    def __init__(s, a): s.a = _np.asarray(a)
    def squeeze(s, *a): return _T(s.a.squeeze())
    def float(s): return _T(s.a.astype(_np.float32))
    def cpu(s): return s
    def numpy(s): return s.a
    def unsqueeze(s, d): return _T(_np.expand_dims(s.a, d))


float32 = "float32"
bfloat16 = "bfloat16"


def from_numpy(a): return _T(a)
def is_tensor(x): return isinstance(x, _T)
def manual_seed(x): pass


class cuda:
    class OutOfMemoryError(Exception): pass
    @staticmethod
    def is_available(): return False
    @staticmethod
    def is_bf16_supported(): return False
    @staticmethod
    def manual_seed_all(x): pass
    @staticmethod
    def get_device_name(i): return "FAKE-GPU"
    @staticmethod
    def empty_cache(): pass


class inference_mode:
    def __enter__(s): pass
    def __exit__(s, *a): pass


class autocast(inference_mode):
    def __init__(s, *a, **k): pass


class _NS: pass


backends = _NS(); backends.cuda = _NS(); backends.cuda.matmul = _NS(); backends.cudnn = _NS()
