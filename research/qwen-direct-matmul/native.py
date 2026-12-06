import ctypes as ct
from pathlib import Path

import numpy as np


def pack(q):
    n, k = q.shape
    lanes = q.reshape(n//32, 32, k//32, 32).transpose(0, 2, 1, 3).ravel().view(np.uint8)
    return (lanes[::2] & 15) | (lanes[1::2] << 4)


class NPU:
    def __init__(self, k, n, packed):
        lib = ct.CDLL(str(Path(__file__).resolve().with_name("bridge.so")))
        ptr = ct.c_void_p
        lib.mm_open.argtypes = [ct.c_int, ct.c_int, ptr, ct.c_size_t]
        lib.mm_open.restype = ptr
        lib.mm_run.argtypes = [ptr, ptr, ptr]
        lib.mm_bind.argtypes = [ptr, ptr, ct.c_size_t]
        lib.mm_close.argtypes = [ptr]
        lib.mm_close.restype = None
        assert packed.dtype == np.uint8 and packed.flags.c_contiguous
        self.lib, self.k, self.n = lib, k, n
        self.ctx = lib.mm_open(k, n, packed.ctypes.data, packed.nbytes)
        if not self.ctx:
            raise RuntimeError(f"mm_open failed: K={k}, N={n}")

    def bind(self, packed):
        assert packed.dtype == np.uint8 and packed.flags.c_contiguous
        if self.lib.mm_bind(self.ctx, packed.ctypes.data, packed.nbytes):
            raise RuntimeError("weight upload failed")

    def __call__(self, x):
        assert x.shape == (self.k,) and x.dtype == np.int8 and x.flags.c_contiguous
        y = np.empty(self.n, np.int32)
        rc = self.lib.mm_run(self.ctx, x.ctypes.data, y.ctypes.data)
        if rc:
            raise RuntimeError(f"mm_run failed: {rc}")
        return y

    def close(self):
        if self.ctx:
            self.lib.mm_close(self.ctx)
            self.ctx = None


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    q = rng.integers(-7, 8, (128, 896), dtype=np.int8)
    op = NPU(896, 128, pack(q))
    x = rng.integers(-127, 128, 896, dtype=np.int8)
    np.testing.assert_array_equal(op(x), q.astype(np.int32) @ x)
    op.close()
    print("synthetic W4A8 exact: 128/128")
