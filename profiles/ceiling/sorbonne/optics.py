"""Fixed calibration per camera and illumination state. Never reads scene semantics."""

from .paths import *
import numpy as np
import ctypes as ct
from functools import lru_cache


@lru_cache(maxsize=1)
def kernel():
    fun = ct.CDLL(str(ART / "optics.so")).apply_sensor
    fun.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 3 + [ct.c_void_p] * 2
    fun.restype = None
    return fun


class Response:
    def __init__(self, legacy, data):
        self.xy = legacy.xy
        self.lut = np.ascontiguousarray(data["lut"], dtype="f")
        self.p = np.ascontiguousarray(data["parameters"], dtype="f")
        self.shape = tuple(data["shape"])
        if (
            self.lut.shape != (256, 3)
            or self.p.shape != (12,)
            or (self.xy.size and self.xy.shape[:2] != self.shape)
        ):
            raise ValueError("Sensor profile and lens dimensions do not match")
        self.apply = kernel()

    def __call__(self, pixels, seg=None):
        src = np.ascontiguousarray(pixels)
        h, w, n = src.shape
        if src.dtype != np.uint8 or n not in (3, 4) or (h, w) != self.shape:
            raise ValueError("Expected an HWC uint8 pinhole image")
        dst = np.empty((h, w, 3), dtype=np.uint8)
        self.apply(
            src.ctypes.data,
            dst.ctypes.data,
            self.lut.ctypes.data,
            h,
            w,
            n,
            self.xy.ctypes.data if self.xy.size else None,
            self.p.ctypes.data,
        )
        return dst
