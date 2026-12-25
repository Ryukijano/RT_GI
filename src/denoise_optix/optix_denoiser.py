"""OptiX AI denoiser for numpy images. Build the library first with build.sh.

    dn = OptixDenoiser(width, height, temporal=True, aov=True)
    for frame in sequence:
        out = dn.denoise(color, albedo, normal, flow)   # H x W x 3 float32
        print(dn.last_ms)
    dn.reset()                                          # before an unrelated sequence or a camera cut
"""

import ctypes
from pathlib import Path

import numpy as np

_LIBRARY = Path(__file__).with_name("liboptix_denoise.so")
_FLOATS = ctypes.POINTER(ctypes.c_float)


def _load():
    if not _LIBRARY.exists():
        raise FileNotFoundError(f"{_LIBRARY} is missing: run {_LIBRARY.with_name('build.sh')}")
    lib = ctypes.CDLL(str(_LIBRARY))
    lib.odn_last_error.restype = ctypes.c_char_p
    lib.odn_create.argtypes = [ctypes.c_int] * 4
    lib.odn_create.restype = ctypes.c_void_p
    lib.odn_denoise.argtypes = [ctypes.c_void_p] + [_FLOATS] * 5 + [ctypes.POINTER(ctypes.c_double)]
    lib.odn_reset.argtypes = [ctypes.c_void_p]
    lib.odn_reset.restype = None
    lib.odn_destroy.argtypes = [ctypes.c_void_p]
    return lib


class OptixDenoiser:
    """Fixed-size OptiX denoiser with albedo and normal guides.

    temporal=True, aov=True    TEMPORAL_AOV, the current temporal model and the best one in test_optix.py
    temporal=True, aov=False   TEMPORAL, deprecated by NVIDIA: faster, but history steadies it without lowering its error
    temporal=False             HDR or AOV, which are the same network on driver 580.173.02

    last_ms       GPU time of the last optixDenoiserInvoke, from CUDA events around the invoke alone
    last_wall_ms  host time of the same invoke including the final synchronise
    """

    def __init__(self, width, height, temporal=True, aov=False):
        self._lib = _load()
        self.width, self.height = int(width), int(height)
        self.temporal, self.aov = bool(temporal), bool(aov)
        self._handle = self._lib.odn_create(self.width, self.height, self.temporal, self.aov)
        if not self._handle:
            raise RuntimeError(self._lib.odn_last_error().decode())
        self.last_ms = self.last_wall_ms = None

    def denoise(self, color, albedo, normal, flow=None):
        """Denoise one frame and return a new H x W x 3 float32 array. Row 0 is the top of the image.

        color   H x W x 3, linear HDR radiance
        albedo  H x W x 3, noise-free, 0..1
        normal  H x W x 3, noise-free, unit length, camera space (+x right, +y up, camera looks down -z);
                (0, 0, 0) where the primary ray missed
        flow    H x W x 2, current minus previous pixel position (+x right, +y down); None means no motion.
                Used only by temporal denoisers, and ignored on the first frame after creation or reset().
        """
        color = self._image("color", color, 3)
        albedo = self._image("albedo", albedo, 3)
        normal = self._image("normal", normal, 3)
        flow = None if flow is None else self._image("flow", flow, 2)
        out = np.empty((self.height, self.width, 3), np.float32)
        ms = (ctypes.c_double * 2)()
        if self._lib.odn_denoise(self._handle, *map(self._pointer, (color, albedo, normal, flow, out)), ms):
            raise RuntimeError(self._lib.odn_last_error().decode())
        self.last_ms, self.last_wall_ms = ms
        return out

    def reset(self):
        """Drop the history: the next frame starts a new sequence."""
        self._lib.odn_reset(self._handle)

    def __del__(self):
        if getattr(self, "_handle", None):
            self._lib.odn_destroy(self._handle)

    def _image(self, name, array, channels):
        array = np.ascontiguousarray(array, np.float32)
        if array.shape != (self.height, self.width, channels):
            raise ValueError(f"{name} has shape {array.shape}, expected {(self.height, self.width, channels)}")
        return array

    @staticmethod
    def _pointer(array):
        return None if array is None else array.ctypes.data_as(_FLOATS)
