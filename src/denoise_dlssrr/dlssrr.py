"""Offline DLSS Ray Reconstruction (DLSS-D) for numpy images, through CUDA.

    from dlssrr import DlssRR
    rr = DlssRR(960, 540, 960, 540)
    out = rr.denoise(color, diffuse_albedo, specular_albedo, normal, roughness, depth, motion,
                     specular_guide=hit_distance, jitter=(sx, sy),
                     world_to_view=V, view_to_clip=P, reset=(frame == 0))
    rr.last_ms   # GPU milliseconds of the network evaluation alone

Conventions (all arrays float32, row 0 = top of the image, render resolution):

    color            (h, w, 3)  noisy linear HDR radiance, before tone mapping
    diffuse_albedo   (h, w, 3)  linear; sky 0.5
    specular_albedo  (h, w, 3)  linear, view dependent, see specular_albedo(); sky 0
    normal           (h, w, 3)  unit length, world space; sky 0
    roughness        (h, w)     linear roughness (not squared); sky 0
    depth            (h, w)     positive view-space distance along the camera axis, not ray length; sky 65504
                                (hw_depth=True: z/w of view_to_clip instead, near 0 and far 1, or the
                                reverse with depth_inverted=True)
    motion           (h, w, 2)  previous minus current pixel position, in render pixels, x right,
                                y down, computed with unjittered cameras
    specular_guide   (h, w)     world-space distance from the primary hit to what the specular ray
                                hits, 65504 for sky; needs both matrices
                  or (h, w, 2)  motion of the reflected image, same convention as motion
    jitter           (sx, sy)   where the primary ray left the pixel centre, in render pixels, x right,
                                y down: ray through (x + 0.5 + sx, y + 0.5 + sy), each in [-0.5, 0.5]
    world_to_view    (4, 4)     numpy convention, v_view = M @ v_world
    view_to_clip     (4, 4)     numpy convention, v_clip = P @ v_view, without jitter. Clip space must have
                                x right and y up (Direct3D, OpenGL); a y-flipped Vulkan projection gives
                                wrong reflections without any error. Cameras along +z and -z both work.

Returns (out_h, out_w, 3) float32 linear HDR. Surplus input channels (RGBA) are ignored.

The smallest output is 64x32, the output may not be smaller than the input, and NGX is not thread safe.
reset=True clears the temporal history, but the default preset keeps some internal state, so the result is
close to and not bit-identical with a new object. Use a new DlssRR for every sequence that is compared.
last_ms is only meaningful while no other process uses the GPU. Run build.sh once before the first import.
"""
import atexit
import ctypes as ct
import os
import weakref

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SDK = os.environ.get("DLSS_SDK", os.path.join(_HERE, "..", "..", "external", "DLSS"))

PRESETS = {"default": 0, "D": 4, "E": 5, "F": 6}
QUALITY = {None: -1, "performance": 0, "balanced": 1, "quality": 2, "ultra_performance": 3, "dlaa": 5}

_floats = ct.POINTER(ct.c_float)


class _Caps(ct.Structure):
    _fields_ = [("available", ct.c_int), ("needs_updated_driver", ct.c_int),
                ("min_driver_major", ct.c_uint), ("min_driver_minor", ct.c_uint),
                ("feature_init_result", ct.c_uint), ("get_available", ct.c_uint),
                ("get_needs_driver", ct.c_uint), ("get_init_result", ct.c_uint)]


class _Create(ct.Structure):
    _fields_ = [(n, ct.c_int) for n in ("render_w", "render_h", "out_w", "out_h", "quality", "preset",
                                        "hw_depth", "depth_inverted", "mv_jittered")]


class _Frame(ct.Structure):
    _fields_ = ([(n, _floats) for n in ("color", "diffuse_albedo", "specular_albedo", "normal", "roughness",
                                        "depth", "motion", "specular_motion", "specular_hit_distance",
                                        "world_to_view", "view_to_clip")]
                + [(n, ct.c_float) for n in ("jitter_x", "jitter_y", "mv_scale_x", "mv_scale_y", "frame_time_ms")]
                + [("reset", ct.c_int)])


class _Timing(ct.Structure):
    _fields_ = [(n, ct.c_double) for n in ("event_ms", "sync_ms", "submit_ms", "upload_ms", "download_ms")]


class DlssRRError(RuntimeError):
    """code holds the NVSDK_NGX_Result (0xBAD0xxxx) or 0xCDA00000 | CUresult."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


_lib = None
_live = weakref.WeakSet()


def _shutdown():
    """Features have to be released before NGX itself."""
    for feature in list(_live):
        feature.close()
    _lib.dlssrr_shutdown()


def _load(log_dir, log_level):
    """Loads the shim and initialises NGX once per process."""
    global _lib
    if _lib is not None:
        return _lib
    path = os.path.join(_HERE, "libdlssrr_cuda.so")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing, run build.sh")
    lib = ct.CDLL(path)
    for name in ("init", "shutdown", "caps", "create", "evaluate", "stats", "destroy"):
        getattr(lib, "dlssrr_" + name).restype = ct.c_uint
    lib.dlssrr_last_error.restype = lib.dlssrr_result_name.restype = ct.c_char_p
    lib.dlssrr_result_name.argtypes = [ct.c_uint]
    lib.dlssrr_init.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_int]
    lib.dlssrr_caps.argtypes = [ct.POINTER(_Caps)]
    lib.dlssrr_create.argtypes = [ct.POINTER(_Create), ct.POINTER(ct.c_void_p)]
    lib.dlssrr_evaluate.argtypes = [ct.c_void_p, ct.POINTER(_Frame), _floats, ct.POINTER(_Timing)]
    lib.dlssrr_stats.argtypes = [ct.c_void_p, ct.POINTER(ct.c_ulonglong)]
    lib.dlssrr_destroy.argtypes = [ct.c_void_p]

    features = os.path.realpath(os.path.join(_SDK, "lib", f"Linux_{os.uname().machine}", "rel"))
    os.makedirs(log_dir, exist_ok=True)
    _check(lib, lib.dlssrr_init(features.encode(), log_dir.encode(), log_level))
    _lib = lib
    atexit.register(_shutdown)
    return lib


def _check(lib, code):
    if code != 1:
        raise DlssRRError(code, lib.dlssrr_last_error().decode())


def _image(name, array, shape):
    """Contiguous float32 copy or view; surplus channels (RGBA textures) are dropped."""
    array = np.asarray(array)
    if array.ndim == 3 and array.shape[:2] == shape[:2]:
        if len(shape) == 2 and array.shape[2] == 1:
            array = array[..., 0]
        elif len(shape) == 3 and array.shape[2] > shape[2]:
            array = array[..., :shape[2]]
    if array.shape != shape:
        raise ValueError(f"{name} has shape {array.shape}, expected {shape}")
    return np.ascontiguousarray(array, dtype=np.float32)


def _ngx_matrices(world_to_view, view_to_clip):
    """NGX reads row vectors (v @ M) and only handles a camera along +z.

    If w = -z the z axis of view space is flipped in both matrices, which leaves their product unchanged."""
    view = np.asarray(world_to_view, np.float64).reshape(4, 4)
    proj = np.asarray(view_to_clip, np.float64).reshape(4, 4)
    if proj[3, 2] < 0:
        flip = np.diag([1.0, 1.0, -1.0, 1.0])
        view, proj = flip @ view, proj @ flip
    return np.ascontiguousarray(view.T, np.float32), np.ascontiguousarray(proj.T, np.float32)


def specular_albedo(f0, roughness, n_dot_v):
    """Average specular reflectance for the view direction (EnvBRDFApprox2, guide appendix).

    f0 (..., 3), linear roughness (...), n_dot_v (...) -> (..., 3)."""
    f0 = np.asarray(f0, np.float32)
    v = np.abs(np.asarray(n_dot_v, np.float32))
    a = np.asarray(roughness, np.float32) ** 2
    a3, v2, v3 = a * a * a, v * v, v * v * v
    bias = ((0.99044 - 1.28514 * v) + (1.29678 - 0.755907 * v) * a) / (
        (1.0 + 2.92338 * v + 59.4188 * v3) + (20.3225 - 27.0302 * v + 222.592 * v3) * a
        + (121.563 + 626.13 * v + 316.627 * v3) * a3)
    scale = ((0.0365463 + 3.32707 * v) + (9.0632 - 9.04756 * v) * a) / (
        (1.0 + 3.59685 * v2 - 1.36772 * v3) + (9.04401 - 16.3174 * v2 + 9.22949 * v3) * a
        + (5.56589 + 19.7886 * v2 - 20.2123 * v3) * a3)
    bias = np.maximum(bias, 0)[..., None] * np.clip(f0[..., 1:2] * 50, 0, 1)
    return (f0 * np.maximum(scale, 0)[..., None] + bias).astype(np.float32)


class DlssRR:
    """One DLSS-RR feature with its own temporal history.

    preset   "default" (F in SDK 310.9.16), "D", "E" or "F"
    quality  None picks the mode from the scale: 1:1 is "dlaa", 1:2 is "performance"
    """

    def __init__(self, render_w, render_h, out_w=None, out_h=None, *, preset="default", quality=None,
                 hw_depth=False, depth_inverted=False, log_dir=os.path.join(_HERE, "logs"), log_level=1):
        self._handle = ct.c_void_p()
        self._lib = _load(log_dir, log_level)
        self.render_w, self.render_h = int(render_w), int(render_h)
        self.out_w, self.out_h = int(out_w or render_w), int(out_h or render_h)
        desc = _Create(self.render_w, self.render_h, self.out_w, self.out_h, QUALITY[quality], PRESETS[preset],
                       int(hw_depth), int(depth_inverted), 0)
        _check(self._lib, self._lib.dlssrr_create(ct.byref(desc), ct.byref(self._handle)))
        _live.add(self)
        self.last_ms = None       # GPU ms of the evaluation, from CUDA events
        self.last_timing = None   # dict: event_ms, sync_ms, submit_ms, upload_ms, download_ms

    def denoise(self, color, diffuse_albedo, specular_albedo, normal, roughness, depth, motion,
                specular_guide=None, jitter=(0.0, 0.0), world_to_view=None, view_to_clip=None,
                reset=False, *, frame_time_ms=0.0):
        if not self._handle:
            raise RuntimeError("DlssRR is closed")
        h, w = self.render_h, self.render_w
        # keep every array referenced until the call returns
        images = {
            "color": _image("color", color, (h, w, 3)),
            "diffuse_albedo": _image("diffuse_albedo", diffuse_albedo, (h, w, 3)),
            "specular_albedo": _image("specular_albedo", specular_albedo, (h, w, 3)),
            "normal": _image("normal", normal, (h, w, 3)),
            "roughness": _image("roughness", roughness, (h, w)),
            "depth": _image("depth", depth, (h, w)),
            "motion": _image("motion", motion, (h, w, 2)),
        }
        if specular_guide is not None:
            if np.ndim(specular_guide) == 3 and np.shape(specular_guide)[2] >= 2:
                images["specular_motion"] = _image("specular_guide (motion)", specular_guide, (h, w, 2))
            else:
                if world_to_view is None or view_to_clip is None:
                    raise ValueError("a hit-distance specular_guide needs world_to_view and view_to_clip")
                images["specular_hit_distance"] = _image("specular_guide (hit distance)", specular_guide, (h, w))
        if world_to_view is not None and view_to_clip is not None:
            images["world_to_view"], images["view_to_clip"] = _ngx_matrices(world_to_view, view_to_clip)

        frame = _Frame(mv_scale_x=1.0, mv_scale_y=1.0, frame_time_ms=frame_time_ms, reset=int(bool(reset)))
        # NGX wants the shift of the image, which is opposite to the shift of the sample position
        frame.jitter_x, frame.jitter_y = -float(jitter[0]), -float(jitter[1])
        for name, array in images.items():
            setattr(frame, name, array.ctypes.data_as(_floats))

        out = np.empty((self.out_h, self.out_w, 3), np.float32)
        timing = _Timing()
        _check(self._lib, self._lib.dlssrr_evaluate(self._handle, ct.byref(frame), out.ctypes.data_as(_floats),
                                                    ct.byref(timing)))
        self.last_timing = {n: getattr(timing, n) for n, _ in _Timing._fields_}
        self.last_ms = timing.event_ms
        return out

    def capabilities(self):
        caps = _Caps()
        _check(self._lib, self._lib.dlssrr_caps(ct.byref(caps)))
        return {n: getattr(caps, n) for n, _ in _Caps._fields_}

    def vram_bytes(self):
        size = ct.c_ulonglong()
        _check(self._lib, self._lib.dlssrr_stats(self._handle, ct.byref(size)))
        return size.value

    def close(self):
        if self._handle:
            self._lib.dlssrr_destroy(self._handle)
            self._handle = ct.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
