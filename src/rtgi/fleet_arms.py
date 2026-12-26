"""Arms for the fleet renderer. One dispatch per pass covers every world."""

import numpy as np, slangpy as spy
from .gpu import device, buf, kernels, Timer
from .fleet import K, N_STATIC, N_PROP, NL
from .arms import SHARC

FLEET_SHARC = {
    **SHARC,
    "voxel": 0.08,
    "mode": 1,
    "jitter": 1.0,
    "capacity": 1 << 22,
    "accum_frames": 10,
    "stale_frames": 32,
}


class FleetArm:
    spans, arm = ("tlas", "render"), 0

    def __init__(self, fg, cfg, seed=0):
        self.fg, self.seed, self.frame = fg, seed, 0
        self.r = {"spp": 1.0, "max_bounce": 8, "rr_start": 3, "cone_threshold": 3.5, "mode": 0, **cfg.get("render", {})}
        self.name = cfg.get("name", type(self).__name__)
        W, (x, y) = fg.W, fg.res
        self.n = W * x * y
        self.o = dict(gOutD=buf(stride=16, count=self.n), gOutI=buf(stride=16, count=self.n))
        self.seen = buf(np.zeros(W, np.uint32), 4)
        self.setup(cfg)
        self.k = self.kernel(self.r["mode"], 0)

    def kernel(self, mode, acc):
        return kernels(
            "fleet.slang",
            ["fleet_render"],
            {
                "ARM": self.arm,
                "MODE": mode,
                "RR_START": self.r["rr_start"],
                "ACCUMULATE": acc,
                "SCENE_TEXTURES": 0,
                "TEX_LOD": 0,
                "NO_NEE": 0,
                **self.defines(),
            },
        )["fleet_render"]

    def base(self):
        return {
            **self.fg.vars(),
            "gFrame": self.frame,
            "gSeed": self.seed * 7919 + 17,
            "gInstPerWorld": K,
            "gFirstPerson": N_STATIC + N_PROP,
        }

    def draw(self, enc, k=None, out=None, spp=None, frame=None, seed_off=0):
        x, y = self.fg.res
        v = {
            **self.base(),
            **self.cache_vars(),
            **(out or self.o),
            "gSeen": self.seen,
            "gSpp": float(spp or self.r["spp"]),
            "gMaxBounce": self.r["max_bounce"],
            "gConeThreshold": float(self.r["cone_threshold"]),
        }
        if frame is not None:
            v["gFrame"] = frame
            v["gSeed"] += seed_off
        (k or self.k).dispatch(spy.uint3(x, y, self.fg.W), vars=v, command_encoder=enc)

    def step(self, enc, T, i, t):
        """Frame t of the loaded episodes; i is the timer slot."""
        self.fg.upload(enc, t)
        with T.span(enc, i, "tlas"):
            self.fg.build(enc)
        self.update(enc, T, i)
        enc.clear_buffer(self.seen)
        enc.global_barrier()
        with T.span(enc, i, "render"):
            self.draw(enc)
        self.frame += 1

    def probe(self, spp, batch=32, mode=None, seed_off=1_000_003):
        """Many samples with the cache frozen (or none), for the frame that is currently on the GPU."""
        k = self.kernel(self.r["mode"] if mode is None else mode, 1)
        o = {x: buf(np.zeros((self.n, 4), np.float32), 16) for x in ("gOutD", "gOutI")}
        d = device()
        for i in range(max(1, int(np.ceil(spp / batch)))):
            enc = d.create_command_encoder()
            self.draw(enc, k, o, batch, i, seed_off)
            enc.global_barrier()
            d.submit_command_buffer(enc.finish())
        d.wait()
        D, I = self.np(o["gOutD"]), self.np(o["gOutI"])
        w = D[..., 3:4]
        return D[..., :3] / w, I[..., :3] / w

    def np(self, b):
        return b.to_numpy().view(np.float32).reshape(self.fg.W, self.fg.res[1], self.fg.res[0], 4)

    def image(self):
        return self.np(self.o["gOutD"])[..., :3].copy(), self.np(self.o["gOutI"])[..., :3].copy()

    def seen_np(self):
        return self.seen.to_numpy().view(np.uint32).copy()

    def setup(self, cfg):
        pass

    def reset(self):
        pass

    def defines(self):
        return {}

    def cache_vars(self):
        return {}

    def update(self, enc, T, i):
        pass


class FleetPT(FleetArm):
    pass


class FleetSharc(FleetArm):
    spans, arm = ("tlas", "update", "resolve", "render"), 1

    def setup(self, cfg):
        c = self.c = {**FLEET_SHARC, **cfg.get("sharc", {})}
        self.r["mode"] = c["mode"]
        n = c["capacity"]
        z = lambda s: buf(np.zeros(s * n, np.uint8), s)
        self.b = dict(gShHash=z(8), gShAccum=z(32 if c["sh"] else 16), gShResolved=z(24 if c["sh"] else 16))
        d = {
            **self.defines(),
            "ARM": 1,
            "FLEET": 1,
            "SCENE_TEXTURES": 0,
            "TEX_LOD": 0,
            "RR_START": self.r["rr_start"],
            "NO_NEE": 0,
        }
        self.ku, self.kr = (
            kernels("sharc_update.slang", [e], {**d, "SHARC_UPDATE": u})[e]
            for e, u in (("sharc_update", 1), ("sharc_resolve", 0))
        )

    def defines(self):
        c = self.c
        return {
            "SHARC_ENABLE_SH_ENCODING": c["sh"],
            "SHARC_MATERIAL_DEMODULATION": c["demod"],
            "SHARC_SEPARATE_EMISSIVE": 1,
            "SHARC_ENABLE_FADE_ACCELERATION": c["fade"],
            "SHARC_ENABLE_RESPONSIVE_LIGHTING": 0,
            "SHARC_PROPAGATION_DEPTH": c["prop_depth"],
            "SHARC_RESAMPLING_DEPTH_MIN": c["resample_min"],
            "SHARC_SAMPLE_NUM_THRESHOLD": c["sample_threshold"],
            "SHARC_ENABLE_GLSL": 0,
            "SHARC_BLEND_ADJACENT_LEVELS": 0,
            "SH_INDIRECT": int(c["mode"] == 1),
        }

    def cache_vars(self):
        c = self.c
        return {
            **self.b,
            "gShCapacity": c["capacity"],
            "gShScale": float(2.0**21 / c["voxel"]),
            "gShLevelBias": -20.0,
            "gShCam": spy.float3(0),
            "gShRadianceScale": float(c["radiance_scale"]),
            "gShJitter": float(c["jitter"]),
        }  # level bias -20 clamps every lookup to level 1: one voxel size everywhere

    def update(self, enc, T, i):
        c, (x, y) = self.c, self.fg.res
        t = c["tile"]
        tiles = spy.uint2(-(-x // t), -(-y // t))
        v = {
            **self.base(),
            **self.cache_vars(),
            "gTiles": tiles,
            "gTile": t,
            "gUpdBounce": c["bounces"],
            "gShMinRough": float(c["min_rough"]),
            "gShFirefly": float(c["firefly"]),
            "gShAccumFrames": c["accum_frames"],
            "gShStale": c["stale_frames"],
            "gShResponsiveFrames": 4,
            "gShCamPrev": spy.float3(0),
            "gShMovingLight": 0,
        }
        with T.span(enc, i, "update"):
            self.ku.dispatch(spy.uint3(tiles.x, tiles.y, self.fg.W), vars=v, command_encoder=enc)
        with T.span(enc, i, "resolve"):
            self.kr.dispatch(spy.uint3(c["capacity"], 1, 1), vars=v, command_encoder=enc)

    def stats(self):
        h = self.b["gShHash"].to_numpy().view(np.uint64)
        return dict(
            entries=int((h != 0).sum()),
            occupancy=float((h != 0).mean()),
            kb_per_world=sum(b.size for b in self.b.values()) / self.fg.W / 1024,
        )


def run(arm, frames=None, on_frame=None, timer=None):
    """Play the loaded episodes; returns GPU ms per span and frame."""
    d = device()
    F = list(frames if frames is not None else range(arm.fg.f.T))
    T = timer or Timer(len(F), arm.spans)
    for i, t in enumerate(F):
        enc = d.create_command_encoder()
        arm.step(enc, T, i, t)
        d.submit_command_buffer(enc.finish())
        if on_frame:
            d.wait()
            on_frame(i, t, arm)
        elif i % 8 == 7:
            d.wait()
    d.wait()
    return T.results()
