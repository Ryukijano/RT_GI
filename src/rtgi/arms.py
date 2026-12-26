"""The arms. Each one owns its buffers and records its passes; everything else (paths, lights, surfaces) is shared."""

import copy, numpy as np, slangpy as spy
from .gpu import device, buf, kernels, camera_vars, Timer, U

RENDER = dict(spp=1, max_bounce=8, rr_start=3, cone_threshold=3.5)
# RTXPT 1.9 defaults (Rtxpt/Sharc/SharcIntegration.h and Shaders/Bindings/SharcBindings.hlsli)
SHARC = dict(
    tile=4,
    bounces=8,
    scene_scale=35.0,
    level_bias=0.0,
    accum_frames=10,
    stale_frames=64,
    min_rough=0.4,
    capacity=1 << 22,
    firefly=0.0,
    radiance_scale=1e3,
    sh=0,
    demod=1,
    fade=0,
    responsive=0,
    responsive_frames=4,
    prop_depth=3,
    resample_min=2,
    resampling=1,
    sample_threshold=0,
    light_groups=0,
)
NEURAL = dict(
    tile=6,
    bounces=8,
    levels=8,
    fv=1,
    log2t=16,
    stoch=1,
    nhash=1,
    width=32,
    hidden=2,
    outact=0,
    demod=1,
    coarse=2.0,
    fine=0.06,
    cell=0.06,
    verts=2,
    unbiased=1 / 16,
    primary=0.1,
    maxv=4,
    min_rough=0.0,
    firefly=0.0,
    batch=16384,
    steps=4,
    lr_feat=1e-2,
    lr_net=2e-3,
    b1=0.9,
    b2=0.99,
    ema=0.9,
    loss_eps=0.1,
    loss_scale=1024.0,
    grad_clip=0.0,
    freeze_after=0,
)


class Arm:
    spans = ("render",)

    def __init__(self, sg, res, cfg, seed=0, aov=False, accumulate=False):
        self.sg, self.res, self.seed = sg, res, seed
        self.r = {**RENDER, **cfg.get("render", {})}
        self.name = cfg.get("name", self.kind)
        self.frame = 0
        self.jitter = (0.0, 0.0)
        self.prev_pose = None
        n = res[0] * res[1]
        self.aov = aov
        self.out = dict(gOutD=buf(stride=16, count=n), gOutI=buf(stride=16, count=n))
        self.aovs = {k: buf(stride=16, count=n) for k in ("gAovA", "gAovN", "gAovS", "gAovP", "gAovQ")} if aov else {}
        self.setup(cfg)
        self.accumulate = accumulate
        self.k = self._render_kernel(aov, accumulate)

    def _render_kernel(self, aov, acc):
        return kernels(
            "render.slang",
            ["render_main"],
            {
                "ARM": self.arm,
                "RR_START": self.r["rr_start"],
                "WRITE_AOV": int(aov),
                "ACCUMULATE": int(acc),
                "SCENE_TEXTURES": int(bool(self.sg.tex)),
                "TEX_LOD": 0,
                "NO_NEE": self.r.get("no_nee", 0),
                **self.defines(),
            },
        )["render_main"]

    def cam(self, cam):
        return camera_vars(cam or self.sg.scene.cam, self.res)

    def render(self, enc, sv, cv, frame, spp=None, out=None, kernel=None, seed_off=0, cache_view=0.0):
        n = spy.uint3(self.res[0], self.res[1], 1)
        v = {
            **sv,
            **cv,
            **(out or self.out),
            **self.cache_vars(cv),
            **({**self.aovs, "gPrevPose": self.prev_pose} if self.aovs and kernel is None else {}),
            "gJitter": spy.float2(*self.jitter),
            "gFrame": frame,
            "gSeed": self.seed * 7919 + 17 + seed_off,
            "gSpp": float(spp or self.r["spp"]),
            "gMaxBounce": self.r["max_bounce"],
            "gConeThreshold": float(self.r["cone_threshold"]),
            "gCacheView": float(cache_view),
        }
        (kernel or self.k).dispatch(n, vars=v, command_encoder=enc)

    def step(self, enc, timer, tf, phase=0.0, cam=None, poses=None):
        """One frame: scene structure if anything moved, cache maintenance, then the image. tf is the slot in the timer."""
        t = None
        if poses is not None:
            with timer.span(enc, tf, "tlas"):
                t = self.sg.tlas(poses, enc)
        sv, cv = self.sg.vars(phase, t), self.cam(cam)
        self.update(enc, timer, tf, sv, cv)
        with timer.span(enc, tf, "render"):
            self.render(enc, sv, cv, self.frame)
        self.frame += 1

    def probe(self, phase, spp, cam=None, batch=16, seed_off=1_000_003, poses=None):
        """High sample count image with the cache frozen in its current state: isolates cache error from gather noise."""
        k = self._render_kernel(False, True)
        n = self.res[0] * self.res[1]
        o = dict(gOutD=buf(np.zeros((n, 4), np.float32), 16), gOutI=buf(np.zeros((n, 4), np.float32), 16))
        d = device()
        sv, cv = self.sg.vars(phase, self.sg.tlas(poses) if poses is not None else None), self.cam(cam)
        for i in range(max(1, spp // batch)):
            enc = d.create_command_encoder()
            self.render(enc, sv, cv, i, batch, o, k, seed_off)
            d.submit_command_buffer(enc.finish())
        d.wait()
        D, I = (self._np(o[x]) for x in ("gOutD", "gOutI"))
        w = D[..., 3:4]
        return D[..., :3] / w, I[..., :3] / w

    def _np(self, b):
        return b.to_numpy().view(np.float32).reshape(self.res[1], self.res[0], 4).copy()

    def image(self):
        D, I = self._np(self.out["gOutD"]), self._np(self.out["gOutI"])
        w = np.maximum(D[..., 3:4], 1)
        return D[..., :3] / w, I[..., :3] / w

    def aov_np(self):
        return {k[-1]: self._np(b) for k, b in self.aovs.items()}

    def setup(self, cfg):
        pass

    def defines(self):
        return {}

    def cache_vars(self, cv):
        return {}

    def update(self, enc, timer, tf, sv, cv):
        pass

    def stats(self):
        return {}


class PathTracer(Arm):
    kind, arm = "none", 0


class Sharc(Arm):
    kind, arm, spans = "sharc", 1, ("update", "resolve", "render")

    def setup(self, cfg):
        c = self.c = {**SHARC, **cfg.get("sharc", {})}
        n = c["capacity"]
        z = lambda s: buf(np.zeros(s * n, np.uint8), s)
        self.b = dict(gShHash=z(8), gShAccum=z(32 if c["sh"] else 16), gShResolved=z(24 if c["sh"] else 16))
        self.prev_cam = None
        d = {**self.defines(), "SCENE_TEXTURES": int(bool(self.sg.tex)), "TEX_LOD": 2, "RR_START": 3}
        self.ku = kernels("sharc_update.slang", ["sharc_update"], {**d, "SHARC_UPDATE": 1, "ARM": 1})
        self.kr = kernels("sharc_update.slang", ["sharc_resolve"], {**d, "SHARC_UPDATE": 0, "ARM": 1})

    def defines(self):
        c = self.c
        return {
            "SHARC_ENABLE_SH_ENCODING": c["sh"],
            "SHARC_MATERIAL_DEMODULATION": c["demod"],
            "SHARC_SEPARATE_EMISSIVE": 1,
            "SHARC_ENABLE_FADE_ACCELERATION": c["fade"],
            "SHARC_ENABLE_RESPONSIVE_LIGHTING": c["responsive"],
            "SHARC_PROPAGATION_DEPTH": c["prop_depth"],
            "SHARC_RESAMPLING_DEPTH_MIN": c["resample_min"],
            "SHARC_SAMPLE_NUM_THRESHOLD": c["sample_threshold"],
            "SHARC_ENABLE_GLSL": 0,
            "LIGHT_GROUPS": c["light_groups"],
            **({"SHARC_BLEND_ADJACENT_LEVELS": 0} if c["light_groups"] else {}),
            **({} if c["resampling"] else {"SHARC_ENABLE_CACHE_RESAMPLING": 0}),
        }

    def cache_vars(self, cv):
        c = self.c
        return {
            **self.b,
            "gShCapacity": c["capacity"],
            "gShScale": float(c["scene_scale"]),
            "gShLevelBias": float(c["level_bias"]),
            "gShCam": cv["gCamPos"],
            "gShRadianceScale": float(c["radiance_scale"]),
            "gShJitter": 1.0,
        }

    def update(self, enc, timer, tf, sv, cv):
        c = self.c
        t = c["tile"]
        tiles = spy.uint2((self.res[0] + t - 1) // t, (self.res[1] + t - 1) // t)
        v = {
            **sv,
            **cv,
            **self.cache_vars(cv),
            "gTiles": tiles,
            "gTile": t,
            "gFrame": self.frame,
            "gSeed": self.seed * 7919 + 17,
            "gUpdBounce": c["bounces"],
            "gShMinRough": float(c["min_rough"]),
            "gShFirefly": float(c["firefly"]),
            "gShAccumFrames": c["accum_frames"],
            "gShStale": c["stale_frames"],
            "gShResponsiveFrames": c["responsive_frames"],
            "gShCamPrev": self.prev_cam or cv["gCamPos"],
            "gShMovingLight": int(c["responsive"]),
        }
        if c["responsive"]:
            enc.clear_buffer(self.b["gShAccum"])
            enc.global_barrier()
        with timer.span(enc, tf, "update"):
            self.ku["sharc_update"].dispatch(spy.uint3(tiles.x, tiles.y, 1), vars=v, command_encoder=enc)
        with timer.span(enc, tf, "resolve"):
            self.kr["sharc_resolve"].dispatch(spy.uint3(c["capacity"], 1, 1), vars=v, command_encoder=enc)
        self.prev_cam = cv["gCamPos"]

    def stats(self):
        h = self.b["gShHash"].to_numpy().view(np.uint64)
        n = int((h != 0).sum())
        return dict(entries=n, occupancy=n / len(h), mbytes=sum(b.size for b in self.b.values()) / 2**20)


class Neural(Arm):
    kind, arm, spans = "neural", 2, ("update", "train", "render")
    LAY, F16 = spy.CoopVecMatrixLayout.training_optimal, spy.DataType.float16

    def setup(self, cfg):
        c = self.c = {**NEURAL, **cfg.get("neural", {})}
        d = device()
        rng = np.random.default_rng(1000 + self.seed)
        F = 4 * c["fv"]
        self.nin = c["levels"] * F + 16
        W, H = c["width"], c["hidden"]
        dims = [(W, self.nin)] + [(W, W)] * (H - 1) + [(3, W)]
        off, descs, o = [], [], 0
        for r, k in dims:
            descs.append(d.create_coop_vec_matrix_desc(r, k, self.LAY, self.F16, o))
            off.append(o)
            o = (o + d.get_coop_vec_matrix_size(r, k, self.LAY, self.F16) + 63) // 64 * 64
            off.append(o)
            o = (o + 2 * r + 63) // 64 * 64
        blob = bytearray(o)
        self.off, self.np_ = off, o // 2
        for i, (r, k) in enumerate(dims):
            w = (rng.uniform(-1, 1, (r, k)) * np.sqrt(6 / k) * (0.1 if i == H else 1)).astype(np.float16)
            d.convert_coop_vec_matrices(
                blob,
                [descs[i]],
                w.tobytes(),
                [d.create_coop_vec_matrix_desc(r, k, spy.CoopVecMatrixLayout.row_major, self.F16, 0, 2 * k)],
            )
        blob[off[2 * H + 1] : off[2 * H + 1] + 6] = np.full(3, 0.3, np.float16).tobytes()
        w16 = np.frombuffer(bytes(blob), np.float16)
        w32 = w16.astype(np.float32)
        E = c["levels"] << c["log2t"]
        self.entries = E
        feat = rng.uniform(-1e-2, 1e-2, (E * c["fv"], 4)).astype(np.float32)
        self.cap = 1 << 18
        z = lambda n, s: buf(np.zeros(n * s, np.uint8), s)
        self.netT, self.netQ, self.featT = buf(w16, 4), buf(w16, 4), buf(feat.astype(np.float16), 8)
        self.tb = dict(
            gNnRec=buf(stride=32, count=self.cap),
            gNnRecN=z(1, 4),
            gNnFeatT=self.featT,
            gNnNetT=self.netT,
            gNnFeatTW=self.featT,
            gNnFeatF=buf(feat, 16),
            gNnFeatM=z(len(feat), 16),
            gNnFeatV=z(len(feat), 16),
            gNnFeatN=z(E, 4),
            gNnFeatG=z(E * F, 4),
            gNnNetG=z(self.np_, 2),
            gNnNetTW=self.netT,
            gNnNetQW=self.netQ,
            gNnNetF=buf(w32, 4),
            gNnNetM=z(self.np_, 4),
            gNnNetV=z(self.np_, 4),
            gNnNetE=buf(w32, 4),
            gNnLoss=z(2, 4),
        )
        self.it = 0
        self.kt = kernels(
            "neural_train.slang",
            ["nn_begin", "nn_update", "nn_train", "nn_opt_feat", "nn_opt_net", "nn_ema_net"],
            {**self.defines(), "ARM": 2, "SCENE_TEXTURES": int(bool(self.sg.tex)), "TEX_LOD": 2, "RR_START": 3},
        )

    def defines(self):
        c = self.c
        o = ",".join(map(str, self.off))
        return {
            "NN_L": c["levels"],
            "NN_FV": c["fv"],
            "NN_LOG2T": c["log2t"],
            "NN_STOCH": c["stoch"],
            "NN_NHASH": c["nhash"],
            "NN_OUTACT": c["outact"],
            "NN_DEMOD": c["demod"],
            "NN_IN": self.nin,
            "NN_W": c["width"],
            "NN_H": c["hidden"],
            "NN_OUT": 3,
            "NN_OFFSETS": o,
            "NN_GRAD_OFFSETS": o,
            "NN_NPARAM": self.np_,
            "NN_MAXV": c["maxv"],
            "NN_LOG_LOSS": 0,
        }

    def cache_vars(self, cv):
        c = self.c
        return dict(
            gNnFeatQ=self.featT,
            gNnNetQ=self.netQ,
            gNnCell=float(c["cell"]),
            gNnCoarse=float(c["coarse"]),
            gNnRatio=float((c["fine"] / c["coarse"]) ** (1 / max(c["levels"] - 1, 1))),
            gNnExposure=float(self.sg.scene.exposure),
        )

    def update(self, enc, timer, tf, sv, cv):
        c = self.c
        if c["freeze_after"] and self.frame >= c["freeze_after"]:
            return
        t = c["tile"]
        tiles = spy.uint2((self.res[0] + t - 1) // t, (self.res[1] + t - 1) // t)
        S = c["steps"]
        v = {
            **sv,
            **cv,
            **self.cache_vars(cv),
            **self.tb,
            "gTiles": tiles,
            "gTile": t,
            "gFrame": self.frame,
            "gSeed": self.seed * 7919 + 17,
            "gUpdBounce": c["bounces"],
            "gNnRecCap": self.cap,
            "gNnVerts": c["verts"],
            "gNnUnbiased": float(c["unbiased"]),
            "gNnPrimary": float(c["primary"]),
            "gNnMinRough": float(c["min_rough"]),
            "gNnFirefly": float(c["firefly"]),
            "gNnBatch": c["batch"],
            "gNnSteps": S,
            "gNnLossScale": float(c["loss_scale"]),
            "gNnLossEps": float(c["loss_eps"]),
            "gNnGradClip": float(c["grad_clip"]),
            "gNnLrFeat": float(c["lr_feat"]),
            "gNnLrNet": float(c["lr_net"]),
            "gNnB1": float(c["b1"]),
            "gNnB2": float(c["b2"]),
            "gNnEma": float(c["ema"]),
        }
        with timer.span(enc, tf, "update"):
            self.kt["nn_begin"].dispatch(spy.uint3(1, 1, 1), vars=v, command_encoder=enc)
            enc.global_barrier()
            self.kt["nn_update"].dispatch(spy.uint3(tiles.x, tiles.y, 1), vars=v, command_encoder=enc)
        with timer.span(enc, tf, "train"):
            for s in range(S):
                self.it += 1
                w = {**v, "gNnStep": s, "gNnIter": self.it}
                self.kt["nn_train"].dispatch(spy.uint3(c["batch"], 1, 1), vars=w, command_encoder=enc)
                enc.global_barrier()
                self.kt["nn_opt_feat"].dispatch(spy.uint3(self.entries, 1, 1), vars=w, command_encoder=enc)
                self.kt["nn_opt_net"].dispatch(spy.uint3(self.np_, 1, 1), vars=w, command_encoder=enc)
                enc.global_barrier()
            self.kt["nn_ema_net"].dispatch(spy.uint3(self.np_, 1, 1), vars=w, command_encoder=enc)

    def stats(self):
        return dict(
            records=int(self.tb["gNnRecN"].to_numpy().view(np.uint32)[0]),
            touched=int((self.tb["gNnFeatN"].to_numpy().view(np.uint32) > 0).sum()),
            entries=self.entries,
            params=self.np_,
            mbytes_query=(self.featT.size + self.netQ.size) / 2**20,
        )


ARMS = dict(none=PathTracer, sharc=Sharc, neural=Neural)


def make(sg, res, cfg, **k):
    return ARMS[cfg["arm"]](sg, res, cfg, **k)


def run(arm, frames, phase=lambda f: 0.0, cam=lambda f: None, on_frame=None, timer=None, poses=lambda f: None):
    """Render frames; returns GPU ms per span (arrays over frames)."""
    d = device()
    T = timer or Timer(frames, ("tlas",) + arm.spans)
    for f in range(frames):
        enc = d.create_command_encoder()
        arm.step(enc, T, f, phase(f), cam(f), poses(f))
        d.submit_command_buffer(enc.finish())
        if on_frame:
            d.wait()
            on_frame(f, arm)
        elif f % 8 == 7:
            d.wait()
    d.wait()
    return T.results()
