"""Endless training samples from freshly randomised worlds, shared with PyTorch without copies."""

import threading, queue, numpy as np, slangpy as spy, torch
from .. import gpu, fleet as F

FIELDS = 24


class Records:
    """W worlds x R paths x NV vertices per call. Worlds change every call; new episodes are built in a background thread."""

    def __init__(self, W=256, res=(128, 96), R=256, NV=2, seed0=10_000, frames_per_fleet=6, T=64, workers=2, maxb=32):
        self.d = gpu.device(interop=True)
        self.fg = F.FleetGPU(W, res)
        self.W, self.R, self.NV, self.maxb, self.T, self.fpf = W, R, NV, maxb, T, frames_per_fleet
        self.k = gpu.kernels("records.slang", ["make_records"], dict(NV=NV, SCENE_TEXTURES=0, TEX_LOD=0, NO_NEE=0))[
            "make_records"
        ]
        n = W * R * NV
        self.buf = self.d.create_buffer(
            size=n * FIELDS * 4, struct_size=FIELDS * 4, usage=gpu.U | spy.BufferUsage.shared
        )
        self.view = self.buf.to_torch(spy.DataType.float32).view(n, FIELDS)
        self.i = 0
        self.q = queue.Queue(6)
        self.seed = seed0
        self.lock = threading.Lock()
        self.left = []
        for _ in range(workers):
            threading.Thread(target=self._work, daemon=True).start()

    def _work(self):
        while True:
            with self.lock:
                s = self.seed
                self.seed += 1
            self.q.put(F.Fleet(self.W, self.T, s))

    def next(self):
        if not self.left:
            f = self.q.get()
            self.fg.load(f)
            self.left = list(np.random.default_rng(f.seed).choice(self.T, self.fpf, replace=False))
        return self.sample(int(self.left.pop()))

    def sample(self, t, grid=0, R=None, seed=1, frame=None):
        enc = self.d.create_command_encoder()
        self.fg.upload(enc, t)
        self.fg.build(enc)
        enc.global_barrier()
        self.i += 1
        self.k.dispatch(
            spy.uint3(R or self.R, self.W, 1),
            vars={
                **self.fg.vars(),
                "gFrame": self.i if frame is None else frame,
                "gSeed": seed,
                "gR": R or self.R,
                "gMaxB": self.maxb,
                "gGrid": grid,
                "gRec": self.buf,
            },
            command_encoder=enc,
        )
        self.d.submit_command_buffer(enc.finish())
        self.d.wait()
        return self.view.clone(), torch.from_numpy(self.fg.f.state(t)).cuda()
