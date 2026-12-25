"""PyTorch version of the per-room closed-form light memory.

The Vulkan pass only traces visible-surface records, context records and direct light. The sufficient statistics, ridge solve and network evaluation are PyTorch so the renderer logic can be checked before porting the point network to a shader.
"""
import numpy as np
import torch
import slangpy as spy

from . import gpu, fleet_arms as A
from .learn import model as Mo

X, Y = 128, 96


def accumulate(net, loglam, rec, st, nroom, W0, A, b, forget=1.0):
    """Accumulate per-room sufficient statistics from context records only.

    ``rec`` is ordered by room with an equal number of records per room. Records with weight zero are masked out. The residual uses the same room matrix ``W0`` that the output uses before correction.
    """
    d = net.d
    r = rec
    phi = net.phi(r, st[r[:, 3].long()]).view(nroom, -1, d)
    m = (r[:, 15] > 0).view(nroom, -1, 1)
    y = Mo.target(r, st).view(nroom, -1, 3)
    res = y - phi @ W0.transpose(1, 2)
    phi = phi * m
    A = forget * A + phi.transpose(1, 2) @ phi
    b = forget * b + phi.transpose(1, 2) @ (res * m)
    return A, b


def solve(net, loglam, A, b):
    """Solve the per-room ridge systems and return corrections as W x 3 x d."""
    return torch.linalg.solve(A + torch.diag(loglam.exp() + 1e-3), b).transpose(1, 2)


class TorchMemoryRenderer:
    """Render one frame at a time with the memory correction evaluated in PyTorch."""

    def __init__(self, fg, model_path, paths_per_room=6144, forget=1.0, memory=True, seed=100, direct_spp=1):
        self.d = gpu.device(interop=True)
        self.fg, self.W, self.paths, self.forget, self.memory, self.seed = fg, fg.W, int(paths_per_room), float(forget), bool(memory), int(seed)
        ck = torch.load(model_path)
        self.net = Mo.LightModel(**ck["kw"]).cuda()
        self.net.load_state_dict(ck["sd"])
        self.net.eval()
        self.loglam = ck["loglam"].detach().clone().cuda()
        self.kvis = gpu.kernels("records.slang", ["make_records"], dict(NV=1, SCENE_TEXTURES=0, TEX_LOD=0, NO_NEE=0))["make_records"]
        self.kctx = gpu.kernels("records.slang", ["make_records"], dict(NV=2, SCENE_TEXTURES=0, TEX_LOD=0, NO_NEE=0))["make_records"]
        self.direct = A.FleetPT(fg, dict(render=dict(mode=2, spp=direct_spp, max_bounce=48, rr_start=5)))
        self.frame_index = 0
        self.vis_buf = self.vis_view = self.ctx_buf = self.ctx_view = None
        self._make_buffers()
        self.reset()

    def _shared_records(self, n):
        b = self.d.create_buffer(size=n * 96, struct_size=96, usage=gpu.U | spy.BufferUsage.shared)
        return b, b.to_torch(spy.DataType.float32).view(n, 24)

    def _make_buffers(self):
        self.vis_buf, self.vis_view = self._shared_records(self.W * X * Y)
        if self.memory:
            self.ctx_buf, self.ctx_view = self._shared_records(self.W * self.paths * 2)

    def reset(self):
        d = self.net.d
        self.A = torch.zeros(self.W, d, d, device="cuda")
        self.b = torch.zeros(self.W, d, 3, device="cuda")
        self.frame_index = 0

    def set_paths(self, paths):
        paths = int(paths)
        if paths != self.paths:
            self.paths = paths
            if self.memory:
                self.ctx_buf, self.ctx_view = self._shared_records(self.W * self.paths * 2)

    def step(self, t):
        """Render frame ``t`` and return direct light, bounced light, their sum and the matrices used."""
        d = self.d
        enc = d.create_command_encoder()
        self.fg.upload(enc, t)
        self.fg.build(enc)
        enc.global_barrier()
        vars_ = self.fg.vars()
        self.kvis.dispatch(spy.uint3(X * Y, self.W, 1), vars={**vars_, "gFrame": 1, "gSeed": 1, "gR": X * Y, "gMaxB": 32, "gGrid": 1, "gRec": self.vis_buf}, command_encoder=enc)
        if self.memory:
            self.kctx.dispatch(spy.uint3(self.paths, self.W, 1), vars={**vars_, "gFrame": 1, "gSeed": self.seed + self.frame_index, "gR": self.paths, "gMaxB": 32, "gGrid": 0, "gRec": self.ctx_buf}, command_encoder=enc)
        enc.clear_buffer(self.direct.seen)
        enc.global_barrier()
        self.direct.draw(enc)
        d.submit_command_buffer(enc.finish())
        d.wait()

        st = torch.from_numpy(self.fg.f.state(t)).cuda()
        with torch.no_grad():
            W0 = self.net.room(st)
            if self.memory:
                self.A, self.b = accumulate(self.net, self.loglam, self.ctx_view, st, self.W, W0, self.A, self.b, self.forget)
                dW = solve(self.net, self.loglam, self.A, self.b)
                Wuse = W0 + dW
            else:
                dW = torch.zeros_like(W0)
                Wuse = W0
            tq = self.vis_view
            w = tq[:, 3].long()
            phi = torch.cat([self.net.phi(a, st[a[:, 3].long()]) for a in tq.split(1 << 19)]).view(self.W, -1, self.net.d)
            full = Mo.demod(tq[:, 12:15], tq[:, 16:19]) * Mo.scale(st)[w, None]
            I = (phi @ Wuse.transpose(1, 2)).reshape(-1, 3).clamp(min=0) * full
            I = I.view(self.W, Y, X, 3).clone()
            torch.cuda.synchronize()

        self.direct.frame += 1
        self.frame_index += 1
        D, _ = self.direct.image()
        Dt = torch.from_numpy(D).cuda()
        return dict(D=Dt, I=I, image=Dt + I, W0=W0, dW=dW, state=st)
