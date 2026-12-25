"""PyTorch version of the per-room closed-form light memory.

The Vulkan pass only traces visible-surface records, context records and direct light. The sufficient statistics, ridge solve and network evaluation are PyTorch so the renderer logic can be checked before porting the point network to a shader.
"""
import numpy as np
import torch
import slangpy as spy
from pathlib import Path
from contextlib import nullcontext

from . import gpu, fleet_arms as A
from .learn import model as Mo

X, Y = 128, 96
ROOT = Path(__file__).resolve().parents[2]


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


def _shared_records(d, n):
    b = d.create_buffer(size=n * 96, struct_size=96, usage=gpu.U | spy.BufferUsage.shared)
    return b, b.to_torch(spy.DataType.float32).view(n, 24)


def _pack_trunk(net, d):
    """Pack trunk.0/2/4 weights and biases into the cooperative-vector blob used by mlp.slang."""
    layers = [net.trunk[0], net.trunk[2], net.trunk[4]]
    dims = [(int(x.out_features), int(x.in_features)) for x in layers]
    if dims != [(64, net.nin), (64, 64), (net.d, 64)]:
        raise ValueError(f"unsupported trunk shape {dims}")
    off, descs, o = [], [], 0
    lay, f16 = spy.CoopVecMatrixLayout.training_optimal, spy.DataType.float16
    for r, c in dims:
        descs.append(d.create_coop_vec_matrix_desc(r, c, lay, f16, o))
        off.append(o)
        o = (o + d.get_coop_vec_matrix_size(r, c, lay, f16) + 63) // 64 * 64
        off.append(o)
        o = (o + 2 * r + 63) // 64 * 64
    blob = bytearray(o)
    for i, ((r, c), layer) in enumerate(zip(dims, layers)):
        w = layer.weight.detach().cpu().numpy().astype(np.float16)
        src = d.create_coop_vec_matrix_desc(r, c, spy.CoopVecMatrixLayout.row_major, f16, 0, c * 2)
        d.convert_coop_vec_matrices(blob, [descs[i]], w.tobytes(), [src])
        b = layer.bias.detach().cpu().numpy().astype(np.float16)
        blob[off[2 * i + 1]:off[2 * i + 1] + r * 2] = b.tobytes()
    return bytes(blob), off


class FleetMemory(A.FleetArm):
    """Fleet arm whose visible-surface bounced light is evaluated by memory.slang.

    Context records, sufficient statistics, the ridge solve and the branch network remain in PyTorch. The shader receives the scaled corrected matrix and evaluates only the point trunk.
    """

    arm = 3
    spans = ("tlas", "context", "render")

    def setup(self, cfg):
        mc = dict(model=ROOT / "outputs/model_memory_0.pt", paths=6144, forget=1.0, memory=True, seed=100)
        mc.update(cfg.get("memory", {}))
        self.mc = mc
        self.paths, self.forget, self.memory, self.mem_seed = int(mc["paths"]), float(mc["forget"]), bool(mc["memory"]), int(mc["seed"])
        mp = Path(mc["model"])
        if not mp.is_absolute():
            mp = ROOT / mp
        ck = torch.load(mp)
        self.net = Mo.LightModel(**ck["kw"]).cuda()
        self.net.load_state_dict(ck["sd"])
        self.net.eval()
        self.loglam = ck["loglam"].detach().clone().cuda()
        self.d = gpu.device(interop=True)
        blob, self.nn_offsets = _pack_trunk(self.net, self.d)
        self.netbuf = gpu.buf(np.frombuffer(blob, np.uint8), 1)
        if self.net.nin != 54 or self.net.d != 32:
            raise ValueError("memory.slang currently expects NN_IN=54 and NN_OUT=32")
        self.wbuf = self.d.create_buffer(size=self.fg.W * 3 * self.net.d * 4, struct_size=4, usage=gpu.U | spy.BufferUsage.shared)
        self.wtorch = self.wbuf.to_torch(spy.DataType.float32).view(self.fg.W * 3 * self.net.d)
        self.kctx = gpu.kernels("records.slang", ["make_records"], dict(NV=2, SCENE_TEXTURES=0, TEX_LOD=0, NO_NEE=0))["make_records"]
        self.ctx_buf = self.ctx_view = None
        if self.memory:
            self.ctx_buf, self.ctx_view = _shared_records(self.d, self.fg.W * self.paths * 2)
        self.r["mode"] = 1
        self.frame_index = 0
        self.reset_memory()

    def defines(self):
        o = ",".join(map(str, self.nn_offsets))
        return dict(NN_IN=54, NN_W=64, NN_H=2, NN_OUT=32, NN_OFFSETS=o, NN_GRAD_OFFSETS=o)

    def cache_vars(self):
        return dict(gMemNet=self.netbuf, gMemW=self.wbuf)

    def reset_memory(self):
        d = self.net.d
        self.A = torch.zeros(self.fg.W, d, d, device="cuda")
        self.b = torch.zeros(self.fg.W, d, 3, device="cuda")
        self.frame_index = 0

    def set_paths(self, paths):
        paths = int(paths)
        if paths != self.paths:
            self.paths = paths
            if self.memory:
                self.ctx_buf, self.ctx_view = _shared_records(self.d, self.fg.W * self.paths * 2)

    def _span(self, T, enc, i, name):
        return T.span(enc, i, name) if T is not None and name in T.spans else nullcontext()

    def step(self, enc, T, i, t):
        """One frame. The passed encoder is deliberately unused: Vulkan and PyTorch must synchronise between context tracing and rendering."""
        d = self.d
        e1 = d.create_command_encoder()
        self.fg.upload(e1, t)
        with self._span(T, e1, i, "tlas"):
            self.fg.build(e1)
        e1.global_barrier()
        if self.memory:
            with self._span(T, e1, i, "context"):
                self.kctx.dispatch(spy.uint3(self.paths, self.fg.W, 1), vars={**self.fg.vars(), "gFrame": 1, "gSeed": self.mem_seed + self.frame_index, "gR": self.paths, "gMaxB": 32, "gGrid": 0, "gRec": self.ctx_buf}, command_encoder=e1)
        d.submit_command_buffer(e1.finish())
        d.wait()

        st = torch.from_numpy(self.fg.f.state(t)).cuda()
        with torch.no_grad():
            W0 = self.net.room(st)
            if self.memory:
                self.A, self.b = accumulate(self.net, self.loglam, self.ctx_view, st, self.fg.W, W0, self.A, self.b, self.forget)
                dW = solve(self.net, self.loglam, self.A, self.b)
            else:
                dW = torch.zeros_like(W0)
            Ws = (W0 + dW) * Mo.scale(st)[:, None, None]
            self.wtorch.copy_(Ws.reshape(-1))
            torch.cuda.synchronize()

        e2 = d.create_command_encoder()
        e2.clear_buffer(self.seen)
        e2.global_barrier()
        with self._span(T, e2, i, "render"):
            self.draw(e2)
        d.submit_command_buffer(e2.finish())
        d.wait()
        self.frame += 1
        self.frame_index += 1
