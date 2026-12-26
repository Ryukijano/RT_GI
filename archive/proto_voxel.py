"""Voxel memory test in unseen rooms. Same samples, same voxels, same query jitter; only the per-voxel feature differs.
feature = [1, phi(x)]: phi empty -> plain average (hash-grid cache); phi fixed -> linear basis; phi learned -> the proposal."""

import sys, time, numpy as np
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
import torch, slangpy as spy, torch.nn as nn

torch.set_float32_matmul_precision("high")
torch.manual_seed(0)
from rtgi import gpu, fleet as F
from rtgi.learn import data, model as Mo

D = data.Records(128, R=2048, NV=2, seed0=20_000, frames_per_fleet=8)


def y_of(r):
    return r[:, 20:23] / Mo.demod(r[:, 12:15], r[:, 16:19])


def keys(r, size, jit):
    p = r[:, 0:3] / size + (torch.rand_like(r[:, 0:3]) - 0.5) * jit
    c = torch.floor(p).long()
    n = r[:, 4:7]
    ax = n.abs().argmax(1)
    face = ax * 2 + (n.gather(1, ax[:, None])[:, 0] > 0)
    return (((r[:, 3].long() * 4096 + c[:, 0] + 2048) * 4096 + c[:, 1] + 2048) * 4096 + c[:, 2] + 2048) * 8 + face


class Basis(nn.Module):
    def __init__(self, d, kind):
        super().__init__()
        self.kind, self.d = kind, d
        if kind == "learned":
            self.net = Mo.mlp(13, 32, 2, d)
        self.log_l = nn.Parameter(torch.tensor(0.0))

    def forward(self, r, size):
        one = torch.ones_like(r[:, :1])
        l = r[:, 0:3] / size
        l = l - torch.floor(l) - 0.5
        if self.kind == "average":
            return one
        if self.kind == "linear":
            return torch.cat([one, l, r[:, 4:7] - torch.round(r[:, 4:7]), r[:, 8:11] * (1 - r[:, 7:8])], 1)
        return torch.cat([one, self.net(torch.cat([l, r[:, 4:7], r[:, 8:11], r[:, 7:8], r[:, 0:3] / 5], 1))], 1)


def memory(basis, ctx, q, size, jit=1.0):
    """Accumulate A = sum f f^T, b = sum f y^T per voxel (what GPU atomics would do), solve once per voxel, read at the query points."""
    fc, fq, y = basis(ctx, size), basis(q, size), y_of(ctx)
    k = keys(ctx, size, jit)
    u, inv = torch.unique(k, return_inverse=True)
    kq = keys(q, size, jit)
    j = torch.searchsorted(u, kq).clamp(max=len(u) - 1)
    hit = u[j] == kq
    d = fc.shape[1]
    A = (
        torch.zeros(len(u), d * d, device="cuda")
        .index_add_(0, inv, (fc[:, :, None] * fc[:, None, :]).flatten(1))
        .view(-1, d, d)
    )
    b = (
        torch.zeros(len(u), d * 3, device="cuda")
        .index_add_(0, inv, (fc[:, :, None] * y[:, None, :]).flatten(1))
        .view(-1, d, 3)
    )
    reg = torch.full(
        (d,), float(torch.nn.functional.softplus(basis.log_l).detach()) if d == 1 else 1.0, device="cuda"
    ) * (torch.nn.functional.softplus(basis.log_l) * 4)
    reg[0] = 1e-3
    W = torch.linalg.solve(A + torch.diag_embed(reg.expand(len(u), d)), b)
    return (fq[:, None, :] @ W[j])[:, 0], hit


def lookup(basis, ctx, q, size):  # fine voxels, falling back to 4x larger ones, falling back to the room mean
    a, h = memory(basis, ctx, q, size)
    b, h2 = memory(basis, ctx, q, size * 4)
    w = q[:, 3].long()
    cw = ctx[:, 3].long()
    m = torch.zeros(128 * 2, 3, device="cuda").index_add_(0, cw, y_of(ctx))
    n = torch.zeros(128 * 2, device="cuda").index_add_(0, cw, torch.ones(len(cw), device="cuda"))
    return torch.where(h[:, None], a, torch.where(h2[:, None], b, m[w] / n[w, None].clamp(min=1))).clamp(min=0)


# test rooms: the 256 rooms with converged images used by the other prototypes; context = random paths from each robot camera
W, X, Y = 256, 128, 96
f = F.Fleet(W, 64, 1)
fg = F.FleetGPU(W, (X, Y)).load(f)
z = np.load(R / "outputs/fleet_test_a.npz")
I = torch.from_numpy(z["I"]).cuda().view(-1, 3)


def grab(Rn, NV, grid, seed):
    k = gpu.kernels("records.slang", ["make_records"], dict(NV=NV, SCENE_TEXTURES=0, TEX_LOD=0, NO_NEE=0))[
        "make_records"
    ]
    n = W * Rn * NV
    b = D.d.create_buffer(size=n * 96, struct_size=96, usage=gpu.U | spy.BufferUsage.shared)
    v = b.to_torch(spy.DataType.float32).view(n, 24)
    e = D.d.create_command_encoder()
    fg.upload(e, 30)
    fg.build(e)
    e.global_barrier()
    k.dispatch(
        spy.uint3(Rn, W, 1),
        vars={**fg.vars(), "gFrame": 1, "gSeed": seed, "gR": Rn, "gMaxB": 32, "gGrid": grid, "gRec": b},
        command_encoder=e,
    )
    D.d.submit_command_buffer(e.finish())
    D.d.wait()
    return v.clone(), b


tq = grab(X * Y, 1, 1, 1)[0]
ok = tq[:, 15] > 0
w = tq[:, 3].long()
albedo = Mo.demod(tq[:, 12:15], tq[:, 16:19])
ctx = {n: grab(n // 2, 2, 0, 9)[0] for n in (2048, 8192, 32768)}
ctx = {n: c[c[:, 15] > 0] for n, c in ctx.items()}


def rel(x, m):
    e = 0.01 * I.view(W, -1).mean(1)[w][:, None]
    q = ((x - I) ** 2 / (I**2 + e**2)).mean(1)[m]
    return q.sort()[0][: int(len(q) * 0.999)].mean().item()


@torch.no_grad()
def evaluate(basis, n, size):  # in chunks of 32 rooms to bound memory
    out = torch.zeros_like(I)
    c = ctx[n]
    for lo in range(0, W, 32):
        mq = (w >= lo) & (w < lo + 32)
        mc = (c[:, 3] >= lo) & (c[:, 3] < lo + 32)
        q = tq[mq].clone()
        cc = c[mc].clone()
        q[:, 3] -= lo
        cc[:, 3] -= lo
        out[mq] = lookup(basis, cc, q, size)
    return rel(out * albedo, ok)


kinds = [
    ("average", 0, "average"),
    ("linear basis", 9, "linear"),
    ("learned d=3", 3, "learned"),
    ("learned d=7", 7, "learned"),
]
nets = {}
for name, d, kind in kinds:
    torch.manual_seed(0)
    b = Basis(d, kind).cuda()
    opt = torch.optim.Adam(b.parameters(), 5e-3)
    t0 = time.time()
    it = 0
    secs = 14 if kind == "learned" else 4
    while time.time() - t0 < secs:
        rec, _ = D.next()
        rec = rec[rec[:, 15] > 0]
        m = torch.rand(len(rec), device="cuda") < 0.7
        c, q = rec[m], rec[~m]
        size = float(np.exp(np.random.uniform(np.log(0.15), np.log(0.8))))
        o, h = memory(b, c, q, size)
        t = y_of(q)
        e = (o[h] - t[h]) / (o[h].detach().clamp(min=0) + t.mean() * 0.5 + 1e-3)
        loss = (e * e).clamp(max=1e4).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(b.parameters(), 1.0)
        opt.step()
        it += 1
    nets[name] = b
    row = []
    for n in ctx:
        e = {s: evaluate(b, n, s) for s in (0.2, 0.35, 0.6, 1.0)}
        s = min(e, key=e.get)
        row.append(f"{n:>6} samples/room: {e[s]:.4f} (voxel {s} m)")
    print(f"{name:13s} {it:4d} steps | " + " | ".join(row), flush=True)
torch.save({k: v.state_dict() for k, v in nets.items()}, R / "outputs/proto_voxel.pt")
