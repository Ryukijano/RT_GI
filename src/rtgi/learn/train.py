"""Train the state prior or state prior + closed-form memory, starting from outputs/proto_state.pt.

Usage: python -m rtgi.learn.train state|memory [seed] [seconds]
"""

import sys, time, argparse
from pathlib import Path

R = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(R / "src"))
import numpy as np
import torch, slangpy as spy, torch.nn as nn

torch.set_float32_matmul_precision("high")
from rtgi import gpu, fleet as F, fleet_arms as A
from rtgi.learn import data, model as Mo
from rtgi import evalset

p = argparse.ArgumentParser()
p.add_argument("mode", choices=("state", "memory"))
p.add_argument("seed", type=int, nargs="?", default=0)
p.add_argument("seconds", type=float, nargs="?", default=42)
args = p.parse_args()
mode, seed, secs = args.mode, args.seed, args.seconds
torch.manual_seed(seed)

SEED = 4242
W, X, Y, T = 256, 128, 96, 30
evalset.make(SEED, T)
z = evalset.load(SEED, T)
I_img = torch.from_numpy(z["I"]).cuda()
mask_img = torch.from_numpy(z["mask"]).cuda()
I = I_img.reshape(-1, 3)
NR = 256
seed0 = 30_000 + 1000 * seed
D = data.Records(NR, R=1536, NV=2, seed0=seed0, frames_per_fleet=8)
fg = F.FleetGPU(W, (X, Y)).load(F.Fleet(W, 64, SEED))
kern = gpu.kernels("records.slang", ["make_records"], dict(NV=1, SCENE_TEXTURES=0, TEX_LOD=0, NO_NEE=0))["make_records"]
kern2 = gpu.kernels("records.slang", ["make_records"], dict(NV=2, SCENE_TEXTURES=0, TEX_LOD=0, NO_NEE=0))[
    "make_records"
]


def grab(k, Rn, NV, grid, seed_):
    n = W * Rn * NV
    b = D.d.create_buffer(size=n * 96, struct_size=96, usage=gpu.U | spy.BufferUsage.shared)
    v = b.to_torch(spy.DataType.float32).view(n, 24)
    e = D.d.create_command_encoder()
    fg.upload(e, T)
    fg.build(e)
    e.global_barrier()
    k.dispatch(
        spy.uint3(Rn, W, 1),
        vars={**fg.vars(), "gFrame": 1, "gSeed": seed_, "gR": Rn, "gMaxB": 32, "gGrid": grid, "gRec": b},
        command_encoder=e,
    )
    D.d.submit_command_buffer(e.finish())
    D.d.wait()
    return v.clone()


tq = grab(kern, X * Y, 1, 1, 1)
ts = torch.from_numpy(fg.f.state(T)).cuda()
ok = tq[:, 15] > 0
w = tq[:, 3].long()
full = Mo.demod(tq[:, 12:15], tq[:, 16:19]) * Mo.scale(ts)[w, None]


def rel(x):
    return evalset.rel(x.reshape(W, Y, X, 3), I_img, mask_img)


ck = torch.load(R / "outputs/proto_state.pt")
net = Mo.LightModel(**ck["kw"]).cuda()
net.load_state_dict(ck["sd"])
d = net.d
loglam = nn.Parameter(torch.full((d,), 3.0, device="cuda"))
params = list(net.parameters()) + ([loglam] if mode == "memory" else [])


def accumulate(rec, st, nroom, Wb):
    """Per-room sufficient statistics. rec is ordered by room with equal counts."""
    r = rec
    phi = net.phi(r, st[r[:, 3].long()]).view(nroom, -1, d)
    m = (r[:, 15] > 0).view(nroom, -1, 1)
    y = Mo.target(r, st).view(nroom, -1, 3)
    res = y - phi @ Wb.transpose(1, 2)
    phi = phi * m
    return phi.transpose(1, 2) @ phi, phi.transpose(1, 2) @ (res * m)


def solve(Aa, bb):
    return torch.linalg.solve(Aa + torch.diag(loglam.exp() + 1e-3), bb).transpose(1, 2)


opt = torch.optim.Adam(params, 7e-4, betas=(0.9, 0.99))
t0 = time.time()
it = 0
while time.time() - t0 < secs:
    for g in opt.param_groups:
        g["lr"] = 7e-4 * (0.5 * (1 + np.cos(np.pi * min((time.time() - t0) / secs, 1))) * 0.9 + 0.1)
    rec, st = D.next()
    per = len(rec) // NR
    rec = rec.view(NR, per, 24)
    perm = torch.randperm(per, device="cuda")
    nc = int(per * 0.75)
    ctx, q = rec[:, perm[:nc]], rec[:, perm[nc:]]
    Wb = net.room(st)
    if mode == "memory":
        k = int(np.exp(np.random.uniform(np.log(32), np.log(nc)))) if np.random.rand() > 0.1 else 0
        if k:
            c = ctx[:, :k].reshape(-1, 24)
            Aa, bb = accumulate(c, st, NR, Wb)
            s = float(np.exp(np.random.uniform(0, np.log(40))))
            Wb = Wb + solve(Aa * s, bb * s)  # s imitates longer accumulation
    q = q.reshape(-1, 24)
    q = q[q[:, 15] > 0]
    y = Mo.target(q, st)
    o = net(q, st, W=Wb)
    e = (o - y) / (o.detach().clamp(min=0) + 0.05)
    loss = (e * e).clamp(max=1e4).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    it += 1

torch.save(dict(sd=net.state_dict(), kw=ck["kw"], loglam=loglam.detach()), R / f"outputs/model_{mode}_{seed}.pt")
print(
    f"{mode}: seed {seed}, {it} steps; reference noise floor {evalset.rel(torch.from_numpy(z['I2']).cuda().view(-1, 3).reshape(W, Y, X, 3), I_img, mask_img):.4f} (upper bound from a 1024-sample repeat)",
    flush=True,
)
with torch.no_grad():
    Wt = net.room(ts)
    phiq = torch.cat([net.phi(a, ts[a[:, 3].long()]) for a in tq.split(1 << 19)]).view(W, -1, d)

    def show(label, Wm):
        P = (phiq @ Wm.transpose(1, 2)).reshape(-1, 3).clamp(min=0) * full
        print(
            f"  {label:>22}: bounced-light error {rel(P):.4f}, brightness {(P[ok].mean() / I[ok].mean()).item():.3f}",
            flush=True,
        )

    show("state only", Wt)
    if mode == "memory":
        Aa = torch.zeros(W, d, d, device="cuda")
        bb = torch.zeros(W, d, 3, device="cuda")
        have = 0
        seed_ = 100
        for target in (8192, 32768, 131072):
            while have < target:
                c = grab(kern2, 2048, 2, 0, seed_)
                seed_ += 1
                a_, b_ = accumulate(c, ts, W, Wt)
                Aa += a_
                bb += b_
                have += 4096
            show(f"+ {target} samples/room", Wt + solve(Aa, bb))
