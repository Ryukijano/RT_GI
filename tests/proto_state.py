"""Can a shared network predict bounced light in unseen rooms from the simulator state alone? Error against converged images."""

import sys, time, json, numpy as np
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
import torch

torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")
from rtgi import gpu, fleet as F, fleet_arms as A, metrics as M
from rtgi.learn import data, model as Mo

kw = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
secs = float(kw.pop("secs", 45))
lr = kw.pop("lr", 2e-3)
tag = kw.pop("tag", "state")
torch.manual_seed(0)
D = data.Records(256, R=256, NV=2)
W, (X, Y) = 256, D.fg.res
cache = R / "outputs/fleet_test_a.npz"


def test_views():  # 256 unseen worlds: per-pixel inputs and converged bounced light
    f = F.Fleet(W, 64, 1)
    fg = F.FleetGPU(W, (X, Y)).load(f)
    t = 30
    if not cache.exists():
        a = A.FleetPT(fg, dict(render=dict(max_bounce=48, rr_start=5)))
        A.run(a, [t])
        Dd, I = a.probe(4096)
        np.savez(cache, D=Dd, I=I)
    z = np.load(cache)
    g = data.Records.__new__(data.Records)
    g.__dict__.update(D.__dict__)
    g.fg = fg
    g.R, g.NV = X * Y, 1
    g.k = gpu.kernels("records.slang", ["make_records"], dict(NV=1, SCENE_TEXTURES=0, TEX_LOD=0, NO_NEE=0))[
        "make_records"
    ]
    n = W * X * Y
    import slangpy as spy

    g.buf = D.d.create_buffer(size=n * 96, struct_size=96, usage=gpu.U | spy.BufferUsage.shared)
    g.view = g.buf.to_torch(spy.DataType.float32).view(n, 24)
    r, s = g.sample(t, grid=1, R=X * Y)
    return r, s, torch.from_numpy(z["I"]).cuda().view(-1, 3), torch.from_numpy(z["D"]).cuda().view(-1, 3)


tr, ts, I, Dr = test_views()
ok = tr[:, 15] > 0
w = tr[:, 3].long()
full = Mo.demod(tr[:, 12:15], tr[:, 16:19]) * Mo.scale(ts)[w, None]


def rel(x, y, k=None):
    e = 0.01 * y.view(W, -1).mean(1)[w][:, None]
    q = ((x - y) ** 2 / (y**2 + e**2)).mean(1)
    q = q[ok]
    return q.sort()[0][: int(len(q) * 0.999)].mean().item()


net = Mo.LightModel(**kw).cuda()
opt = torch.optim.Adam(net.parameters(), lr, betas=(0.9, 0.99))
ema = {k: v.clone() for k, v in net.state_dict().items()}
S = torch.cat([torch.from_numpy(F.Fleet(256, 16, 5000 + i).state(t)) for i in range(4) for t in (0, 9)])
net.mu.copy_(S.mean(0))
net.sd.copy_(S.std(0) + 0.05)
it = 0
t0 = time.time()
nxt = 5
log = []
print(
    f"trunk inputs {net.nin}, trunk params {sum(p.numel() for p in net.trunk.parameters())}, branch params {sum(p.numel() for p in net.branch.parameters())}; constant-prediction error {rel(torch.zeros_like(I) + I.mean(0), I):.3f}",
    flush=True,
)
while time.time() - t0 < secs:
    for g in opt.param_groups:
        g["lr"] = lr * min(1, it / 200) * (0.5 * (1 + np.cos(np.pi * min((time.time() - t0) / secs, 1))) * 0.95 + 0.05)
    rec, st = D.next()
    rec = rec[rec[:, 15] > 0]
    y = Mo.target(rec, st)
    for b in torch.randperm(len(rec), device="cuda").chunk(2):
        o = net(rec[b], st)
        e = (o - y[b]) / (o.detach().clamp(min=0) + 0.05)
        loss = (e * e).clamp(max=1e4).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        it += 1
    k = min(0.999, it / (it + 100))
    [ema[n].lerp_(v, 1 - k) if v.is_floating_point() else None for n, v in net.state_dict().items()]
    if time.time() - t0 > nxt or time.time() - t0 >= secs:
        keep = {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict(ema)
        with torch.no_grad():
            P = torch.cat([net(a, ts) for a in tr.split(1 << 19)]).clamp(min=0) * full
        net.load_state_dict(keep)
        b4 = lambda q: q.view(W, Y // 4, 4, X // 4, 4, 3).mean((2, 4)).view(-1, 3)
        print(
            f"  {time.time() - t0:5.0f}s {it:6d} steps: unseen rooms, bounced light error {rel(P, I):.4f}, whole image {rel(P + Dr, I + Dr):.4f}, brightness {(P.mean() / I.mean()).item():.3f}",
            flush=True,
        )
        nxt += max(8, secs / 6)
        log.append(P)
torch.save(dict(sd=ema, kw=kw), R / f"outputs/proto_{tag}.pt")
np.save(R / f"outputs/proto_{tag}_pred.npy", log[-1].view(W, Y, X, 3).cpu().numpy()[:64])
