"""Path tracing and SHaRC on the same 256 unseen rooms as the prototype, same error measure, after a warm-up on frames 0..30."""

import sys, json, numpy as np
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from rtgi import gpu, fleet as F, fleet_arms as A

W, res, t = 256, (128, 96), 30
f = F.Fleet(W, 64, 1)
fg = F.FleetGPU(W, res).load(f)
z = np.load(R / "outputs/fleet_test_a.npz")
I, D = z["I"], z["D"]
m = I.sum(-1) > 0


def rel(x, y):
    e = 0.01 * y.mean((1, 2, 3), keepdims=True)
    q = (((x - y) ** 2) / (y**2 + e**2)).mean(-1)[m]
    k = int(len(q) * 0.999)
    return float(np.partition(q, k)[:k].mean())


r = A.FleetPT(fg, dict(render=dict(max_bounce=48, rr_start=5)))
A.run(r, [t])
a, b = r.probe(2048, seed_off=11)[1], r.probe(2048, seed_off=12)[1]
print(f"noise floor of the 4096-sample reference: {rel(a, b) / 4:.4f}", flush=True)
cfgs = (
    [("path traced", A.FleetPT, dict(render=dict(spp=s))) for s in (1, 4)]
    + [
        ("sharc gather", A.FleetSharc, dict(sharc=dict(mode=0, voxel=v, accum_frames=n)))
        for v, n in ((0.1, 10), (0.2, 10), (0.2, 30))
    ]
    + [
        ("sharc primary", A.FleetSharc, dict(sharc=dict(mode=1, voxel=v, accum_frames=n, tile=tl)))
        for v, n, tl in ((0.1, 10, 4), (0.2, 10, 4), (0.2, 30, 4), (0.3, 30, 4), (0.2, 30, 2), (0.3, 30, 2))
    ]
)
for n, C, c in cfgs:
    x = C(fg, c)
    ms = A.run(x, range(0, t + 1))
    d, i = x.image()
    s = {k: float(np.nanmedian(v[8:])) for k, v in ms.items()}
    print(
        f"{n:14s} {json.dumps(c)}: {sum(s.values()):5.2f} ms, bounced light error {rel(i, I):7.3f}, whole image {rel(i + d, I + D):7.3f}, brightness {i.mean() / I.mean():.3f}"
        + (f", table {x.stats()['occupancy']:.0%} full" if hasattr(x, "stats") else ""),
        flush=True,
    )
