"""Record targets must average to the renderer's own indirect image, and directLight() to its direct image."""

import sys, numpy as np
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
import slangpy as spy
from rtgi import gpu, fleet as F, fleet_arms as A

W, res = 32, (128, 96)
fg = F.FleetGPU(W, res).load(F.Fleet(W, 32, 5))
a = A.FleetPT(fg, dict(render=dict(max_bounce=64, rr_start=5)))
A.run(a, [0])
D, I = a.probe(2048)
Dd, _ = a.probe(2048, mode=2)
d = gpu.device()
N = res[0] * res[1]
k = gpu.kernels("records.slang", ["make_records"], dict(NV=2, SCENE_TEXTURES=0, TEX_LOD=0, NO_NEE=0))["make_records"]
b = gpu.buf(stride=96, count=W * N * 2)
acc = 0
n = 256
for i in range(n):
    k.dispatch(
        spy.uint3(N, W, 1), vars={**fg.vars(), "gFrame": i, "gSeed": 3, "gR": N, "gMaxB": 64, "gGrid": 1, "gRec": b}
    )
    acc = acc + b.to_numpy().view(np.float32).reshape(W, res[1], res[0], 2, 24)[..., 0, 20:23].astype(np.float64)
Y = acc / n
r1 = Y.mean((1, 2, 3)) / I.mean((1, 2, 3))
r2 = Dd.mean((1, 2, 3)) / np.maximum(D.mean((1, 2, 3)), 1e-6)
ok = abs(Y.mean() / I.mean() - 1) < 0.01 and abs(Dd.mean() / D.mean() - 1) < 0.01
print(
    f"{'PASS' if ok else 'FAIL'} record targets / rendered indirect light: {Y.mean() / I.mean():.4f} (worlds {r1.min():.3f}..{r1.max():.3f}); direct light: {Dd.mean() / D.mean():.4f} (worlds {r2.min():.3f}..{r2.max():.3f})"
)
sys.exit(not ok)
