"""Renderer checks that do not depend on any cache."""

import sys, numpy as np
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from rtgi import gpu, arms, metrics as M
from rtgi.scene import SCENES, Mesh, Scene

ok = True


def check(name, cond, msg):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + ": " + msg, flush=True)


def furnace(rough, metal, spec, base):
    g = Mesh()
    m = g.mat("w", [base] * 3, rough, metal, spec)
    g.sphere([0, 0, 0], 1, m, 128, 64)
    g.sphere([1.8, 0.3, 0.4], 0.6, m, 128, 64)
    g.box([-3, -1.5, -3], [3, -1.05, 3], m)
    return Scene("furnace", g, dict(pos=[0, 0.8, 5], look=[0, -0.2, 0], fov=45), lambda s: [], env=(1, 1, 1))


res = (320, 180)
long = dict(max_bounce=200, rr_start=1000)
for nm, args, lo in (
    ("white Lambert", (1, 0, 0, 1.0), 0.999),
    ("mirror-like metal, roughness 0.1", (0.1, 1, 1, 1.0), 0.97),
):  # rough metals are checked against quadrature in check_ggx.py
    a = arms.make(gpu.SceneGPU(furnace(*args)), res, dict(arm="none", render=long))
    D, I = a.probe(0, 256)
    x = D + I
    check(
        f"furnace {nm}",
        lo <= x.mean() <= 1.001 and x.max() < 1.05 + (nm[0] != "w") * 0.3,
        f"mean {x.mean():.4f}, min {x.min():.4f}, max {x.max():.4f} (1 = energy kept; metals lose the multi-scatter part)",
    )
for s in ("diffuse_room", "glossy_gallery", "thin_partitions"):
    sg = gpu.SceneGPU(SCENES[s]())
    r1 = dict(max_bounce=32, rr_start=4)
    D1, I1 = arms.make(sg, res, dict(arm="none", render=r1)).probe(0.3, 4096)
    D2, I2 = arms.make(sg, res, dict(arm="none", render=dict(r1, no_nee=1))).probe(0.3, 32768, batch=64)
    D3, I3 = arms.make(sg, res, dict(arm="none", render=dict(max_bounce=48, rr_start=1000))).probe(0.3, 2048)
    b = lambda x: x.reshape(res[1] // 20, 20, res[0] // 20, 20, 3).mean((1, 3))
    T, U, V = b(D1 + I1), b(D2 + I2), b(D3 + I3)
    check(
        f"{s} light sampling + MIS vs BSDF sampling only",
        abs(U.mean() / T.mean() - 1) < 0.01,
        f"mean ratio {U.mean() / T.mean():.4f}, worst 20x20 block {np.abs(U / T - 1).max():.3f}",
    )
    check(
        f"{s} Russian roulette vs none",
        abs(V.mean() / T.mean() - 1) < 0.005,
        f"mean ratio {V.mean() / T.mean():.4f}, worst 20x20 block {np.abs(V / T - 1).max():.3f}",
    )
    for arm in ("sharc", "neural"):
        a = arms.make(sg, res, dict(arm=arm, render=dict(r1, cone_threshold=1e9)))
        arms.run(a, 4)
        D4, I4 = a.probe(0.3, 1024)
        W = b(D4 + I4)
        check(
            f"{s} {arm} render path with the cache switched off",
            abs(W.mean() / T.mean() - 1) < 0.01,
            f"mean ratio {W.mean() / T.mean():.4f}",
        )
print("ALL PASS" if ok else "SOME CHECKS FAILED")
sys.exit(not ok)
