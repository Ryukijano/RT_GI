"""Directional albedo of the GGX lobe: renderer (convex sphere in a white environment) against direct quadrature in NumPy."""

import sys, numpy as np
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from rtgi import gpu, arms
from rtgi.scene import Mesh, Scene


def quad(alpha, mu, n=1500):
    ct = (np.arange(n) + 0.5) / n
    ph = (np.arange(n) + 0.5) / n * np.pi
    C, P = np.meshgrid(ct, ph, indexing="ij")
    S = np.sqrt(1 - C * C)
    v = np.array([np.sqrt(1 - mu * mu), 0, mu])
    l = np.stack([S * np.cos(P), S * np.sin(P), C])
    h = l + v[:, None, None]
    h /= np.linalg.norm(h, axis=0)
    lam = lambda c: 0.5 * (np.sqrt(1 + alpha**2 * (1 - c * c) / (c * c)) - 1)
    D = alpha**2 / (np.pi * (h[2] ** 2 * (alpha**2 - 1) + 1) ** 2)
    return float((D / (1 + lam(mu) + lam(C)) / (4 * mu)).mean() * 2 * np.pi)


res = (321, 321)
ok = True
for rough in (0.3, 0.6, 1.0):
    g = Mesh()
    g.sphere([0, 0, 0], 1, g.mat("m", [1] * 3, rough, 1, 1), 512, 256)
    sc = Scene("s", g, dict(pos=[0, 0, 60], look=[0, 0, 0], fov=2.2), lambda s: [], env=(1, 1, 1))
    D, I = arms.make(gpu.SceneGPU(sc), res, dict(arm="none", render=dict(max_bounce=8, rr_start=100))).probe(0, 4096)
    x = (D + I).mean(-1)
    t = np.tan(np.radians(1.1)) * 60
    yy, xx = np.mgrid[:321, :321]
    r = np.hypot((xx + 0.5) / 321 * 2 - 1, (yy + 0.5) / 321 * 2 - 1) * t
    for mu in (0.98, 0.7, 0.4):
        rr = np.sqrt(1 - mu * mu)
        m = np.abs(r - rr) < 0.01
        a, b = x[m].mean(), quad(rough**2, mu)
        ok &= abs(a - b) < 0.01
        print(
            f"{'PASS' if abs(a - b) < 0.01 else 'FAIL'} roughness {rough} cos {mu}: renderer {a:.4f}, quadrature {b:.4f}"
        )
sys.exit(not ok)
