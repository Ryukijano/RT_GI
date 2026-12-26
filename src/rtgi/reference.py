"""Ground truth: the same path tracer without any cache, 64 bounces with Russian roulette, two independent halves."""

import json, time, hashlib, numpy as np
from .gpu import ROOT
from .arms import PathTracer

REF = dict(max_bounce=64, rr_start=4)


def reference(sg, res, phase=0.0, seconds=20.0, cam=None, poses=None, force=False):
    """Cached under a fingerprint of geometry, materials, poses, lights and camera. Returns dict D, I (mean of both halves), DA, IA, DB, IB, spp."""
    key = f"{sg.scene.name}_{res[0]}x{res[1]}_p{phase:.4f}_{sg.key(phase, poses, cam)}"
    f = ROOT / "outputs/refs" / f"{key}.npz"
    if f.exists() and not force:
        z = np.load(f)
        if float(z["seconds"]) >= seconds * 0.99:
            return {k: z[k] for k in z.files}
    a = PathTracer(sg, res, dict(arm="none", render=dict(REF, spp=1)))
    t0 = time.time()
    a.probe(phase, 64, cam, 16, 5, poses)
    dt = (time.time() - t0) / 64
    t0 = time.time()
    a.probe(phase, 256, cam, 32, 5, poses)
    dt = (time.time() - t0) / 256
    spp = int(max(256, seconds / 2 / dt) // 32 * 32)
    DA, IA = a.probe(phase, spp, cam, 32, 900_001, poses)
    DB, IB = a.probe(phase, spp, cam, 32, 1_800_019, poses)
    o = dict(
        D=(DA + DB) / 2, I=(IA + IB) / 2, DA=DA, IA=IA, DB=DB, IB=IB, spp=np.array(2 * spp), seconds=np.array(seconds)
    )
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, **o)
    return o
