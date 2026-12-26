"""Equal-time measurement: calibrate samples per pixel to a GPU budget, run lighting scenarios, score against references."""

import os, json, time, subprocess, copy, numpy as np
from . import gpu, arms, metrics as M
from .reference import reference

RES = (1920, 1080)
SPEED = dict(
    diffuse_room=1 / 288, glossy_gallery=1 / 312, thin_partitions=1 / 444, warehouse=1 / 1200, sponza=1 / 900
)  # light phase per frame, about 1 m/s at 60 fps
START, STEP_TO = 0.2, 0.8


def block(x, b=4):
    h, w = x.shape[0] // b * b, x.shape[1] // b * b
    return x[:h, :w].reshape(h // b, b, w // b, b, -1).mean((1, 3))


def med(t):
    return {
        k: float(np.nanmedian(v[len(v) // 3 :])) if np.isfinite(v[len(v) // 3 :]).any() else 0.0 for k, v in t.items()
    }


def merged(base, **kw):
    c = copy.deepcopy(base)
    for k, v in kw.items():
        c.setdefault(k, {}).update(v)
    return c


def gpu_state():
    q = (
        subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.gr,power.draw,temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
        )
        .stdout.strip()
        .split(", ")
    )
    p = (
        subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
        .stdout.strip()
        .splitlines()
    )
    return dict(
        clock_mhz=q[0],
        watts=q[1],
        temp_c=q[2],
        other_compute=[x for x in p if x and x.split(",")[0].strip() != str(os.getpid())],
    )


def calibrate(cfgs, sg, budgets, res=RES, warm=90, n=36, rounds=3, phase=START):
    """Fits ms = upkeep + a + b*spp for each arm, interleaved. Returns {name: {upkeep, a, b, spans, spp: {budget: s}}}."""
    A = {c["name"]: arms.make(sg, res, c) for c in cfgs}
    out = {k: [] for k in A}
    for a in A.values():
        arms.run(a, warm, lambda f: phase)
    for r in range(rounds):
        for k, a in A.items():
            for s in (1.0, 3.0):
                a.r["spp"] = s
                out[k].append((s, med(arms.run(a, n, lambda f: phase))))
    R = {}
    for k, v in out.items():
        up = {s: float(np.median([t[s] for _, t in v])) for s in A[k].spans if s != "render"}
        r1, r3 = (np.median([t["render"] for s, t in v if s == x]) for x in (1.0, 3.0))
        b = (r3 - r1) / 2
        a = r1 - b
        U = sum(up.values())
        R[k] = dict(
            upkeep=U, spans=up, a=float(a), b=float(b), spp={str(B): round(float((B - U - a) / b), 3) for B in budgets}
        )
    return R


class Refs:
    def __init__(self, sg, res=RES, seconds=16):
        self.sg, self.res, self.sec, self.c = sg, res, seconds, {}

    def __call__(self, phase):
        k = round(phase, 4)
        if k not in self.c:
            r = reference(self.sg, self.res, k, self.sec)
            A, B = r["DA"] + r["IA"], r["DB"] + r["IB"]
            self.c[k] = dict(
                T=r["D"] + r["I"],
                I=r["I"],
                floor=M.relmse(A, B) / 4,
                floor_i=M.relmse(r["IA"], r["IB"]) / 4,
                bfloor=M.relmse(block(A), block(B)) / 4,
                bfloor_i=M.relmse(block(r["IA"]), block(r["IB"])) / 4,
            )
        return self.c[k]


def score_raw(a, ref):
    D, I = a.image()
    T = D + I
    return dict(
        raw=M.relmse(T, ref["T"]) - ref["floor"],
        raw_i=M.relmse(I, ref["I"]) - ref["floor_i"],
        raw_untrimmed=M.relmse(T, ref["T"], 0),
        bias=M.rel_bias(T, ref["T"]),
        bias_i=M.rel_bias(I, ref["I"]),
    )


def score_cache(a, ref, phase, spp=256, halves=True):
    """Cache error on 4x4 blocks with the probe's own sampling noise removed (two halves)."""
    D1, I1 = a.probe(phase, spp // 2, batch=32, seed_off=1_000_003)
    D2, I2 = a.probe(phase, spp // 2, batch=32, seed_off=2_000_003)
    o = {}
    for nm, x, y, r, fl in (
        ("cache", D1 + I1, D2 + I2, ref["T"], ref["bfloor"]),
        ("cache_i", I1, I2, ref["I"], ref["bfloor_i"]),
    ):
        X, Y, Z = block(x), block(y), block(r)
        o[nm] = M.relmse((X + Y) / 2, Z) - M.relmse(X, Y) / 4 - fl
    return o
