"""Fairly tuned path-tracing and SHaRC baselines on eval seed 4242.

Every trial renders the same frame 200 times before scoring. SHaRC uses 48-bounce cache-update paths and the path tracer uses 48-bounce rendering.
"""

import sys, os, csv, gc, json, subprocess
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
import numpy as np
from rtgi import fleet as F, fleet_arms as A, evalset

W, RES, T, FRAMES, WARM = 256, (128, 96), 30, 200, 30
OUT = R / "outputs/tune_baselines.csv"
GRID = dict(voxel=[0.3, 0.4, 0.6, 1.0, 1.5], tile=[1, 2, 4], accum_frames=[30, 60, 120], jitter=[0.0, 0.5, 1.0])
START = dict(voxel=0.3, tile=2, accum_frames=30, jitter=1.0)
ORDER = ("voxel", "tile", "accum_frames", "jitter")
FIELDS = (
    "method",
    "mode",
    "spp",
    "voxel",
    "tile",
    "accum_frames",
    "stale_frames",
    "jitter",
    "error",
    "brightness",
    "ms",
    "tlas_ms",
    "update_ms",
    "resolve_ms",
    "render_ms",
    "entries",
    "occupancy",
)


def other_gpu_processes():
    p = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], capture_output=True, text=True
    )
    me = str(os.getpid())
    return [x.strip() for x in p.stdout.splitlines() if x.strip() and x.split(",", 1)[0].strip() != me]


def timed_run(arm):
    before = other_gpu_processes()
    ms = A.run(arm, [T] * FRAMES)
    after = other_gpu_processes()
    if before or after:
        raise RuntimeError(f"GPU timing contaminated: before={before} after={after}")
    return ms


def score(arm, z):
    ms = timed_run(arm)
    d, i = arm.image()
    err = evalset.rel(i, z["I"], z["mask"])
    brightness = float(i[z["mask"]].mean() / z["I"][z["mask"]].mean())
    parts = {k: float(np.nanmedian(v[WARM:])) for k, v in ms.items()}
    row = dict(
        error=err,
        brightness=brightness,
        ms=sum(parts.values()),
        tlas_ms=parts.get("tlas", np.nan),
        update_ms=parts.get("update", np.nan),
        resolve_ms=parts.get("resolve", np.nan),
        render_ms=parts.get("render", np.nan),
    )
    if hasattr(arm, "stats"):
        st = arm.stats()
        row.update(entries=st.get("entries", ""), occupancy=st.get("occupancy", ""))
    return row


def append(row):
    new = not OUT.exists()
    with OUT.open("a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in FIELDS})


def run_pt(fg, z, spp):
    x = A.FleetPT(fg, dict(render=dict(spp=spp, max_bounce=48, rr_start=5)))
    row = dict(method="path_tracing", mode="", spp=spp, **score(x, z))
    append(row)
    print("PT", json.dumps(row, default=str), flush=True)
    del x
    gc.collect()
    return row


def run_sharc(fg, z, mode, s):
    c = dict(
        mode=mode,
        bounces=48,
        voxel=float(s["voxel"]),
        tile=int(s["tile"]),
        accum_frames=int(s["accum_frames"]),
        stale_frames=max(32, int(s["accum_frames"])),
        jitter=float(s["jitter"]),
    )
    x = A.FleetSharc(fg, dict(render=dict(max_bounce=48, rr_start=5), sharc=c))
    row = dict(method="sharc", spp=1, **c, **score(x, z))
    row.pop("bounces", None)
    append(row)
    print("SHARC", json.dumps(row, default=str), flush=True)
    del x
    gc.collect()
    return row


def lower_value(key, x):
    if key == "voxel":
        return round(float(x) / 1.5, 6)
    if key == "tile":
        return int(x) // 2 if int(x) >= 2 else None
    if key == "accum_frames":
        return max(1, int(x) // 2) if int(x) > 1 else None
    return None


def upper_value(key, x):
    if key == "voxel":
        return round(float(x) * 1.5, 6)
    if key == "tile":
        return int(x) * 2
    if key == "accum_frames":
        return int(x) * 2
    return None


def extend_edges(best, vals, extended):
    """If the current best is at a list edge, add one value beyond that edge once."""
    for key in ("voxel", "tile", "accum_frames"):
        vals[key] = sorted(set(vals[key]))
        if best[key] == vals[key][0] and (key, "lo", best[key]) not in extended:
            extended.add((key, "lo", best[key]))
            v = lower_value(key, best[key])
            if v is not None and v not in vals[key]:
                vals[key].insert(0, v)
                print(f"extended {key} downward to {v}", flush=True)
        if best[key] == vals[key][-1] and (key, "hi", best[key]) not in extended:
            extended.add((key, "hi", best[key]))
            v = upper_value(key, best[key])
            if v is not None and v not in vals[key]:
                vals[key].append(v)
                print(f"extended {key} upward to {v}", flush=True)


def tune_mode(fg, z, mode):
    vals = {k: list(v) for k, v in GRID.items()}
    extended = set()
    cache = {}

    def ev(s):
        key = tuple(float(s[k]) for k in ORDER)
        if key not in cache:
            cache[key] = run_sharc(fg, z, mode, s)
        return cache[key]

    best = dict(START)
    best_row = ev(best)
    while True:
        extend_edges(best, vals, extended)
        improved = False
        for key in ORDER:
            for v in sorted(set(vals[key])):
                if v == best[key]:
                    continue
                cand = dict(best)
                cand[key] = v
                row = ev(cand)
                if row["error"] < best_row["error"] - 1e-12:
                    best, best_row, improved = cand, row, True
        if not improved:
            break
    print(
        f"BEST mode {mode}: {json.dumps(best)} error {best_row['error']:.6f} brightness {best_row['brightness']:.3f} ms {best_row['ms']:.3f}",
        flush=True,
    )
    return best, best_row


def main():
    z = evalset.load(4242, T)
    fg = F.FleetGPU(W, RES).load(F.Fleet(W, 64, 4242))
    print(f"reference noise upper bound {evalset.rel(z['I2'], z['I'], z['mask']):.4f}", flush=True)
    if OUT.exists():
        OUT.unlink()
    for spp in (1, 4, 16):
        run_pt(fg, z, spp)
    best = {}
    for mode in (1, 0):
        best[mode] = tune_mode(fg, z, mode)
    overall = min((v[1] for v in best.values()), key=lambda r: r["error"])
    print(
        f"OVERALL_BEST_SHARC mode {overall['mode']} voxel {overall['voxel']} tile {overall['tile']} accum {overall['accum_frames']} jitter {overall['jitter']} error {overall['error']:.6f} brightness {overall['brightness']:.3f} ms {overall['ms']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
