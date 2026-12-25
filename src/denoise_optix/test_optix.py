"""Self-test of the OptiX denoiser shim: error before and after, flow sign and unit, exposure, GPU time.

    python test_optix.py [WIDTHxHEIGHT] [--json FILE]     default 960x540; exit status 1 if a check fails

The scene is a flat, bumpy, textured wall seen head-on. The view either stays still or slides by a whole number
of pixels per frame, so the ground truth and the flow are exact. Noise is new in every frame and has mean 1.
"""

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from optix_denoiser import OptixDenoiser

FRAMES = 16
TAIL = 8  # reported errors are means over the last TAIL frames
PAN = (6, -3)  # the image content moves by this many pixels per frame: right and up
EPS = 1e-2  # relative MSE = mean((image - truth)^2 / (truth^2 + EPS))
KINDS = {"TEMPORAL": (True, False), "TEMPORAL_AOV": (True, True), "HDR": (False, False), "AOV": (False, True)}


def smooth_noise(rng, w, h, cell):
    """Random values in 0..1 on a coarse grid, bicubically enlarged. Does not repeat."""
    grid = rng.random((h // cell + 2, w // cell + 2), np.float32)
    return np.asarray(Image.fromarray(grid).resize((w, h), Image.BICUBIC))


def make_world(rng, w, h):
    """Noise-free albedo, camera-space normal and HDR radiance of the wall, each h x w x 3."""
    albedo = np.full((h, w, 3), 0.5, np.float32)
    for _ in range(w * h // 2000):  # overlapping discs and boxes in random colours
        r, cx, cy = rng.integers(6, 50), rng.integers(0, w), rng.integers(0, h)
        y, x = np.ogrid[max(cy - r, 0) : min(cy + r, h), max(cx - r, 0) : min(cx + r, w)]
        disc = (x - cx) ** 2 + (y - cy) ** 2 < r * r
        inside = disc if rng.random() < 0.6 else np.ones_like(disc)
        albedo[y[0, 0] : y[-1, 0] + 1, x[0, 0] : x[0, -1] + 1][inside] = rng.uniform(0.05, 0.9, 3)
    grain = 0.5 * smooth_noise(rng, w, h, 3) + 0.5 * smooth_noise(rng, w, h, 11)
    albedo = np.clip(albedo * (0.5 + grain)[..., None], 0.02, 0.95)

    height = 45 * smooth_noise(rng, w, h, 90) + 12 * smooth_noise(rng, w, h, 35)
    slope_down, slope_right = np.gradient(height)
    normal = np.stack([-slope_right, slope_down, np.ones_like(height)], -1)  # +y is up, rows run down
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)

    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    light = np.full((h, w, 3), 0.05, np.float32)
    for _ in range(7):
        direction = np.array([*rng.uniform(-0.8, 0.8, 2), 0.7], np.float32)
        facing = np.maximum(normal @ (direction / np.linalg.norm(direction)), 0)
        cx, cy, radius = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0.1, 0.35) * w
        pool = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * radius**2))
        light += (facing * pool)[..., None] * (rng.uniform(0.7, 1.0, 3) * np.exp(rng.uniform(-1, 2))).astype(np.float32)
    return albedo, normal, albedo * light


def make_noise(rng, w, h):
    """Multiplicative noise like one-sample path tracing: gamma with variance 2, colour jitter, fireflies. Mean 1."""
    grain = rng.standard_gamma(0.5, (h, w, 1), np.float32) / 0.5
    chroma = np.exp(0.2 * rng.standard_normal((h, w, 3), np.float32) - 0.2**2 / 2)
    chance, gain = 1e-3, 100
    firefly = np.where(rng.random((h, w, 1), np.float32) < chance, gain, 1) / (1 + chance * (gain - 1))
    return (grain * chroma * firefly).astype(np.float32)


def view(world, w, h, t, pan):
    """The w x h window of the world at frame t; its content moves by pan pixels per frame."""
    margin_x, margin_y = FRAMES * abs(PAN[0]), FRAMES * abs(PAN[1])
    x = (margin_x if pan[0] > 0 else 0) - t * pan[0]
    y = (margin_y if pan[1] > 0 else 0) - t * pan[1]
    return [layer[y : y + h, x : x + w] for layer in world]


def follows_flow(cur, prev, flow):
    """True if cur[y, x] == prev[y - flow_y, x - flow_x] wherever both pixels exist."""
    fx, fy = flow
    h, w = cur.shape[:2]
    a = cur[max(fy, 0) : h + min(fy, 0), max(fx, 0) : w + min(fx, 0)]
    b = prev[max(-fy, 0) : h + min(-fy, 0), max(-fx, 0) : w + min(-fx, 0)]
    return np.array_equal(a, b)


def measure(dn, frames, noise, flow=(0, 0), reset_every_frame=False):
    """Denoise the sequence and average its errors over the last TAIL frames."""
    h, w = noise[0].shape[:2]
    field = np.broadcast_to(np.float32(flow), (h, w, 2))
    mx, my = FRAMES * abs(PAN[0]), FRAMES * abs(PAN[1])  # width of the border that enters the view during the pan
    result = {"after": [], "after_interior": [], "flicker": [], "brightness": []}
    previous = None
    dn.reset()
    for t, ((albedo, normal, truth), n) in enumerate(zip(frames, noise)):
        if reset_every_frame:
            dn.reset()
        out = dn.denoise(truth * n, albedo, normal, field)
        if t >= FRAMES - TAIL:
            weight = 1 / (truth**2 + EPS)
            error = (out - truth) ** 2 * weight
            result["after"].append(error.mean())
            result["after_interior"].append(error[my:-my, mx:-mx].mean())
            result["flicker"].append(((out - previous) ** 2 * weight).mean())
            result["brightness"].append(out.mean() / truth.mean())
        previous = out
    return {key: float(np.mean(values)) for key, values in result.items()}


def error_before(frames, noise):
    """Relative MSE of the noisy input over the same frames that measure() uses."""
    pairs = list(zip(frames, noise))[-TAIL:]
    return float(np.mean([np.mean((truth * n - truth) ** 2 / (truth**2 + EPS)) for (_, _, truth), n in pairs]))


def other_gpu_processes():
    query = ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
    pids = subprocess.run(query, capture_output=True, text=True).stdout.split()
    return {int(p) for p in pids if p.isdigit()} - {os.getpid()}


def time_invoke(dn, inputs, warmup=15, count=45, attempts=6):
    """GPU milliseconds of back-to-back invokes at full clocks. Repeats while another process shares the GPU."""
    for attempt in range(attempts):
        others = other_gpu_processes()
        samples = []
        for _ in range(warmup + count):
            dn.denoise(*inputs)
            samples.append((dn.last_ms, dn.last_wall_ms))
        others |= other_gpu_processes()
        if not others:
            break
        if attempt < attempts - 1:
            time.sleep(1)
    gpu, wall = np.array(samples[warmup:]).T
    return {
        "median": float(np.median(gpu)),
        "min": float(gpu.min()),
        "p95": float(np.percentile(gpu, 95)),
        "wall_median": float(np.median(wall)),
        "gpu_shared_with_other_processes": bool(others),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("size", nargs="?", default="960x540")
    parser.add_argument("--json")
    args = parser.parse_args()
    w, h = map(int, args.size.split("x"))
    checks = {}

    rng = np.random.default_rng(1)
    world = make_world(rng, w + FRAMES * abs(PAN[0]), h + FRAMES * abs(PAN[1]))
    noise = [make_noise(rng, w, h) for _ in range(FRAMES)]
    still = [view(world, w, h, 0, (0, 0))] * FRAMES
    pan = [view(world, w, h, t, PAN) for t in range(FRAMES)]
    noise_mean = float(np.mean([n.mean() for n in noise]))
    checks["noise has mean 1 within 1 %"] = abs(noise_mean - 1) < 0.01
    checks["scene obeys current[y, x] == previous[y - flow_y, x - flow_x]"] = all(
        follows_flow(cur[2], prev[2], PAN) for prev, cur in zip(pan, pan[1:])
    )
    denoisers = {kind: OptixDenoiser(w, h, *flags) for kind, flags in KINDS.items()}
    results = {"size": [w, h], "noise_mean": noise_mean}

    before = error_before(still, noise)
    results["static"] = {"before": before}
    print(f"OptiX denoiser {w}x{h}, relative MSE (eps {EPS}) over frames {FRAMES - TAIL + 1}-{FRAMES} of {FRAMES}")
    print(f"\nstatic, before {before:.4g}\n{'':14s}{'after':>9s}{'flicker':>9s}{'brightness':>12s}   without history")
    for kind, dn in denoisers.items():
        r = results["static"][kind] = measure(dn, still, noise)
        line = f"{kind:14s}{r['after']:9.4f}{r['flicker']:9.5f}{r['brightness']:12.3f}"
        checks[f"static {kind}: error falls at least 100-fold"] = r["after"] < before / 100
        if dn.temporal:
            alone = results["static"][kind + ", reset every frame"] = measure(dn, still, noise, reset_every_frame=True)
            line += f"   after {alone['after']:.4f} flicker {alone['flicker']:.5f}"
            checks[f"static {kind}: history lowers flicker"] = r["flicker"] < alone["flicker"] / 1.5
        print(line)

    before = error_before(pan, noise)
    results["pan"] = {"before": before, "pixels_per_frame": PAN}
    print(f"\npan, content moves {PAN} pixels per frame (+x right, +y down), before {before:.4g}")
    x, y = PAN
    flows = {
        "current - previous": (x, y),
        "previous - current": (-x, -y),
        "y sign flipped": (x, -y),
        "x sign flipped": (-x, y),
        "zero": (0, 0),
        "half length": (x / 2, y / 2),
        "1.5 x length": (1.5 * x, 1.5 * y),
    }
    for kind, dn in denoisers.items():
        if not dn.temporal:
            r = results["pan"][kind] = measure(dn, pan, noise)
            print(f"{kind:14s}{'':34s}{r['after']:9.4f}   interior {r['after_interior']:.4f}")
            continue
        errors = {name: measure(dn, pan, noise, flow) for name, flow in flows.items()}
        errors["reset every frame"] = measure(dn, pan, noise, reset_every_frame=True)
        results["pan"][kind] = errors
        for name, r in errors.items():
            vector = str(flows.get(name, ""))
            print(f"{kind:14s}{name:20s}{vector:14s}{r['after']:9.4f}   interior {r['after_interior']:.4f}")
        best = min(flows, key=lambda name: errors[name]["after"])
        checks[f"pan {kind}: flow = current - previous has the lowest error of all flows"] = best == "current - previous"
        checks[f"pan {kind}: error falls at least 100-fold"] = errors["current - previous"]["after"] < before / 100

    albedo, normal, truth = still[0]
    noisy = truth * noise[0]
    zero = np.zeros((h, w, 2), np.float32)
    for kind, dn in denoisers.items():
        dn.reset()
        first = dn.denoise(noisy, albedo, normal, zero)
        fresh = OptixDenoiser(w, h, *KINDS[kind]).denoise(noisy, albedo, normal, zero)
        checks[f"{kind}: first frame after reset() equals that of a new denoiser"] = np.array_equal(first, fresh)
        dn.reset()
        scaled = dn.denoise(100 * noisy, albedo, normal, zero) / 100
        checks[f"{kind}: 100 x brighter input gives 100 x brighter output within 1 %"] = (
            np.abs(scaled - first).mean() < 0.01 * first.mean()
        )

    print("\nGPU ms per optixDenoiserInvoke, back to back")
    results["gpu_ms"] = {}
    for kind, dn in denoisers.items():
        r = results["gpu_ms"][kind] = time_invoke(dn, (noisy, albedo, normal, zero))
        note = "   GPU SHARED WITH ANOTHER PROCESS, use min" if r["gpu_shared_with_other_processes"] else ""
        print(f"{kind:14s}median {r['median']:6.2f}   min {r['min']:6.2f}   p95 {r['p95']:6.2f}{note}")

    print()
    for name, ok in checks.items():
        print("pass" if ok else "FAIL", name)
    results["checks"] = {name: bool(ok) for name, ok in checks.items()}
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
