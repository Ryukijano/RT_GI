"""The light-switch test of tests/headroom.py, repeated in the RTXPT kitchen."""

import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rtgi import arms, kitchen, metrics
from rtgi.gpu import SceneGPU, buf, device
from rtgi.viewer import Viewer, halton

OUTPUT, WARM, SAMPLES = (1920, 1080), 60, 4096
SCORED = (1, 8, 32, 64)  # frames after the switch, counting from 1
NAMES = ("no cache", "sharc (RTXPT 1.9)", "ours: one memory per lamp")
METHODS = {
    "no cache": dict(arm="none", render=dict(spp=1)),
    "sharc (RTXPT 1.9)": dict(arm="sharc", render=dict(spp=1)),
    "ours: one memory per lamp": dict(arm="sharc", render=dict(spp=1), sharc=dict(light_groups=4)),
}


def reference(scene, phase, samples, seed=77):
    arm = arms.make(scene, OUTPUT, dict(arm="none", render=dict(max_bounce=48, rr_start=5)))
    kernel, count = arm._render_kernel(False, True), OUTPUT[0] * OUTPUT[1]
    out = {k: buf(np.zeros((count, 4), np.float32), 16) for k in ("gOutD", "gOutI")}
    variables, camera = scene.vars(phase, scene.tlas({})), arm.cam(None)
    for i in range(samples // 8):
        arm.jitter = (halton(i + 1, 2) - 0.5, halton(i + 1, 3) - 0.5)
        encoder = device().create_command_encoder()
        arm.render(encoder, variables, camera, i, 8, out, kernel, seed_off=seed)
        device().submit_command_buffer(encoder.finish())
    device().wait()
    direct, indirect = arm._np(out["gOutD"]), arm._np(out["gOutI"])
    return (direct[..., :3] + indirect[..., :3]) / direct[..., 3:4]


def tonemap(image, exposure):
    x = np.maximum(image[..., :3] * exposure, 0)
    x = np.clip(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)  # ACES fit
    return Image.fromarray((x ** (1 / 2.2) * 255).astype(np.uint8))


def truths(scene):
    """Two independent halves per light state (their difference measures the reference's own noise), cached."""
    path, lamps = ROOT / "outputs/kitchen_truth.npz", str([kitchen.lights(p) for p in (0, 1)])
    if path.exists():
        saved = np.load(path)
        if int(saved["samples"]) == SAMPLES and str(saved["lamps"]) == lamps:
            return {p: saved[f"halves{p}"].astype(np.float32) for p in (0, 1)}
    halves = {p: np.stack([reference(scene, p, SAMPLES // 2, seed) for seed in (77, 500077)]) for p in (0, 1)}
    np.savez(path, samples=SAMPLES, lamps=lamps, **{f"halves{p}": h for p, h in halves.items()})
    return halves


def error_map(image, truth):
    e = 0.01 * float(truth.mean())
    return ((image - truth) ** 2 / (truth**2 + e**2)).mean(-1)


if __name__ == "__main__":
    scene = SceneGPU(kitchen.build())
    halves = truths(scene)
    truth = {phase: h.mean(0) for phase, h in halves.items()}
    for phase, (first, second) in halves.items():
        # the mean of both halves has a quarter of the variance of their difference
        print("reference noise", phase, metrics.relmse(first, second) / 4, flush=True)
    exposure = 0.18 / np.exp(np.log(truth[1].mean(-1) + 1e-4).mean())
    tonemap(truth[0], 0.18 / np.exp(np.log(truth[0].mean(-1) + 1e-4).mean())).save(ROOT / "outputs/kitchen_day_ref.png")
    tonemap(truth[1], exposure).save(ROOT / "outputs/kitchen.png")
    print("reference done", [float(truth[p].mean()) for p in (0, 1)], flush=True)
    rows, maps = [], {}
    for start, end in ((0, 1), (1, 0)):
        for name, config in METHODS.items():
            view = Viewer(scene, config)
            for _ in range(WARM):
                image = view.frame(start, {})
            row = dict(switch=f"{start}->{end}", method=name, settled=metrics.relmse(image, truth[start]))
            for i in range(1, max(SCORED) + 1):
                image = view.frame(end, {})
                if i in SCORED:
                    row[f"f{i}"] = metrics.relmse(image, truth[end])
                    maps[f"{start}{end}_{len(rows)}_f{i}"] = image.astype(np.float16)
                if end == 1 and i == max(SCORED) and name.startswith("ours"):
                    tonemap(image, exposure).save(ROOT / "outputs/kitchen.png")
            view.reconstruct.close()
            rows.append(row)
            print(row, flush=True)
            with open(ROOT / "outputs/kitchen_v2.csv", "w", newline="") as f:
                writer = csv.DictWriter(f, rows[0])
                writer.writeheader()
                writer.writerows(rows)
    np.savez(ROOT / "outputs/kitchen_frames.npz", **maps)
