"""Writes page/data.js: one converged image per lamp for the mixer, and the measured recovery curves."""

import base64
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from render_show import camera
from rtgi import arms, living_room
from rtgi.gpu import SceneGPU, buf, device
from rtgi.viewer import halton

SIZE, GAMMA, MOMENT = (960, 540), 2.4, 5.0
OFF, WARM = living_room.OFF, living_room.WARM
SOLO = {0: (0, OFF, OFF), 1: (1, WARM, OFF), 2: (1, OFF, WARM)}


def converged(scene, key, samples=16384):
    arm = arms.make(scene, SIZE, dict(arm="none", render=dict(max_bounce=48, rr_start=5)))
    kernel, count = arm._render_kernel(False, True), SIZE[0] * SIZE[1]
    out = {k: buf(np.zeros((count, 4), np.float32), 16) for k in ("gOutD", "gOutI")}
    poses = living_room.spot_poses(MOMENT, speed=0.235, stride=0.34)
    variables, view = scene.vars(key, scene.tlas(poses)), arm.cam(camera(MOMENT))
    for i in range(samples // 16):
        arm.jitter = (halton(i + 1, 2) - 0.5, halton(i + 1, 3) - 0.5)
        encoder = device().create_command_encoder()
        arm.render(encoder, variables, view, i, 16, out, kernel)
        device().submit_command_buffer(encoder.finish())
    device().wait()
    direct, indirect = arm._np(out["gOutD"]), arm._np(out["gOutI"])
    return (direct[..., :3] + indirect[..., :3]) / direct[..., 3:4]


def main():
    plan = living_room.build()
    plan._lights = lambda key: living_room.lights(*SOLO[int(key)])
    plan.env = lambda key: living_room.sky(0) if int(key) == 0 else np.zeros(3)
    scene, lamps = SceneGPU(plan), []
    for key in SOLO:
        image = converged(scene, key)
        peak = float(np.quantile(image, 0.997))
        coded = (np.clip(image / peak, 0, 1) ** (1 / GAMMA) * 255 + 0.5).astype(np.uint8)
        file = io.BytesIO()
        Image.fromarray(coded).save(file, "JPEG", quality=90, subsampling=0)
        lamps.append(
            dict(peak=round(peak, 4), image="data:image/jpeg;base64," + base64.b64encode(file.getvalue()).decode())
        )
    curves = {}
    for row in csv.DictReader(open(ROOT / "outputs/seeds.csv")):
        if row["switch"] == "0->1":
            curves.setdefault(row["method"], []).append([float(row[f"f{i}"]) for i in (1, 4, 8, 16, 32, 64)])
    data = dict(
        gamma=GAMMA,
        lamps=lamps,
        frames=[1, 4, 8, 16, 32, 64],
        curves={k: np.mean(v, 0).round(4).tolist() for k, v in curves.items()},
        runs={k: len(v) for k, v in curves.items()},
    )
    (ROOT / "page/data.js").write_text("const DATA = " + json.dumps(data) + ";\n")
    print({k: v for k, v in data.items() if k != "lamps"}, [len(l["image"]) for l in lamps])


if __name__ == "__main__":
    main()
