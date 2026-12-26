"""Repeats the light-switch test with new random numbers. Uses the references saved by headroom.py."""

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
from headroom import METHODS, POSES
from rtgi import living_room, metrics
from rtgi.gpu import SceneGPU
from rtgi.viewer import Viewer

SCORED = (1, 4, 8, 16, 32, 64)
scene = SceneGPU(living_room.build())
saved = np.load(ROOT / "outputs/room_truth.npz")
truth = {0: saved["day"].astype(np.float32), 1: saved["evening"].astype(np.float32)}
rows = []
for seed in (1, 2, 3):
    for name in ("no cache", "sharc (RTXPT 1.9)", "ours: one memory per lamp"):
        for start, end in ((0, 1), (1, 0)):
            view = Viewer(scene, METHODS[name])
            view.arm.seed = seed
            for _ in range(60):
                view.frame(start, POSES)
            row = dict(seed=seed, method=name, switch=f"{start}->{end}")
            for i in range(65):
                image = view.frame(end, POSES)
                if i in SCORED:
                    row[f"f{i}"] = round(metrics.relmse(image, truth[end]), 4)
            view.reconstruct.close()
            rows.append(row)
            print(*row.values(), flush=True)
with open(ROOT / "outputs/seeds.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, rows[0])
    writer.writeheader()
    writer.writerows(rows)
