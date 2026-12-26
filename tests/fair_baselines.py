"""The two baselines the review asked for: SHaRC wiped at the light switch, and no cache with 24 bounces. Usage: fair_baselines.py seed"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
from headroom import POSES
from rtgi import living_room, metrics
from rtgi.gpu import SceneGPU, device
from rtgi.viewer import Viewer

METHODS = {
    "sharc wiped at switch": dict(arm="sharc"),
    "no cache, 24 bounces": dict(arm="none", render=dict(max_bounce=24)),
    "sharc responsive": dict(arm="sharc", sharc=dict(responsive=1, responsive_frames=4)),
    "ours: one memory per lamp": dict(arm="sharc", sharc=dict(light_groups=4)),
}
seed = int(sys.argv[1])
scene = SceneGPU(living_room.build())
saved = np.load(ROOT / "outputs/room_truth.npz")
truth = {0: saved["day"].astype(np.float32), 1: saved["evening"].astype(np.float32)}
for name, config in METHODS.items():
    for start, end in ((0, 1), (1, 0)):
        view = Viewer(scene, config)
        view.arm.seed = seed
        for _ in range(60):
            view.frame(start, POSES)
        if "wiped" in name:
            encoder = device().create_command_encoder()
            for buffer in view.arm.b.values():
                encoder.clear_buffer(buffer)
            device().submit_command_buffer(encoder.finish())
            device().wait()
        errors = {}
        for i in range(65):
            image = view.frame(end, POSES)
            if i in (0, 1, 4, 8, 16, 32, 64):
                errors[i] = metrics.relmse(image, truth[end])
        cost = sum(np.median([m[k] for m in view.ms[20:]]) for k in view.ms[-1])
        view.reconstruct.close()
        print(f"{seed},{name},{start}->{end}," + ",".join(f"{e:.4f}" for e in errors.values()) + f",{cost:.2f}", flush=True)
