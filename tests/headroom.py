"""How much error does the production stack leave after Ray Reconstruction, and how fast does it recover from a light switch?"""

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rtgi import arms, living_room, metrics
from rtgi.assets import spot
from rtgi.gpu import SceneGPU, buf, device
from rtgi.viewer import Viewer, halton

OUTPUT, WARM = (1920, 1080), 90
SCORED = (0, 1, 2, 4, 8, 16, 32, 64, 96)
METHODS = {
    "no cache": dict(arm="none", render=dict(spp=1)),
    "sharc (RTXPT 1.9)": dict(arm="sharc", render=dict(spp=1)),
    "sharc, fade": dict(arm="sharc", render=dict(spp=1), sharc=dict(fade=1)),
    "sharc, no resampling": dict(arm="sharc", render=dict(spp=1), sharc=dict(resampling=0, prop_depth=4)),
    "sharc, 2 frames, no resamp.": dict(
        arm="sharc", render=dict(spp=1), sharc=dict(resampling=0, prop_depth=4, accum_frames=2)
    ),
    "ours: one memory per lamp": dict(arm="sharc", render=dict(spp=1), sharc=dict(light_groups=4)),
    "ceiling: 32 samples, no cache": dict(arm="none", render=dict(spp=32, max_bounce=24)),
}
# Fixed on purpose: outputs/room_truth.npz was rendered with Spot exactly here.
POSES = spot.poses((-2.0 + 0.55 * 3.6, living_room.FLOOR, 5.75), 0.0, 0.55 * 3.6)


def reference(scene, phase, samples):
    """Converged image at output resolution, averaged over sub-pixel positions."""
    arm = arms.make(scene, OUTPUT, dict(arm="none", render=dict(max_bounce=48, rr_start=5)))
    kernel, count = arm._render_kernel(False, True), OUTPUT[0] * OUTPUT[1]
    out = {k: buf(np.zeros((count, 4), np.float32), 16) for k in ("gOutD", "gOutI")}
    variables, camera = scene.vars(phase, scene.tlas(POSES)), arm.cam(None)
    for i in range(samples // 8):
        arm.jitter = (halton(i + 1, 2) - 0.5, halton(i + 1, 3) - 0.5)
        encoder = device().create_command_encoder()
        arm.render(encoder, variables, camera, i, 8, out, kernel, seed_off=77)
        device().submit_command_buffer(encoder.finish())
    device().wait()
    direct, indirect = arm._np(out["gOutD"]), arm._np(out["gOutI"])
    return (direct[..., :3] + indirect[..., :3]) / direct[..., 3:4]


if __name__ == "__main__":
    scene = SceneGPU(living_room.build())
    truth = {phase: reference(scene, phase, 1536) for phase in (0, 1)}  # about 25 s
    np.savez(ROOT / "outputs/room_truth.npz", day=truth[0].astype(np.float16), evening=truth[1].astype(np.float16))
    rows = []
    for start, end in ((0, 1), (1, 0)):
        for name, config in METHODS.items():
            view = Viewer(scene, config)
            for _ in range(WARM):
                image = view.frame(start, POSES)
            row = dict(switch=f"{start}->{end}", method=name, settled=metrics.relmse(image, truth[start]))
            for i in range(max(SCORED) + 1):
                image = view.frame(end, POSES)
                if i in SCORED:
                    row[f"f{i}"] = metrics.relmse(image, truth[end])
            row["gpu_ms"] = sum(np.median([m[k] for m in view.ms[20:]]) for k in view.ms[-1])
            view.reconstruct.close()
            rows.append(row)
            print(
                row["switch"],
                f"{name:30s}",
                " ".join(f"{k}={v:.4f}" for k, v in row.items() if isinstance(v, float)),
                flush=True,
            )
    with open(ROOT / "outputs/headroom.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
