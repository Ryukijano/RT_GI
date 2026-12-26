"""Renders the lighting show with NVIDIA's cache settings and with one memory per lamp, stacked in one video (top: NVIDIA, bottom: ours)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rtgi import living_room, metrics
from rtgi.gpu import SceneGPU
from rtgi.viewer import Viewer

FPS, WARM_FRAMES = 60, 90
METHODS = [dict(arm="sharc"), dict(arm="sharc", sharc=dict(light_groups=4))]
START, END = np.array([-2.25, 1.35, 7.9]), np.array([-1.35, 1.05, 7.95])


def camera(t):
    """A slow dolly that keeps Spot in frame."""
    u = t / living_room.SHOW_SECONDS
    u = u * u * (3 - 2 * u)
    look = np.array([0.30, 0.50, 4.3]) * (1 - u) + np.array([1.55, 0.50, 4.3]) * u
    return dict(pos=(START * (1 - u) + END * u).tolist(), look=look.tolist(), fov=70)


def main(first=0.0, last=living_room.SHOW_SECONDS, name="show"):
    scene = SceneGPU(living_room.build(show=True))
    views = [Viewer(scene, m) for m in METHODS]
    walk = lambda t: living_room.spot_poses(t, speed=0.235, stride=0.34)
    for view in views:
        for i in range(WARM_FRAMES):
            view.frame(first, walk(first + (i - WARM_FRAMES) / FPS), camera(first))
    encoder = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1920x2160",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            str(ROOT / f"outputs/show/{name}.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    log_exposure = None
    for i in range(int(round((last - first) * FPS))):
        t = first + i / FPS
        images = [view.frame(round(t, 6), walk(t), camera(t)) for view in views]
        # One exposure for both halves, following the lag-free image like an eye would (time constant 0.25 s).
        wanted = np.log(0.2) - np.log(images[1].mean(-1) + 1e-4).mean()
        log_exposure = (
            wanted if log_exposure is None else log_exposure + (wanted - log_exposure) * (1 - np.exp(-1 / FPS / 0.25))
        )
        encoder.stdin.write(
            (metrics.tonemap(np.concatenate(images), np.exp(log_exposure)) * 255).astype(np.uint8).tobytes()
        )
    encoder.stdin.close()
    encoder.wait()
    timings = [{k: round(float(np.median([m[k] for m in v.ms])), 3) for k in v.ms[-1]} for v in views]
    (ROOT / f"outputs/show/{name}.json").write_text(json.dumps(dict(nvidia=timings[0], ours=timings[1]), indent=1))
    print(timings)


if __name__ == "__main__":
    main(*map(float, sys.argv[1:3]), *sys.argv[3:4])
