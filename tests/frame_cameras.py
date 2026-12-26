"""Contact sheet of candidate cameras."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rtgi import living_room, metrics
from rtgi.gpu import SceneGPU
from rtgi.viewer import Viewer

CAMERAS = [
    dict(pos=[2.75, 1.35, 7.9], look=[-0.4, 0.75, 4.2], fov=68),
    dict(pos=[2.8, 0.75, 7.6], look=[-0.6, 0.7, 5.0], fov=66),
    dict(pos=[-2.2, 1.3, 7.9], look=[1.1, 0.7, 4.0], fov=68),
    dict(pos=[0.6, 0.62, 7.95], look=[0.1, 0.72, 3.0], fov=70),
    dict(pos=[2.7, 1.9, 5.2], look=[-1.4, 0.4, 5.4], fov=70),
    dict(pos=[-2.0, 0.9, 0.9], look=[1.2, 0.7, 5.8], fov=72),
]
scene = SceneGPU(living_room.build())
tiles = []
for camera in CAMERAS:
    view = Viewer(scene, dict(arm="sharc"), render=(640, 360), output=(960, 540))
    for i in range(24):
        image = view.frame(0.0, living_room.spot_poses(3.6 + i / 60), camera)
    exposure = 0.2 / np.exp(np.log(image.mean(-1) + 1e-4).mean())
    tiles.append((metrics.tonemap(image, exposure) * 255).astype(np.uint8))
    view.reconstruct.close()
Image.fromarray(np.concatenate([np.concatenate(tiles[i : i + 2], 1) for i in range(0, 6, 2)])).save(
    ROOT / "outputs/cameras.png"
)
