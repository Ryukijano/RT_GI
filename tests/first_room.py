"""Look at the living room: raw one-sample frame against the reconstructed 1080p frame."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rtgi import living_room, metrics
from rtgi.gpu import SceneGPU
from rtgi.viewer import Viewer

phase, frames = float(sys.argv[1]), int(sys.argv[2])
scene = SceneGPU(living_room.build())
view = Viewer(scene, dict(arm="sharc", render=dict(spp=1), sharc=dict(scene_scale=35.0)))
for i in range(frames):
    image = view.frame(phase, living_room.spot_poses(3.6 + i / 60))
direct, indirect = view.arm.image()
raw = np.kron(direct + indirect, np.ones((2, 2, 1), np.float32))
exposure = 0.22 / np.exp(np.log(image.mean(-1) + 1e-4).mean())
save = lambda x, name: Image.fromarray((metrics.tonemap(x, exposure) * 255).astype(np.uint8)).save(
    ROOT / f"outputs/{name}.png"
)
save(image, f"room_{phase:g}")
save(raw, f"room_{phase:g}_raw")
print(
    "tris",
    scene.tris,
    "exposure",
    round(exposure, 3),
    {k: round(float(np.median([m[k] for m in view.ms if k in m])), 2) for k in view.ms[-1]},
    "nan",
    np.isnan(image).sum(),
)
