"""The RTXPT kitchen. Model: Jay-Artist (blendswap.com/blend/5156), CC BY, with modifications by Kate Anderson."""

import io
from functools import partial
from pathlib import Path
from urllib.parse import unquote

import numpy as np
from PIL import Image

from .assets import gltf
from .gpu import ROOT
from .scene import Scene, quad_light

# the RTXPT default camera (kitchen.scene.json), with a slightly wider view
CAMERA = dict(pos=[1.211, 1.805, 3.852], look=[-0.103, 1.68, 1.16], fov=55)


def lights(phase):
    """phase 0: low sun through the window. phase 1: evening. Sun stays in the list at zero strength."""
    target = np.array([0.05, 1.8, -2.6])
    centre = target + 9 * np.array([0.25, 0.45, -0.857])
    toward = (target - centre) / np.linalg.norm(target - centre)
    u = np.cross(toward, [0, 1, 0])
    u /= np.linalg.norm(u)
    v = np.cross(toward, u)
    sun = quad_light(centre, u * 0.6, v * 0.6, np.array([1.0, 0.86, 0.68]) * 3000 * max(0.0, 1.0 - phase))
    # 7 cm above the shade rims (y = 2.185), out of sight of the camera
    warm = np.array([1.0, 0.68, 0.40])
    far = quad_light([0.19, 2.26, -1.63], [0.22, 0, 0], [0, 0, 0.22], warm * 70)
    near = quad_light([-0.12, 2.26, 0.80], [0.22, 0, 0], [0, 0, 0.22], warm * 70)
    return [dict(sun, nominal=3000.0), dict(far, nominal=70.0), dict(near, nominal=70.0)]


def sky(phase):
    day, night = np.array([0.55, 0.75, 1.1]), np.array([0.004, 0.006, 0.012])
    return day + (night - day) * phase


def _image(path):
    """The glTF names .png/.jpg files; the repository ships .dds with the same stem. Missing ones become white."""
    path = Path(unquote(str(path)))
    out = io.BytesIO()
    for candidate in (path, path.with_suffix(".dds")):
        if candidate.exists():
            Image.open(candidate).convert("RGBA").save(out, "PNG", compress_level=1)
            break
    else:
        Image.new("RGBA", (4, 4), (255, 255, 255, 255)).save(out, "PNG")
    return out


def build():
    # the bulbs would block the raised lamp quads; glass would render opaque; Material_295 is the backdrop card that would block the sun
    room = gltf.GltfScene(
        ROOT / "external/assets/kitchen/kitchen.gltf",
        skip_materials=("Glass", "GlassMicrowave", "Material_295", "Light_LightBulbs"),
    )
    return Scene(
        "kitchen",
        room.mesh,
        CAMERA,
        lights,
        env=sky,
        objects={},
        poses=lambda t: {},
        textures=partial(gltf.texture_array, images=[_image(p) for p in room.images]),
    )
