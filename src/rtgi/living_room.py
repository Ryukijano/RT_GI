"""A furnished room with Spot walking through it. Room: Jay-Artist, CC BY 3.0. Spot: MuJoCo Menagerie, BSD-3."""

from functools import partial

import numpy as np

from .assets import gltf, spot
from .gpu import ROOT
from .scene import Scene, quad_light

FLOOR = 0.03
CAMERA = dict(pos=[-2.2, 1.3, 7.9], look=[1.1, 0.7, 4.0], fov=68)


def lights(phase, ceiling=(1.0, 0.72, 0.42), floor=(1.0, 0.66, 0.36)):
    """phase 0: low sun through the windows. phase 1: evening. Lamps that are off stay in the list at zero strength."""
    centre, target = np.array([4.2, 7.0, -9.0]), np.array([-0.4, 0.4, 2.6])
    toward = (target - centre) / np.linalg.norm(target - centre)
    u = np.cross(toward, [0, 1, 0])
    u /= np.linalg.norm(u)
    v = np.cross(toward, u)
    sun = quad_light(centre, u * 0.5, v * 0.5, np.array([1.0, 0.86, 0.68]) * 9000 * max(0.0, 1.0 - phase))
    shade = quad_light([0.385, 2.16, 2.9], [0.24, 0, 0], [0, 0, 0.24], np.array(ceiling) * 80)
    stand = quad_light([2.63, 1.62, 1.69], [0, 0, 0.2], [0.2, 0, 0], np.array(floor) * 70)
    return [dict(sun, nominal=9000.0), dict(shade, nominal=80.0), dict(stand, nominal=70.0)]


def spot_poses(seconds, speed=0.55, stride=0.46):
    """Spot crosses the open floor behind the sofa."""
    travelled = speed * seconds
    start, heading = np.array([-1.75, FLOOR, 5.55]), 0.0
    forward = np.array([np.cos(heading), 0, -np.sin(heading)])
    return spot.poses(start + forward * travelled, heading, travelled, stride=stride)


def sky(phase):
    day, night = np.array([0.55, 0.75, 1.1]), np.array([0.004, 0.006, 0.012])
    return day + (night - day) * phase


WARM, OFF = (1.0, 0.66, 0.36), (0.0, 0.0, 0.0)
# start (s), evening?, ceiling lamp colour, floor lamp colour, caption
SHOW = [
    (0.0, 0, WARM, WARM, "Morning"),
    (3.5, 1, WARM, WARM, "The sun goes"),
    (6.5, 1, OFF, WARM, "Ceiling lamp off"),
    (9.0, 1, OFF, (0.12, 0.30, 1.0), "Floor lamp turns blue"),
    (11.5, 1, WARM, (0.12, 0.30, 1.0), "Ceiling lamp back on"),
    (14.0, 0, WARM, WARM, "Morning again"),
]
SHOW_SECONDS = 17.0


def show_step(seconds):
    """The lighting cue that is active at a given time."""
    return next(step for step in reversed(SHOW) if seconds >= step[0] - 1e-6)


def build(show=False):
    room = gltf.GltfScene(ROOT / "external/assets/living_room/living_room.gltf", skip_materials=("BackLight",))
    light_plan, sky_plan = lights, sky
    if show:  # the scene's phase is then the time in seconds
        light_plan = lambda t: lights(*show_step(t)[1:4])
        sky_plan = lambda t: sky(show_step(t)[1])
    return Scene(
        "living_room",
        room.mesh,
        CAMERA,
        light_plan,
        env=sky_plan,
        objects=spot.meshes(),
        poses=spot_poses,
        textures=partial(gltf.texture_array, images=room.images),
    )
