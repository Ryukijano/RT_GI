"""Frame loop for finished pictures: render at low resolution with jitter, reconstruct with DLSS Ray Reconstruction."""

import sys

import numpy as np
import slangpy as spy

from . import arms
from .gpu import ROOT, Timer, buf, camera_vars, device

sys.path.insert(0, str(ROOT / "src/denoise_dlssrr"))
from dlssrr import DlssRR, specular_albedo  # noqa: E402

SKY_DEPTH = 65504.0


def halton(index, base):
    value, fraction = 0.0, 1.0
    while index:
        fraction /= base
        index, digit = divmod(index, base)
        value += fraction * digit
    return value


def camera_matrices(camera, resolution, near=0.05, far=200.0):
    """World-to-view (camera looks along -z) and view-to-clip, column-vector convention."""
    v = camera_vars(camera, resolution)
    right, up, forward, position = (np.array([v[k].x, v[k].y, v[k].z]) for k in ("gCamR", "gCamU", "gCamF", "gCamPos"))
    tan_x, tan_y = np.linalg.norm(right), np.linalg.norm(up)
    view = np.eye(4)
    view[:3, :3] = np.stack([right / tan_x, up / tan_y, -forward])
    view[:3, 3] = -view[:3, :3] @ position
    clip = np.array(
        [
            [1 / tan_x, 0, 0, 0],
            [0, 1 / tan_y, 0, 0],
            [0, 0, far / (near - far), near * far / (near - far)],
            [0, 0, -1, 0],
        ]
    )
    return view, clip


def project(points, camera, resolution):
    view, clip = camera_matrices(camera, resolution)
    p = points @ view[:3, :3].T + view[:3, 3]
    depth = np.maximum(-p[..., 2], 1e-4)
    x = (p[..., 0] * clip[0, 0] / depth * 0.5 + 0.5) * resolution[0]
    y = (0.5 - p[..., 1] * clip[1, 1] / depth * 0.5) * resolution[1]
    return np.stack([x, y], -1)


class Viewer:
    """Renders one arm of the comparison and reconstructs it. `frame()` returns linear HDR at output resolution."""

    def __init__(self, scene_gpu, config, render=(960, 540), output=(1920, 1080), preset="D"):
        self.scene, self.render, self.output = scene_gpu, render, output
        self.arm = arms.make(scene_gpu, render, config, aov=True)
        self.reconstruct = DlssRR(*render, *output, preset=preset)
        self.index, self.previous_camera, self.previous_poses, self.ms = 0, None, None, []

    def _pose_buffer(self, poses):
        matrices = [np.eye(4)] + [poses[name] for name in self.scene.names]
        return buf(np.stack(matrices)[:, :3].astype(np.float32), 48)

    def frame(self, phase, poses, camera=None):
        camera = camera or self.scene.scene.cam
        step = self.index % 32 + 1
        self.arm.jitter = (halton(step, 2) - 0.5, halton(step, 3) - 0.5)
        self.arm.prev_pose = self._pose_buffer(self.previous_poses or poses)
        timer, encoder = Timer(1, ("tlas",) + self.arm.spans), device().create_command_encoder()
        self.arm.step(encoder, timer, 0, phase, camera, poses)
        device().submit_command_buffer(encoder.finish())
        device().wait()
        image = self._reconstruct(camera)
        spans = {k: float(v[0]) for k, v in timer.results().items() if np.isfinite(v[0])}
        self.ms.append({**spans, "reconstruction": self.reconstruct.last_ms})
        self.index, self.previous_camera, self.previous_poses = self.index + 1, camera, poses
        return image

    def _reconstruct(self, camera):
        direct, indirect = self.arm.image()
        guides = self.arm.aov_np()
        albedo, normal, specular, position, before = (guides[k] for k in "ANSPQ")
        sky, lamp = position[..., 3] == 0, position[..., 3] == 2
        surface = ~(sky | lamp)
        toward = np.array(camera["pos"]) - position[..., :3]
        toward /= np.linalg.norm(toward, axis=-1, keepdims=True)
        n_dot_v = np.clip((normal[..., :3] * toward).sum(-1), 0, 1).astype(np.float32)
        spec = specular_albedo(specular[..., :3], normal[..., 3], n_dot_v) * surface[..., None]
        diffuse = np.where(surface[..., None], albedo[..., :3], 0.5)
        motion = project(before[..., :3], self.previous_camera or camera, self.render) - project(
            position[..., :3], camera, self.render
        )
        view, clip = camera_matrices(camera, self.render)
        return self.reconstruct.denoise(
            direct + indirect,
            diffuse,
            spec,
            np.where(surface[..., None], normal[..., :3], 0),
            normal[..., 3] * surface,
            np.where(sky, SKY_DEPTH, albedo[..., 3]),
            motion,
            np.where(sky, SKY_DEPTH, specular[..., 3]),
            self.arm.jitter,
            view,
            clip,
            reset=self.index == 0,
        )
