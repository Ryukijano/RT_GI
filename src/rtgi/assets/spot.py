"""Boston Dynamics Spot from MuJoCo Menagerie (BSD-3): meshes, joint chain and a trotting gait."""

import numpy as np

from ..gpu import ROOT
from ..scene import Mesh

ASSETS = ROOT / "external/assets/spot/assets"
Y_UP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)  # robot z-up -> scene y-up
BLACK = dict(base=(0.03, 0.03, 0.032), rough=0.38, spec=1.0)
YELLOW = dict(base=(0.80, 0.47, 0.04), rough=0.32, spec=1.0)

# leg: (hip position, side, phase of the trot, mesh prefix)
LEGS = {
    "fl": ((0.29785, 0.055, 0), 1, 0.0, "front_left"),
    "fr": ((0.29785, -0.055, 0), -1, 0.5, "front_right"),
    "hl": ((-0.29785, 0.055, 0), 1, 0.5, "rear_left"),
    "hr": ((-0.29785, -0.055, 0), -1, 0.0, "rear_right"),
}
HIP_TO_KNEE = np.array([0.025, 0, -0.32])
SHIN = 0.3365


def _obj(name):
    """Positions, normals and triangles of a Wavefront file, with vertices split per corner."""
    v, vn, corners = [], [], []
    for line in (ASSETS / f"{name}.obj").read_text().splitlines():
        kind, *rest = line.split() or [""]
        if kind == "v":
            v.append(rest[:3])
        elif kind == "vn":
            vn.append(rest[:3])
        elif kind == "f":
            ids = [corner.split("/") for corner in rest]
            for k in range(1, len(ids) - 1):
                corners += [ids[0], ids[k], ids[k + 1]]
    index = np.array([[int(c[0]) - 1, int(c[2]) - 1] for c in corners])
    pairs, faces = np.unique(index, axis=0, return_inverse=True)
    return np.array(v, float)[pairs[:, 0]], np.array(vn, float)[pairs[:, 1]], faces.reshape(-1, 3)


def _part(*pieces):
    mesh = Mesh()
    for name, look in pieces:
        positions, normals, faces = _obj(name)
        material = mesh.mat("yellow" if look is YELLOW else "black", **look)
        mesh.tris(positions, faces, material, n=normals)
    return mesh


def meshes():
    """One rigid mesh per link, keyed by link name."""
    parts = {"spot_body": _part(("body_0", BLACK), ("body_1", YELLOW))}
    for leg, (_, _, _, prefix) in LEGS.items():
        parts[f"spot_{leg}_hip"] = _part((f"{prefix}_hip", BLACK))
        parts[f"spot_{leg}_uleg"] = _part((f"{prefix}_upper_leg_0", YELLOW), (f"{prefix}_upper_leg_1", BLACK))
        parts[f"spot_{leg}_lleg"] = _part((f"{prefix}_lower_leg", BLACK))
    return parts


def _translate(offset):
    matrix = np.eye(4)
    matrix[:3, 3] = offset
    return matrix


def _rotate_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    matrix = np.eye(4)
    matrix[0, 0], matrix[0, 2], matrix[2, 0], matrix[2, 2] = c, s, -s, c
    return matrix


def _leg_angles(x, z):
    """Hip and knee angles that put the foot at (x, z) below the hip, knee pointing backwards."""
    thigh, tilt = np.linalg.norm(HIP_TO_KNEE), np.arctan2(HIP_TO_KNEE[0], -HIP_TO_KNEE[2])
    reach = np.clip(np.hypot(x, z), 0.2, 0.999 * (thigh + SHIN))
    knee = -np.arccos(np.clip((reach**2 - thigh**2 - SHIN**2) / (2 * thigh * SHIN), -1, 1))
    thigh_angle = np.arctan2(-x, -z) - np.arctan2(SHIN * np.sin(knee), thigh + SHIN * np.cos(knee))
    return thigh_angle + tilt, knee - tilt


def poses(position, heading, travelled, stride=0.46, height=0.56, lift=0.09, moving=1.0):
    """World matrices of all links. `travelled` (m) drives the gait so feet do not slide; heading is about +y."""
    c, s = np.cos(heading), np.sin(heading)
    base = np.eye(4)
    base[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    base[:3, 3] = position
    bob = 0.008 * moving * np.cos(4 * np.pi * travelled / stride)
    body = base @ Y_UP @ _translate((0, 0, height + bob))
    out = {"spot_body": body}
    for leg, (hip, side, phase, _) in LEGS.items():
        cycle = (travelled / (2 * stride) + phase) % 1.0
        if cycle < 0.5:  # stance: the foot stays on the floor while the body moves over it
            x, z = stride * (0.5 - 2 * cycle), 0.0
        else:  # swing
            u = 2 * cycle - 1
            x, z = stride * (u - 0.5), lift * np.sin(np.pi * u)
        hip_angle, knee_angle = _leg_angles(moving * x, -(height + bob) + 0.036 + moving * z)
        hip_matrix = body @ _translate(hip)
        upper = hip_matrix @ _translate((0, side * 0.1108, 0)) @ _rotate_y(hip_angle)
        out[f"spot_{leg}_hip"] = hip_matrix
        out[f"spot_{leg}_uleg"] = upper
        out[f"spot_{leg}_lleg"] = upper @ _translate(HIP_TO_KNEE) @ _rotate_y(knee_angle)
    return out
