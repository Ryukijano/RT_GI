"""Analytic ray-cast scene for the DLSS-RR self-test, numpy only.

A checkered floor, five spheres (one chrome), a planar mirror and a sky. Depth, normals, motion and matrices
come from the same closed-form geometry, so they are exact. Two things exist only in the lighting and in no
guide buffer: hard shadows of four point lights and a window pattern projected by the first light. A denoiser
that gets the motion vectors wrong therefore blurs or ghosts them even though the guides are clean.

The noisy colour is a real one-sample estimator: one of the four lights is chosen at random per pixel and
frame, and half of the paths are dropped. Its expectation is the noise-free sum over all lights.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

F = np.float32
SKY_DISTANCE = 65504.0
FLOOR, MIRROR, SPHERE, MISS = 0, 1, 2, -1
MIRROR_Z, MIRROR_X, MIRROR_Y = 5.5, (-3.4, 3.4), (0.15, 3.2)
MIRROR_F0 = 0.92
SURVIVE = 0.5

#                    centre x, y, z, radius, chrome, albedo
SPHERES = [((-1.9, 0.70, 2.2), 0.70, False, (0.75, 0.18, 0.14)),
           ((0.1, 0.55, 1.2), 0.55, False, (0.80, 0.80, 0.78)),
           ((2.7, 0.85, 2.4), 0.85, True, (0.0, 0.0, 0.0)),
           ((-0.7, 0.30, -0.3), 0.30, False, (0.16, 0.35, 0.75)),
           ((1.2, 0.28, 0.2), 0.28, False, (0.25, 0.62, 0.22))]
#                    position            intensity
LIGHTS = np.array([[-0.5, 5.2, 1.0, 62, 56, 46],
                   [-4.5, 3.6, -1.5, 26, 14, 8],
                   [4.6, 3.2, -0.5, 7, 13, 26],
                   [0.8, 2.6, 4.4, 9, 9, 9]], F)


class Camera:
    """x right, y up, z forward. Matrices follow v' = M @ v and contain no jitter."""

    def __init__(self, eye, target, width, height, fov_y=50.0, near=0.1, far=200.0):
        self.eye = np.asarray(eye, np.float64)
        forward = np.asarray(target, np.float64) - self.eye
        forward /= np.linalg.norm(forward)
        right = np.cross([0.0, 1.0, 0.0], forward)
        right /= np.linalg.norm(right)
        self.axes = np.stack([right, np.cross(forward, right), forward])
        self.width, self.height = width, height
        self.sy = 1.0 / np.tan(np.radians(fov_y) / 2)
        self.sx = self.sy * height / width
        self.view = np.eye(4)
        self.view[:3, :3] = self.axes
        self.view[:3, 3] = -self.axes @ self.eye
        self.proj = np.array([[self.sx, 0, 0, 0], [0, self.sy, 0, 0],
                              [0, 0, far / (far - near), -near * far / (far - near)], [0, 0, 1, 0]])

    def ray(self, px, py):
        """Direction with unit length along the camera axis, so the ray parameter is view-space depth."""
        x, y = (2 * px / self.width - 1) / self.sx, (1 - 2 * py / self.height) / self.sy
        r, u, f = self.axes.astype(F)
        return [x * r[i] + y * u[i] + f[i] for i in range(3)]

    def project(self, point, w):
        """Pixel position of a world point (w = 1) or of a direction (w = 0)."""
        v = [sum(F(self.view[i, k]) * point[k] for k in range(3)) + F(self.view[i, 3]) * w for i in range(3)]
        return ((0.5 + 0.5 * F(self.sx) * v[0] / v[2]) * self.width,
                (0.5 - 0.5 * F(self.sy) * v[1] / v[2]) * self.height)


def intersect(o, d):
    """Nearest hit: distance along d, object kind, sphere index."""
    shape = d[0].shape
    t, kind, index = np.full(shape, np.inf, F), np.full(shape, MISS, np.int8), np.zeros(shape, np.int8)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = -o[1] / d[1]
        hit = s > 1e-3
        t[hit], kind[hit] = s[hit], FLOOR
        s = (F(MIRROR_Z) - o[2]) / d[2]
        x, y = o[0] + s * d[0], o[1] + s * d[1]
        hit = ((s > 1e-3) & (s < t) & (x > MIRROR_X[0]) & (x < MIRROR_X[1]) & (y > MIRROR_Y[0]) & (y < MIRROR_Y[1]))
        t[hit], kind[hit] = s[hit], MIRROR
        a = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
        for i, (c, radius, _, _) in enumerate(SPHERES):
            q = [o[k] - F(c[k]) for k in range(3)]
            b = q[0] * d[0] + q[1] * d[1] + q[2] * d[2]
            disc = b * b - a * (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] - F(radius * radius))
            s = (-b - np.sqrt(disc)) / a
            hit = (disc > 0) & (s > 1e-3) & (s < t)
            t[hit], kind[hit], index[hit] = s[hit], SPHERE, i
    return t, kind, index


def visible(p, to_light):
    """Shadow test for the segment p .. p + to_light."""
    free = np.ones(p[0].shape, bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = to_light[0] ** 2 + to_light[1] ** 2 + to_light[2] ** 2
        for c, radius, _, _ in SPHERES:
            q = [p[k] - F(c[k]) for k in range(3)]
            b = q[0] * to_light[0] + q[1] * to_light[1] + q[2] * to_light[2]
            disc = b * b - a * (q[0] ** 2 + q[1] ** 2 + q[2] ** 2 - F(radius * radius))
            s = (-b - np.sqrt(disc)) / a
            free &= ~((disc > 0) & (s > 1e-3) & (s < 1))
        s = (F(MIRROR_Z) - p[2]) / to_light[2]
        x, y = p[0] + s * to_light[0], p[1] + s * to_light[1]
        free &= ~((s > 1e-3) & (s < 0.999) & (x > MIRROR_X[0]) & (x < MIRROR_X[1]) & (y > MIRROR_Y[0]) & (y < MIRROR_Y[1]))
    return free


def surface(o, d, t, kind, index):
    """Hit position, normal, diffuse albedo and whether the surface is a mirror."""
    p = [o[k] + t * d[k] for k in range(3)]
    n = [np.zeros_like(t), np.where(kind == FLOOR, F(1), F(0)), np.where(kind == MIRROR, F(-1), F(0))]
    checker = (np.floor(p[0] * 1.5) + np.floor(p[2] * 1.5)).astype(np.int64) & 1
    albedo = [np.where(checker == 1, F(a), F(b)) for a, b in ((0.72, 0.20), (0.68, 0.24), (0.60, 0.30))]
    mirror = kind == MIRROR
    for i, (c, radius, chrome, colour) in enumerate(SPHERES):
        m = (kind == SPHERE) & (index == i)
        for k in range(3):
            n[k][m] = (p[k][m] - F(c[k])) / F(radius)
            albedo[k][m] = colour[k]
        if chrome:
            mirror = mirror | m
    for k in range(3):
        albedo[k][mirror] = 0
    return p, n, albedo, mirror


def lit_by(p, n, light):
    """Reflected radiance for albedo 1 from one light per point; light is a list of 6 arrays or scalars."""
    d = [light[k] - p[k] for k in range(3)]
    r2 = d[0] ** 2 + d[1] ** 2 + d[2] ** 2
    cosine = np.maximum(n[0] * d[0] + n[1] * d[1] + n[2] * d[2], 0) / np.sqrt(r2)
    q = [p[k] + F(2e-3) * n[k] for k in range(3)]
    e = cosine / r2 / F(np.pi) * visible(q, d)
    # the first light shines through a window grid
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = d[0] / d[1] * F(3.1), d[2] / d[1] * F(3.1)
    grid = np.where((u - np.floor(u) > 0.28) & (v - np.floor(v) > 0.28), F(1), F(0.08))
    e = np.where(light[1] > 5, e * grid, e)
    return [e * light[3 + k] for k in range(3)]


def sky(d):
    y = np.clip(d[1] / np.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2), 0, 1)
    return [F(a) + y * F(b - a) for a, b in ((0.55, 0.12), (0.62, 0.25), (0.70, 0.55))]


def radiance(p, n, albedo, rng):
    """Direct light at diffuse points: exact sum, or one random light when rng is given."""
    if rng is None:
        total = [np.zeros_like(p[0]) for _ in range(3)]
        for light in LIGHTS:
            for k, e in enumerate(lit_by(p, n, light)):
                total[k] += e
    else:
        chosen = LIGHTS[rng.integers(0, len(LIGHTS), p[0].shape)]
        weight = np.where(rng.random(p[0].shape, F) < SURVIVE, F(len(LIGHTS) / SURVIVE), F(0))
        total = [e * weight for e in lit_by(p, n, [chosen[..., k] for k in range(6)])]
    return [total[k] * albedo[k] for k in range(3)]


def shade(o, d, rng, bounce=True):
    """Colour and geometry seen along the rays."""
    t, kind, index = intersect(o, d)
    colour = sky(d)
    solid = kind != MISS
    t_safe = np.where(solid, t, F(1))
    p, n, albedo, mirror = surface(o, d, t_safe, kind, index)
    m = solid & ~mirror
    value = radiance([a[m] for a in p], [a[m] for a in n], [a[m] for a in albedo], rng)
    for k in range(3):
        colour[k][m] = value[k]
    hit_distance = np.zeros_like(t)
    if mirror.any():
        dm, nm = [a[mirror] for a in d], [a[mirror] for a in n]
        dn = 2 * (dm[0] * nm[0] + dm[1] * nm[1] + dm[2] * nm[2])
        r = [dm[k] - dn * nm[k] for k in range(3)]
        length = np.sqrt(r[0] ** 2 + r[1] ** 2 + r[2] ** 2)
        r = [a / length for a in r]
        q = [p[k][mirror] + F(2e-3) * nm[k] for k in range(3)]
        if bounce:
            reflected, _, _, _, _, _, tr, kr = shade(q, r, rng, bounce=False)
            hit_distance[mirror] = np.where(kr != MISS, np.minimum(tr, F(SKY_DISTANCE)), F(SKY_DISTANCE))
        else:
            reflected = sky(r)
        for k in range(3):
            colour[k][mirror] = F(MIRROR_F0) * reflected[k]
    return colour, p, n, albedo, mirror, hit_distance, t, kind


def pixel_grid(cam):
    y, x = np.mgrid[0:cam.height, 0:cam.width].astype(F)
    return x + F(0.5), y + F(0.5)


def render_frame(cam, previous, offset, seed, specular_albedo):
    """One noisy frame with all guides. offset = position of the sample relative to the pixel centre.
    seed None gives the noise-free colour at the same sample position."""
    px, py = pixel_grid(cam)
    px, py = px + F(offset[0]), py + F(offset[1])
    d = cam.ray(px, py)
    o = [np.full_like(px, cam.eye[k]) for k in range(3)]
    rng = None if seed is None else np.random.Generator(np.random.SFC64([seed, 7919]))
    colour, p, n, albedo, mirror, hit, t, kind = shade(o, d, rng)
    solid = kind != MISS
    length = np.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)

    # motion of the surface point; the sky is a point at infinity along the ray
    point = [np.where(solid, p[k], d[k]) for k in range(3)]
    w = solid.astype(F)
    now, before = cam.project(point, w), previous.project(point, w)
    motion = np.stack([before[0] - now[0], before[1] - now[1]], -1)
    # motion of the mirror image: it lies on the primary ray, behind the mirror by the hit distance
    far = hit >= SKY_DISTANCE
    s = np.where(solid & ~far, np.where(solid, t, F(0)) + hit / length, F(1))
    point = [np.where(solid & ~far, o[k] + s * d[k], d[k]) for k in range(3)]
    w = (solid & ~far).astype(F)
    now, before = cam.project(point, w), previous.project(point, w)
    mirror_motion = np.stack([before[0] - now[0], before[1] - now[1]], -1)
    mirror_motion = np.where((mirror & solid)[..., None], mirror_motion, motion)

    stack = lambda a: np.stack(a, -1).astype(F)
    normal = stack(n) * solid[..., None]
    n_dot_v = -(normal * stack(d)).sum(-1) / length
    f0 = np.where(mirror[..., None], F(MIRROR_F0), F(0)) * np.ones(3, F)
    return {
        "color": stack(colour),
        "diffuse_albedo": np.where(solid[..., None], stack(albedo), F(0.5)),
        "specular_albedo": specular_albedo(f0, np.where(mirror, F(0), F(1)), n_dot_v) * (mirror & solid)[..., None],
        "normal": normal,
        "roughness": np.where(solid & ~mirror, F(1), F(0)),
        "depth": np.where(solid, t, F(SKY_DISTANCE)).astype(F),
        "motion": motion.astype(F),
        "mirror_motion": mirror_motion.astype(F),
        "hit_distance": hit.astype(F),
        "mirror": kind == MIRROR,
        "solid": solid,
    }


def reference(cam, grid=6):
    """Noise-free colour averaged over the pixel area, no jitter."""
    px, py = pixel_grid(cam)
    o = [np.full_like(px, cam.eye[k]) for k in range(3)]

    def one(i):
        dx, dy = (i % grid + 0.5) / grid - 0.5, (i // grid + 0.5) / grid - 0.5
        return np.stack(shade(o, cam.ray(px + F(dx), py + F(dy)), None)[0], -1)

    total = np.zeros((cam.height, cam.width, 3), np.float64)
    with ThreadPoolExecutor(12) as pool:
        for image in pool.map(one, range(grid * grid)):
            total += image
    return (total / (grid * grid)).astype(F)


def halton(index, base):
    result, f = 0.0, 1.0
    while index:
        f /= base
        result += f * (index % base)
        index //= base
    return result


def jitter(frame):
    """Halton (2, 3) sample position relative to the pixel centre, 64 phases."""
    i = frame % 64 + 1
    return halton(i, 2) - 0.5, halton(i, 3) - 0.5
