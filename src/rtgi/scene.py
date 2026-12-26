"""Procedural test scenes. One axis of difficulty each. Units are metres, y is up."""

import json, numpy as np


class Mesh:
    def __init__(self):
        self.v, self.n, self.uv, self.f, self.m, self.mats, self.names = [], [], [], [], [], [], {}

    def mat(self, name, base, rough=1.0, metal=0.0, spec=0.0, base2=None, tex=0, scale=1.0, tex_id=0):
        if name not in self.names:
            self.names[name] = len(self.mats)
            self.mats.append(
                (
                    np.asarray(base, float),
                    rough,
                    np.asarray(base2 if base2 is not None else base, float),
                    metal,
                    spec,
                    tex,
                    scale,
                    tex_id,
                )
            )
        return self.names[name]

    def tris(self, v, f, m, n=None, uv=None):
        o = sum(len(x) for x in self.v)
        v = np.asarray(v, np.float32).reshape(-1, 3)
        f = np.asarray(f, np.uint32).reshape(-1, 3)
        self.v.append(v)
        self.n.append(np.zeros_like(v) if n is None else np.asarray(n, np.float32))
        self.uv.append(np.zeros((len(v), 2), np.float32) if uv is None else np.asarray(uv, np.float32))
        self.f.append(f + o)
        self.m.append(np.full(len(f), m, np.uint32) if np.isscalar(m) else np.asarray(m, np.uint32))

    def quad(self, p, u, v, m):
        p, u, v = (np.asarray(a, float) for a in (p, u, v))
        self.tris([p, p + u, p + u + v, p + v], [[0, 1, 2], [0, 2, 3]], m)

    def box(self, lo, hi, m, rot=0.0, faces="xXyYzZ"):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        c = (lo + hi) / 2
        h = (hi - lo) / 2
        s, k = np.sin(rot), np.cos(rot)
        R = np.array([[k, 0, s], [0, 1, 0], [-s, 0, k]])
        for ax, ch in enumerate("xyz"):
            for sg, cc in ((-1, ch), (1, ch.upper())):
                if cc not in faces:
                    continue
                a, b = (ax + 1) % 3, (ax + 2) % 3
                e = np.eye(3)
                cen = e[ax] * h[ax] * sg
                q = [
                    cen - e[a] * h[a] - e[b] * h[b],
                    cen + e[a] * h[a] - e[b] * h[b],
                    cen + e[a] * h[a] + e[b] * h[b],
                    cen - e[a] * h[a] + e[b] * h[b],
                ]
                self.tris([R @ x + c for x in q], [[0, 1, 2], [0, 2, 3]], m)

    def sphere(self, c, r, m, nu=48, nv=24):
        th = np.linspace(0, np.pi, nv + 1)
        ph = np.linspace(0, 2 * np.pi, nu + 1)
        T, P = np.meshgrid(th, ph, indexing="ij")
        n = np.stack([np.sin(T) * np.cos(P), np.cos(T), np.sin(T) * np.sin(P)], -1).reshape(-1, 3)
        i = np.arange(nv)[:, None] * (nu + 1) + np.arange(nu)[None]
        i = i.ravel()
        self.tris(
            n * r + np.asarray(c),
            np.concatenate([np.stack([i, i + 1, i + nu + 2], 1), np.stack([i, i + nu + 2, i + nu + 1], 1)]),
            m,
            n,
        )

    def cylinder(self, c, r, h, m, nu=48):
        ph = np.linspace(0, 2 * np.pi, nu + 1)
        n = np.stack([np.cos(ph), 0 * ph, np.sin(ph)], 1)
        b = n * r + np.asarray(c)
        t = b + [0, h, 0]
        i = np.arange(nu)
        k = nu + 1
        self.tris(
            np.concatenate([b, t]),
            np.concatenate([np.stack([i, i + 1, i + 1 + k], 1), np.stack([i, i + 1 + k, i + k], 1)]),
            m,
            np.concatenate([n, n]),
        )


def room(g, lo, hi, floor, ceil, left, right, back, front):
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    X, Y, Z = x1 - x0, y1 - y0, z1 - z0
    g.quad([x0, y0, z0], [X, 0, 0], [0, 0, Z], floor)
    g.quad([x0, y1, z0], [X, 0, 0], [0, 0, Z], ceil)
    g.quad([x0, y0, z0], [0, Y, 0], [0, 0, Z], left)
    g.quad([x1, y0, z0], [0, Y, 0], [0, 0, Z], right)
    g.quad([x0, y0, z0], [X, 0, 0], [0, Y, 0], back)
    g.quad([x0, y0, z1], [X, 0, 0], [0, Y, 0], front)


def quad_light(center, u, v, Le):
    """One-sided rectangular emitter; it emits along cross(u, v)."""
    c, u, v = (np.asarray(a, float) for a in (center, u, v))
    return dict(p=c - u / 2 - v / 2, u=u, v=v, Le=np.asarray(Le, float))


class Scene:
    """mesh, camera, scale, and lights(t): t is seconds; mode is static | step | move."""

    def __init__(
        self,
        name,
        mesh,
        cam,
        lights,
        eps=1e-3,
        env=(0, 0, 0),
        exposure=1.0,
        bounds=None,
        textures=None,
        objects=None,
        poses=None,
    ):
        self.objects = objects or {}
        self.poses = poses or (lambda t: {k: np.eye(4) for k in self.objects})
        self.name, self.mesh, self.cam, self._lights, self.eps, self.env, self.exposure, self.textures = (
            name,
            mesh,
            cam,
            lights,
            eps,
            env,
            exposure,
            textures,
        )
        v = np.concatenate(mesh.v)
        self.bounds = bounds or (v.min(0), v.max(0))

    def lights(self, phase):
        return self._lights(phase)  # phase in [0, 1] moves the light along its path


def diffuse_room():
    """All Lambertian. One up-light, so almost everything on screen is indirect."""
    g = Mesh()
    W = g.mat("white", [0.75] * 3)
    Rd = g.mat("red", [0.65, 0.06, 0.05])
    G = g.mat("green", [0.12, 0.48, 0.1])
    B = g.mat("blue", [0.12, 0.2, 0.6])
    O = g.mat("ochre", [0.7, 0.45, 0.15])
    D = g.mat("dark", [0.18] * 3)
    room(g, (-4, 0, -3), (4, 3, 5), g.mat("floor", [0.5, 0.42, 0.34]), W, Rd, G, W, W)
    g.box([-2.6, 0, -1.6], [-1.6, 1.9, -0.7], W, 0.35)
    g.box([0.6, 0, -1.8], [1.8, 0.9, -0.6], O, -0.3)
    g.box([2.2, 0, -0.2], [2.9, 1.5, 0.5], B, 0.2)
    g.box([-0.6, 0, 0.2], [0.4, 0.45, 1.0], D, 0.5)
    for x in (-3.2, 3.2):
        g.cylinder([x, 0, 1.2], 0.18, 3, W)
    g.box([-3.9, 1.2, -2.9], [-1.2, 1.26, -2.5], W)
    g.box([-3.9, 1.8, -2.9], [-1.2, 1.86, -2.5], W)
    g.sphere([1.2, 1.25, -1.2], 0.35, W)
    g.sphere([-0.1, 0.7, 0.6], 0.25, Rd)

    def L(s):
        x = -2.4 + 4.8 * s
        return [quad_light([x, 2.2, -0.6], [0, 0, 0.7], [0.7, 0, 0], [38, 34, 28])]  # emits up (+y)

    return Scene("diffuse_room", g, dict(pos=[0, 1.6, 4.6], look=[0, 1.25, -1], fov=62), L)


def glossy_gallery():
    """Glossy floor and rough metals: the second hit is strongly view dependent."""
    g = Mesh()
    W = g.mat("white", [0.72] * 3, 0.6, 0, 1)
    F = g.mat("floor", [0.32, 0.3, 0.28], 0.22, 0, 1, [0.12, 0.11, 0.1], 1, 1.2)
    Au = g.mat("gold", [1, 0.72, 0.32], 0.28, 1, 1)
    Cu = g.mat("copper", [0.95, 0.55, 0.42], 0.2, 1, 1)
    St = g.mat("steel", [0.62, 0.62, 0.65], 0.35, 1, 1)
    Rd = g.mat("red", [0.6, 0.07, 0.06], 0.3, 0, 1)
    T = g.mat("teal", [0.06, 0.4, 0.42], 0.25, 0, 1)
    room(g, (-5, 0, -4), (5, 3.6, 6), F, W, T, Rd, W, W)
    for i, m in enumerate((Au, Cu, St)):
        x = -3 + 3 * i
        g.box([x - 0.9, 0.5, -3.95], [x + 0.9, 2.7, -3.85], m)
    for i in range(3):
        for sx in (-1, 1):
            g.cylinder([sx * 3.4, 0, -2 + 2.4 * i], 0.22, 3.6, St if i % 2 else Au)
    g.box([-1.6, 0, -1.4], [-0.5, 0.8, -0.4], St, 0.4)
    g.box([0.7, 0, -1.8], [1.7, 1.3, -0.9], T, -0.25)
    g.sphere([-1.05, 1.25, -0.9], 0.45, Cu, 96, 48)
    g.sphere([1.2, 1.75, -1.35], 0.45, Au, 96, 48)
    g.sphere([0.2, 0.4, 0.8], 0.4, St, 96, 48)

    def L(s):
        z = -2.8 + 5.2 * s
        return [
            quad_light([-1.8, 3.5, z], [1.1, 0, 0], [0, 0, 0.5], [24, 22, 19]),
            quad_light([2.1, 3.5, z - 0.8 if s < 0.5 else z - 0.8], [1.1, 0, 0], [0, 0, 0.5], [15, 18, 24]),
        ]

    return Scene("glossy_gallery", g, dict(pos=[0, 1.7, 5.4], look=[0, 1.2, -2], fov=60), L)


def thin_partitions():
    """2 cm walls, louvres and shelves between a bright and a dim room: leaks show up here."""
    g = Mesh()
    W = g.mat("white", [0.72] * 3)
    C = g.mat("cream", [0.7, 0.62, 0.48])
    B = g.mat("blue", [0.15, 0.25, 0.6])
    Rd = g.mat("red", [0.62, 0.1, 0.08])
    Wd = g.mat("wood", [0.42, 0.27, 0.15], 0.55, 0, 1, [0.3, 0.18, 0.1], 2, 9)
    room(g, (-5, 0, -5), (5, 2.8, 5), g.mat("floor", [0.45, 0.4, 0.36], 0.5, 0, 1), W, C, C, B, W)
    t = 0.01

    def wall(x0, x1, z, y0=0, y1=2.8, m=W):
        g.box([x0, y0, z - t], [x1, y1, z + t], m)

    wall(-5, -3.1, 0)
    wall(-2.2, 0.2, 0)
    wall(-3.1, -2.2, 0, 2.1, 2.8)
    wall(2.6, 5, 0)
    wall(0.2, 2.6, 0, 0, 0.9)
    wall(0.2, 2.6, 0, 2.3, 2.8)
    for i in range(18):
        y = 0.93 + i * 0.076
        g.box([0.2, y, -0.05], [2.6, y + 0.012, 0.05], Wd)  # louvres
    g.box([-1.01, 0, -5], [-0.99, 2.8, -1.4], W)
    g.box([-1.01, 0, 1.5], [-0.99, 1.7, 3.0], Rd)
    for k in range(6):
        g.box([3.2, 0.3 + 0.4 * k, 1.0], [4.9, 0.32 + 0.4 * k, 1.5], Wd)  # shelf boards
    for k in range(14):
        g.box(
            [3.25 + 0.115 * k, 0.32, 1.05],
            [3.25 + 0.115 * k + 0.05, 0.32 + 0.22 + 0.08 * (k % 3), 1.4],
            [Rd, B, C][k % 3],
        )
    g.box([-3.9, 0, 1.6], [-2.7, 0.75, 2.4], Wd, 0.2)
    g.box([1.2, 0, 2.0], [2.0, 0.5, 2.8], C, -0.4)
    g.sphere([-3.3, 1.05, 2.0], 0.3, W)

    def L(s):
        x = -4 + 7.4 * s
        return [quad_light([x, 2.7, -2.6], [0.9, 0, 0], [0, 0, 0.9], [46, 42, 36])]

    return Scene("thin_partitions", g, dict(pos=[-0.2, 1.5, 4.7], look=[0.1, 1.25, 0], fov=66), L)


def warehouse():
    """60 x 40 m hall with thousands of textured boxes: capacity and scale."""
    g = Mesh()
    rng = np.random.default_rng(7)
    W = g.mat("wall", [0.62, 0.6, 0.56], 1, 0, 0, [0.4, 0.38, 0.36], 3, 1.0)
    F = g.mat("floor", [0.4, 0.4, 0.42], 0.35, 0, 1, [0.3, 0.3, 0.3], 1, 0.5)
    S = g.mat("rack", [0.75, 0.3, 0.06], 0.5, 0, 1)
    room(g, (-30, 0, -20), (30, 9, 20), F, g.mat("roof", [0.55] * 3), W, W, W, W)
    cols = [
        g.mat(f"box{i}", c, 0.8, 0, 1, np.array(c) * 0.55, 1 + i % 3, 2.5 + i % 4)
        for i, c in enumerate(rng.uniform(0.12, 0.8, (12, 3)))
    ]
    for ix in range(-6, 7):
        x = ix * 4.4
        for z0 in (-17, -3, 9):
            L = 11 if z0 != 9 else 8
            for y in (0.1, 2.0, 3.9):
                g.box([x - 0.6, y, z0], [x + 0.6, y + 0.06, z0 + L], S)
            for zz in np.arange(z0, z0 + L + 0.1, 2.75 if z0 != 9 else 2.66):
                for sx in (-0.6, 0.55):
                    g.box([x + sx, 0, zz - 0.03], [x + sx + 0.05, 5.6, zz + 0.03], S)
            for y in (0.16, 2.06, 3.96):
                z = z0 + 0.15
                while z < z0 + L - 0.9:
                    w = rng.uniform(0.35, 0.85)
                    if rng.random() < 0.82:
                        h = rng.uniform(0.4, 1.6)
                        g.box(
                            [x - rng.uniform(0.3, 0.55), y, z],
                            [x + rng.uniform(0.3, 0.55), y + h, z + w],
                            cols[rng.integers(12)],
                        )
                    z += w + rng.uniform(0.04, 0.25)

    def L(s):
        out = [
            quad_light([-22 + 11 * i, 8.8, -6 + 12 * (i % 2)], [2.2, 0, 0], [0, 0, 1.0], [30, 29, 27]) for i in range(5)
        ]
        out.append(quad_light([-10 + 20 * s, 5.5, 5.5], [0, 0, 1.2], [1.2, 0, 0], [70, 45, 25]))
        return out

    return Scene("warehouse", g, dict(pos=[-11, 2.2, 7.4], look=[3, 1.6, 2.2], fov=65), L)


SCENES = dict(
    diffuse_room=diffuse_room, glossy_gallery=glossy_gallery, thin_partitions=thin_partitions, warehouse=warehouse
)


def person(shirt=(0.32, 0.34, 0.42), trousers=(0.12, 0.13, 0.17), skin=(0.55, 0.38, 0.3)):
    """A 1.75 m mannequin, feet at the origin, facing +z. Rigid; good enough for how a body blocks and bounces light."""
    g = Mesh()
    S, T, K = g.mat("shirt", shirt), g.mat("trousers", trousers), g.mat("skin", skin)

    def ell(c, r, m):
        n = len(g.v)
        g.sphere([0, 0, 0], 1, m, 24, 14)
        g.v[n] = (g.v[n] * np.asarray(r) + np.asarray(c)).astype(np.float32)
        q = g.n[n] / np.asarray(r)
        g.n[n] = (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)

    for x in (-0.1, 0.1):
        ell([x, 0.44, 0], [0.085, 0.46, 0.1], T)
        ell([x, 0.05, 0.05], [0.06, 0.05, 0.13], T)
    ell([0, 1.12, 0], [0.2, 0.36, 0.13], S)
    ell([0, 1.62, 0], [0.095, 0.125, 0.11], K)
    for x in (-0.25, 0.25):
        ell([x, 1.08, 0.02], [0.055, 0.33, 0.06], S)
    return g


def pose(x=0, y=0, z=0, yaw=0.0):
    c, s = np.cos(yaw), np.sin(yaw)
    M = np.eye(4)
    M[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    M[:3, 3] = [x, y, z]
    return M


def blind_corner(
    width=2.0,
    height=2.6,
    near_light=0.3,
    hidden="up",
    floor=(0.42, 0.4, 0.38),
    wall=(0.72, 0.7, 0.66),
    rough=0.35,
    seed=0,
):
    """L-shaped corridor. The robot drives along -z towards the junction at z in [-width, 0]; the person is in the side corridor (+x), out of sight.
    hidden = 'up': the side corridor's lamp faces the ceiling, so nothing the robot sees is lit by it directly; 'down': an ordinary ceiling panel."""
    g = Mesh()
    W = g.mat("wall", wall)
    F = g.mat("floor", floor, rough, 0, 1)
    C = g.mat("ceiling", [0.8] * 3)
    h, w = height, width
    L1, L2 = 9.0, 10.0
    x0, x1 = -w / 2, w / 2
    g.quad([x0, 0, 0], [w, 0, 0], [0, 0, L1], F)
    g.quad([x0, h, 0], [w, 0, 0], [0, 0, L1], C)
    g.quad([x0, 0, -w], [w + L2, 0, 0], [0, 0, w], F)
    g.quad([x0, h, -w], [w + L2, 0, 0], [0, 0, w], C)
    g.quad([x0, 0, -w], [0, h, 0], [0, 0, w + L1], W)
    g.quad([x1, 0, 0], [0, h, 0], [0, 0, L1], W)
    g.quad([x0, 0, -w], [w + L2, 0, 0], [0, h, 0], W)
    g.quad([x1, 0, 0], [L2, 0, 0], [0, h, 0], W)
    g.quad([x1 + L2, 0, -w], [0, h, 0], [0, 0, w], W)
    g.quad([x0, 0, L1], [w, 0, 0], [0, h, 0], W)

    def L(s):
        far = (
            quad_light([x1 + 4.0, h - 0.45, -w / 2], [0, 0, 0.5], [0.9, 0, 0], [60, 56, 48])
            if hidden == "up"
            else quad_light([x1 + 4.0, h - 0.01, -w / 2], [0.9, 0, 0], [0, 0, 0.5], [26, 24, 21])
        )
        near = quad_light([0, h - 0.01, 6.0], [0.6, 0, 0], [0, 0, 0.6], np.array([26, 24, 21.0]) * near_light)
        return [far] + ([near] if near_light > 0 else [])

    return Scene(
        "blind_corner",
        g,
        dict(pos=[0, 0.5, 4.0], look=[0.15, 0.45, -2], fov=75),
        L,
        objects=dict(person=person()),
        poses=lambda t: dict(person=None),
    )


SCENES["blind_corner"] = blind_corner
