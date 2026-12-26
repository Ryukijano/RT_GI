"""A fleet of robot worlds in one scene: randomised L-shaped corridors, each with a robot camera and maybe a person behind the corner.

Canonical frame of a world (metres): the robot drives along -z in corridor 1 (x in [-w1/2, w1/2], z in [0, L1]); corridor 2 leaves the junction
(z in [-w2, 0]) towards +x. `side` = -1 mirrors x. Worlds sit on a grid, far enough apart that they never see each other.
"""

import numpy as np, slangpy as spy
from .gpu import device, buf, MAT, LIGHT, U
from .scene import Mesh

L1, L2, SPACING, NL, FPS = 9.0, 10.0, 24.0, 4, 15
INST = np.dtype([("m", "<f4", (3, 4)), ("id_mask", "<u4"), ("sbt_flags", "<u4"), ("blas", "<u8")])
WORLD = np.dtype([("origin", "f4", 3), ("side", "f4"), ("epoch", "f4", 3), ("exposure", "f4")])
CAM = np.dtype(
    [
        ("p", "f4", 3),
        ("pad", "f4"),
        ("r", "f4", 3),
        ("pad1", "f4"),
        ("u", "f4", 3),
        ("pad2", "f4"),
        ("f", "f4", 3),
        ("pad3", "f4"),
    ]
)
KINDS = ("approach", "none", "leaving", "standing", "lamp_event")


def _unit():
    g = Mesh()
    g.box([-0.5] * 3, [0.5] * 3, 0)
    return g


def _ell(parts):
    g = Mesh()
    for c, r, m in parts:
        n = len(g.v)
        g.sphere([0, 0, 0], 1, m, 20, 12)
        g.v[n] = (g.v[n] * np.asarray(r) + np.asarray(c)).astype(np.float32)
        q = g.n[n] / np.asarray(r)
        g.n[n] = (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)
    return g


# body parts: origin at the joint they swing about; materials 0 shirt, 1 trousers, 2 skin
PARTS = dict(
    box=_unit(),
    torso=_ell([([0, 1.12, 0], [0.2, 0.36, 0.13], 0), ([0, 1.62, 0], [0.095, 0.125, 0.11], 2)]),
    leg=_ell([([0, -0.42, 0], [0.085, 0.45, 0.1], 1), ([0, -0.82, 0.05], [0.06, 0.05, 0.13], 1)]),
    arm=_ell([([0, -0.28, 0], [0.055, 0.33, 0.06], 0)]),
)
BOX, TORSO, LEG, ARM = range(4)
NM = 12  # materials per world: 0 wall 1 floor 2 ceiling 3-5 shirt/trousers/skin 6-10 props 11 trim
N_STATIC, N_PROP, N_PERSON = 10, 6, 5
K = N_STATIC + N_PROP + N_PERSON


class Fleet:
    """One batch of episodes: `W` worlds for `T` frames. All arrays are precomputed; `upload` records a frame's data into the command stream."""

    def __init__(self, W=256, T=64, seed=0, kinds=(0.5, 0.2, 0.1, 0.1, 0.1), hard=False):
        self.W, self.T, self.seed = W, T, seed
        r = self.r = np.random.default_rng(seed)
        U_ = r.uniform
        self.w1, self.w2, self.h = U_(1.6, 2.6, W), U_(1.6, 2.6, W), U_(2.3, 3.2, W)
        self.side = r.choice([-1.0, 1.0], W)
        self.kind = r.choice(5, W, p=kinds)
        n = int(np.ceil(np.sqrt(W)))
        i = np.arange(W)
        self.origin = np.stack([(i % n) * SPACING, np.zeros(W), (i // n) * SPACING], 1)
        self._materials()
        self._lamps()
        self._person()
        self._camera()
        self._instances()
        self._state()

    def _materials(self):
        r, W = self.r, self.W
        grey = lambda lo, hi, sat: np.clip(r.uniform(lo, hi, (W, 1)) * (1 + r.uniform(-sat, sat, (W, 3))), 0.03, 0.92)
        m = np.zeros((W, NM), MAT)
        m["rough"] = 1
        self.alb = dict(wall=grey(0.35, 0.88, 0.16), floor=grey(0.12, 0.6, 0.22), ceil=grey(0.6, 0.9, 0.05))
        m["base"][:, 0], m["base"][:, 1], m["base"][:, 2] = self.alb["wall"], self.alb["floor"], self.alb["ceil"]
        self.floor_rough = r.uniform(0.2, 0.9, W)
        m["rough"][:, 1] = self.floor_rough
        m["spec"][:, 1] = 1
        m["base"][:, 3], m["base"][:, 4] = r.uniform(0.05, 0.8, (W, 3)), r.uniform(0.04, 0.4, (W, 3))
        m["base"][:, 5] = np.array([0.6, 0.42, 0.33]) * r.uniform(0.35, 1.2, (W, 1))
        m["base"][:, 6:11] = r.uniform(0.05, 0.75, (W, 5, 3))
        m["base"][:, 11] = grey(0.2, 0.7, 0.1)
        m["base2"] = m["base"]
        m["scale"] = 1
        self.m = m

    def _lamps(self):
        """Up to 3 lamps in the side corridor and 1 in the robot's own. power is per frame so lamps can dim or switch."""
        r, W, T = self.r, self.W, self.T
        n = r.choice([1, 2, 3], W, p=[0.4, 0.35, 0.25])
        self.up = r.random((W, NL)) < 0.35
        self.lp = np.zeros((W, NL, 3))
        on = np.zeros((W, NL), bool)
        for k in range(3):
            on[:, k] = k < n
            self.lp[:, k, 0] = self.w1 / 2 + 1.6 + 3.1 * k + r.uniform(-0.5, 0.9, W)
            self.lp[:, k, 2] = -self.w2 / 2 + r.uniform(-0.25, 0.25, W)
        on[:, 3] = r.random(W) < 0.75
        self.lp[:, 3, 0] = r.uniform(-0.3, 0.3, W)
        self.lp[:, 3, 2] = r.uniform(4.0, 8.2, W)
        self.up[:, 3] &= r.random(W) < 0.5
        self.lp[..., 1] = np.where(self.up, self.h[:, None] - r.uniform(0.35, 0.6, (W, NL)), self.h[:, None] - 0.012)
        cct = r.uniform(0, 1, (W, 1, 1))
        tint = (1 - cct) * np.array([1.0, 0.82, 0.6]) + cct * np.array([0.86, 0.95, 1.0])
        P = r.uniform(0.5, 1.6, (W, NL, 1)) * tint * np.where(self.up[..., None], 60.0, 26.0)
        P[:, 3] *= r.uniform(0.1, 1.1, (W, 1))
        self.P = P * on[..., None]
        self.gain = np.ones((W, T, NL))
        t = np.arange(T) / FPS
        for w in np.where(self.kind == 4)[0]:  # a lamp dims, brightens or flickers: a light change that is not a person
            k = int(r.integers(0, n[w])) if r.random() < 0.7 else 3
            t0 = r.uniform(0.3, T / FPS * 0.7)
            g = r.uniform(0.45, 1.5)
            tau = r.uniform(0.05, 0.8)
            self.gain[w, :, k] = (
                1 + (g - 1) * np.clip((t - t0) / tau, 0, 1)
                if r.random() < 0.75
                else 1 + 0.12 * np.sin(2 * np.pi * r.uniform(0.4, 2) * t)
            )

    def _person(self):
        r, W, T = self.r, self.W, self.T
        t = np.arange(T) / FPS
        self.v = r.uniform(0.7, 1.7, W)
        self.robot_v = r.uniform(0.4, 1.4, W)
        self.z0 = np.minimum(r.uniform(3.5, 7.5, W), 0.8 + self.robot_v * T / FPS + 2.2)
        x1 = self.w1 / 2
        lat = r.uniform(-0.25, 0.25, W) * (self.w2 - 1)
        near = r.uniform(1.6, T / FPS + 0.6, W)
        X = np.zeros((W, T))
        Z = np.tile((-self.w2 / 2 + lat)[:, None], (1, T))
        yaw = np.full((W, T), -np.pi / 2)
        on = np.isin(self.kind, (0, 2, 3))
        a, l, s = (self.kind == i for i in (0, 2, 3))
        X[a] = (x1[a] + self.v[a] * near[a])[:, None] - self.v[a][:, None] * t
        turn = X < 0.0
        Z = np.where(a[:, None] & turn, Z - X, Z)
        yaw = np.where(a[:, None] & turn, 0.0, yaw)
        X = np.where(a[:, None] & turn, 0.0, X)  # reaches the corner after `near` seconds, then walks towards the robot
        X[l] = (x1[l] + r.uniform(0.8, 3, l.sum()))[:, None] + self.v[l][:, None] * t
        yaw[l] = np.pi / 2
        X[s] = (x1[s] + r.uniform(0.8, 5, s.sum()))[:, None]
        yaw[s] = r.uniform(-np.pi, np.pi, (s.sum(), 1))
        X = np.minimum(X, x1[:, None] + L2 - 0.6)
        Z = np.minimum(Z, L1 - 0.5)
        self.px, self.pz, self.pyaw, self.on = X, Z, yaw, on
        step = np.where(s, 0, self.v)
        self.phase = 2 * np.pi * (step[:, None] * t / 1.35 + r.random((W, 1)))
        self.swing = 0.55 * np.clip(step, 0, 1.2) / 1.2

    def _camera(self):
        r, W, T = self.r, self.W, self.T
        t = np.arange(T) / FPS
        z = np.maximum(self.z0[:, None] - self.robot_v[:, None] * t, 0.75)
        self.rz = z
        hc, x = r.uniform(0.35, 1.3, W), r.uniform(-0.25, 0.25, W) * (self.w1 - 0.8)
        fov = np.radians(r.uniform(68, 96, W))
        yaw = r.uniform(-0.1, 0.1, W)[:, None] + 0.012 * np.sin(
            2 * np.pi * r.uniform(0.5, 2, (W, 1)) * t + r.uniform(0, 6, (W, 1))
        )
        pitch = r.uniform(-0.14, 0.06, W)[:, None] + 0.008 * np.sin(2 * np.pi * r.uniform(1, 3, (W, 1)) * t)
        f = np.stack([np.sin(yaw) * np.cos(pitch), np.sin(pitch), -np.cos(yaw) * np.cos(pitch)], -1)
        rt = np.cross(f, [0, 1, 0])
        rt /= np.linalg.norm(rt, axis=-1, keepdims=True)
        up = np.cross(rt, f)
        c = np.zeros((T, W), CAM)
        th = np.tan(fov / 2)[:, None, None]
        p = np.stack([np.tile(x[:, None], (1, T)), np.tile(hc[:, None], (1, T)), z], -1)
        mir = np.stack([self.side, np.ones(W), np.ones(W)], 1)[:, None]
        c["p"] = (p * mir + self.origin[:, None]).swapaxes(0, 1)
        c["r"], c["u"], c["f"] = (
            (rt * th * mir * self.side[:, None, None]).swapaxes(0, 1),
            (up * th * 0.75).swapaxes(0, 1) * mir.swapaxes(0, 1),
            (f * mir).swapaxes(0, 1),
        )
        self.cam = (
            c  # 4:3 image; the right vector is re-derived for mirrored worlds so the corridor really opens to the left
        )

    def _instances(self):
        r, W, T = self.r, self.W, self.T
        w1, w2, h = self.w1, self.w2, self.h
        x0, x1, th = -w1 / 2, w1 / 2, 0.1
        A = np.zeros((W, K), INST)
        B = []

        def slab(lo, hi, mat):
            B.append(
                (
                    np.stack(np.broadcast_arrays(*lo), -1) * np.ones((W, 1)),
                    np.stack(np.broadcast_arrays(*hi), -1) * np.ones((W, 1)),
                    mat,
                )
            )

        o = np.zeros(W)
        slab((x0 - th, o - th, -w2 - th), (x1 + L2 + th, o, o + L1 + th), 1)
        slab((x0 - th, h, -w2 - th), (x1 + L2 + th, h + th, o + L1 + th), 2)
        slab((x0 - th, o, -w2 - th), (x0, h, o + L1 + th), 0)
        slab((x1, o, o), (x1 + th, h, o + L1 + th), 0)
        slab((x0 - th, o, -w2 - th), (x1 + L2 + th, h, -w2), 0)
        slab((x1, o, o), (x1 + L2 + th, h, o + th), 0)
        slab((x1 + L2, o, -w2 - th), (x1 + L2 + th, h, o + th), 0)
        slab((x0 - th, o, o + L1), (x1 + th, h, o + L1 + th), 0)
        slab((x0, o, o + 0.001), (x0 + 0.015, o + 0.1, o + L1), 11)
        slab((x0, o, -w2), (x1 + L2, o + 0.1, -w2 + 0.015), 11)  # shell and skirting
        for k in range(N_PROP):  # cabinets, bins and boxes against the walls, leaving the walkway free
            s = np.stack([r.uniform(0.12, 0.4, W), r.uniform(0.2, 1.7, W), r.uniform(0.2, 0.9, W)], 1)
            on = r.random(W) < 0.55
            if k < 3:
                lft = r.random(W) < 0.5
                cx = np.where(lft, x0 + s[:, 0] / 2 + 0.02, x1 - s[:, 0] / 2 - 0.02)
                cz = r.uniform(0.6, L1 - 1, W)
            else:
                s = s[:, [2, 1, 0]]
                cx = x1 + r.uniform(0.6, L2 - 1.5, W)
                cz = -w2 + s[:, 2] / 2 + 0.02
            s = s * on[:, None] + 1e-4 * ~on[:, None]
            slab((cx - s[:, 0] / 2, o, cz - s[:, 2] / 2), (cx + s[:, 0] / 2, s[:, 1], cz + s[:, 2] / 2), 6 + k % 5)
        self.mesh_of = np.array([BOX] * len(B) + [TORSO, LEG, LEG, ARM, ARM])
        self.mat_of = np.array([b[2] for b in B] + [3] * 5)
        for k, (lo, hi, _) in enumerate(B):
            c, s = (lo + hi) / 2, hi - lo
            c = c * np.stack([self.side, o + 1, o + 1], 1) + self.origin
            A["m"][:, k, 0, 0], A["m"][:, k, 1, 1], A["m"][:, k, 2, 2] = s.T
            A["m"][:, k, :, 3] = c
        A["id_mask"] = (np.arange(W * K).reshape(W, K) & 0xFFFFFF) | (0xFF << 24)
        A["id_mask"][:, len(B) :] &= np.where(self.on, 0xFFFFFFFF, 0x00FFFFFF).astype(np.uint32)[:, None]
        self.static, self.nb = A, len(B)

    def _limbs(self, t):
        """Object-to-world matrices of the five body parts at frame t, W x 5 x 3 x 4."""
        W = self.W
        yaw = self.pyaw[:, t]
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.zeros((W, 3, 3))
        R[:, 0, 0], R[:, 0, 2], R[:, 1, 1], R[:, 2, 0], R[:, 2, 2] = c, s, 1, -s, c
        M = np.zeros((W, 5, 3, 4))
        a = np.sin(self.phase[:, t]) * self.swing
        bob = 0.02 * np.abs(np.cos(self.phase[:, t]))
        for i, (x, y, sg) in enumerate(
            ((0, 0, 0), (-0.1, 0.87, 1), (0.1, 0.87, -1), (-0.25, 1.36, -0.7), (0.25, 1.36, 0.7))
        ):
            q = a * sg
            X = np.zeros((W, 3, 3))
            X[:, 0, 0] = 1
            X[:, 1, 1], X[:, 1, 2], X[:, 2, 1], X[:, 2, 2] = np.cos(q), -np.sin(q), np.sin(q), np.cos(q)
            M[:, i, :, :3] = R @ X
            M[:, i, :, 3] = np.einsum("wij,j->wi", R, np.array([x, y, 0.0])) + np.stack(
                [self.px[:, t], bob, self.pz[:, t]], 1
            )
        F = np.array([[1.0]])
        m = self.side[:, None, None]
        M[:, :, 0, :] *= m
        M[:, :, :, 0] *= m
        M[:, :, :, 3] += self.origin[:, None]
        return M  # mirror world x, and local x so the part stays right-handed

    def instances(self, t):
        A = self.static.copy()
        A["m"][:, self.nb :] = self._limbs(t)
        return A.reshape(-1)

    def lights(self, t):
        W = self.W
        a = np.zeros((W, NL), LIGHT)
        P = self.P * self.gain[:, t, :, None]
        up = self.up
        u = np.where(up[..., None], [0, 0, 0.5], [0.9, 0, 0])
        v = np.where(up[..., None], [0.9, 0, 0], [0, 0, 0.5])
        mir = np.stack([self.side, np.ones(W), np.ones(W)], 1)[:, None]
        u, v = u * mir, v * mir
        fl = self.side[:, None, None] < 0
        u, v = np.where(fl, v, u), np.where(fl, u, v)
        a["p"] = self.lp * mir + self.origin[:, None] - u / 2 - v / 2
        a["u"], a["v"] = u, v
        a["n"] = np.where(up[..., None], [0, 1, 0], [0, -1, 0])
        a["area"] = 0.45
        a["Le"] = P
        w = P.mean(-1)
        a["pmf"] = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
        a["cdf"] = np.cumsum(a["pmf"], 1)
        return a.reshape(-1)

    def worlds(self):
        a = np.zeros(self.W, WORLD)
        a["origin"], a["side"], a["exposure"] = self.origin, self.side, 1
        a["epoch"][:, 1] = 20.0 * (self.seed % 150)
        return a

    def _state(self):
        pass

    def state(self, t):
        """What the simulator knows, in the canonical frame: shell, reflectances, lamps, person. W x S float32."""
        P = np.log1p(self.P * self.gain[:, t, :, None]) / 4
        lx = np.where(self.P.sum(-1) > 0, 1.0, 0.0)[..., None]
        lamps = np.concatenate([(self.lp / [5, 3, 5]) * lx, self.up[..., None] * lx, P], -1).reshape(self.W, -1)
        on = self.on.astype(float)
        return np.concatenate(
            [
                np.stack([self.w1 / 2 - 1, self.w2 / 2 - 1, self.h - 2.7, self.floor_rough], 1),
                self.alb["wall"],
                self.alb["floor"],
                self.alb["ceil"],
                lamps,
                np.stack(
                    [
                        on,
                        on * self.px[:, t] / 5,
                        on * self.pz[:, t] / 5,
                        on * np.sin(self.pyaw[:, t]),
                        on * np.cos(self.pyaw[:, t]),
                    ],
                    1,
                ),
            ],
            1,
        ).astype(np.float32)


class FleetGPU:
    """GPU side of a fleet: shared part meshes, one top level structure rebuilt each frame. `load` swaps in a new batch of episodes."""

    def __init__(self, W, res=(128, 96)):
        self.W, self.res, d = W, res, device()
        V, N, F, M, first, nv = [], [], [], [], [0], 0
        self.blas, self._keep = [], []
        enc = d.create_command_encoder()
        bi = spy.BufferUsage.acceleration_structure_build_input
        for g in PARTS.values():
            v, f = np.concatenate(g.v).astype(np.float32), np.concatenate(g.f).astype(np.uint32)
            vb, ib = buf(v, 12, extra=bi), buf(f, 4, extra=bi)
            V.append(v)
            N.append(np.concatenate(g.n).astype(np.float32))
            F.append(f + nv)
            M.append(np.concatenate(g.m))
            nv += len(v)
            first.append(first[-1] + len(f))
            desc = spy.AccelerationStructureBuildDesc(
                {
                    "inputs": [
                        spy.AccelerationStructureBuildInputTriangles(
                            {
                                "vertex_buffers": [vb],
                                "vertex_format": spy.Format.rgb32_float,
                                "vertex_count": len(v),
                                "vertex_stride": 12,
                                "index_buffer": ib,
                                "index_format": spy.IndexFormat.uint32,
                                "index_count": f.size,
                                "flags": spy.AccelerationStructureGeometryFlags.opaque,
                            }
                        )
                    ],
                    "flags": spy.AccelerationStructureBuildFlags.prefer_fast_trace,
                }
            )
            sz = d.get_acceleration_structure_sizes(desc)
            sc = d.create_buffer(size=sz.scratch_size, usage=spy.BufferUsage.unordered_access)
            a = d.create_acceleration_structure(size=sz.acceleration_structure_size)
            enc.build_acceleration_structure(desc=desc, dst=a, src=None, scratch_buffer=sc)
            self.blas.append(a)
            self._keep += [vb, ib, sc]
        enc.global_barrier()
        d.submit_command_buffer(enc.finish())
        d.wait()
        self.first = first
        self.pos, self.nrm, self.idx, self.trimat, self.uv = (
            buf(np.concatenate(V), 12),
            buf(np.concatenate(N), 12),
            buf(np.concatenate(F), 12),
            buf(np.concatenate(M).astype(np.uint32), 4),
            buf(np.zeros((nv, 2), np.float32), 8),
        )
        l = d.create_acceleration_structure_instance_list(
            len(self.blas)
        )  # learn the native addresses once, then fill instance data in bulk
        for i, b in enumerate(self.blas):
            l.write(
                i,
                {
                    "transform": spy.float3x4.identity(),
                    "instance_id": i,
                    "instance_mask": 255,
                    "instance_contribution_to_hit_group_index": 0,
                    "flags": spy.AccelerationStructureInstanceFlags.none,
                    "acceleration_structure": b.handle,
                },
            )
        self.addr = l.build_input_instances().instance_buffer.buffer.to_numpy().view(INST)["blas"].copy()
        n = W * K
        self.inst = buf(stride=64, count=n, extra=bi)
        self.lb, self.cb = buf(stride=LIGHT.itemsize, count=W * NL), buf(stride=CAM.itemsize, count=W)
        self.desc = spy.AccelerationStructureBuildDesc(
            {
                "inputs": [
                    spy.AccelerationStructureBuildInputInstances(
                        {"instance_buffer": spy.BufferOffsetPair(self.inst), "instance_stride": 64, "instance_count": n}
                    )
                ],
                "flags": spy.AccelerationStructureBuildFlags.prefer_fast_build,
            }
        )
        sz = d.get_acceleration_structure_sizes(self.desc)
        self.scratch = d.create_buffer(size=sz.scratch_size, usage=spy.BufferUsage.unordered_access)
        self.tlas = d.create_acceleration_structure(size=sz.acceleration_structure_size)
        self.tex = None

    def load(self, fleet):
        self.f = fleet
        me, W = fleet.mesh_of, fleet.W
        self.blas_of = self.addr[me]
        self.ginst = buf(
            np.stack(
                [
                    np.tile(np.asarray(self.first[:-1], np.uint32)[me], W),
                    (np.arange(W)[:, None] * NM + fleet.mat_of).ravel().astype(np.uint32),
                ],
                1,
            ).astype(np.uint32),
            8,
        )
        self.mats = buf(fleet.m.reshape(-1).view(np.uint8), MAT.itemsize)
        self.wb = buf(fleet.worlds().view(np.uint8), WORLD.itemsize)
        self.sb = buf(fleet.state(0), 4)
        self.ns = fleet.state(0).shape[1]
        self.frames = {}
        return self

    def _pack(self, t):
        a = self.f.instances(t)
        a["blas"] = np.tile(self.blas_of, self.W)
        return (
            a.view(np.uint8).copy(),
            self.f.lights(t).view(np.uint8).copy(),
            self.f.cam[t].view(np.uint8).copy(),
            self.f.state(t).ravel().copy(),
        )

    def upload(self, enc, t):
        if t not in self.frames:
            self.frames[t] = self._pack(t)
        a, l, c, s = self.frames[t]
        enc.upload_buffer_data(self.inst, 0, a)
        enc.upload_buffer_data(self.lb, 0, l)
        enc.upload_buffer_data(self.cb, 0, c)
        enc.upload_buffer_data(self.sb, 0, s)
        enc.global_barrier()

    def build(self, enc):
        enc.build_acceleration_structure(desc=self.desc, dst=self.tlas, src=None, scratch_buffer=self.scratch)

    def vars(self):
        return dict(
            gTlas=self.tlas,
            gPos=self.pos,
            gNrm=self.nrm,
            gIdx=self.idx,
            gTriMat=self.trimat,
            gInst=self.ginst,
            gMats=self.mats,
            gLights=self.lb,
            gNumLights=NL,
            gEnv=spy.float3(0),
            gEps=1e-3,
            gWorlds=self.wb,
            gCams=self.cb,
            gState=self.sb,
            gStateN=self.ns,
            gW=self.W,
            gRes=spy.uint2(*self.res),
        )
