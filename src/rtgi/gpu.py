"""Device, kernels, buffers, scene upload and GPU timing."""

import os, sys, hashlib, numpy as np, slangpy as spy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
U = spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource
_dev = None


def device(interop=False):
    """The Vulkan device. Pass interop=True on the first call to share buffers with PyTorch."""
    global _dev
    if _dev is None:
        kw = {}
        if interop:
            import torch

            torch.cuda.init()
            torch.zeros(1, device="cuda")
            kw = dict(enable_cuda_interop=True, existing_device_handles=spy.get_cuda_current_context_native_handles())
        sys.stderr.flush()
        keep = os.dup(2)
        null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, 2)  # Mesa probes print noise here
        try:
            _dev = spy.Device(type=spy.DeviceType.vulkan, enable_debug_layers=bool(os.environ.get("RTGI_DEBUG")), **kw)
        finally:
            os.dup2(keep, 2)
            os.close(null)
            os.close(keep)
        spy.set_log_level(spy.LogLevel.error) if hasattr(spy, "set_log_level") else None
    return _dev


def buf(data=None, stride=None, count=None, extra=None):
    d = device()
    if data is not None:
        data = np.array(data, order="C")
        return d.create_buffer(
            size=data.nbytes, struct_size=stride or data.itemsize, usage=U | (extra or U), data=data.reshape(-1)
        )
    return d.create_buffer(size=stride * count, struct_size=stride, usage=U | (extra or U))


_kcache = {}


def kernels(file, entries, defines):
    """Compile entry points of one shader file with a set of defines (cached)."""
    key = (file, tuple(entries), tuple(sorted((k, str(v)) for k, v in defines.items())))
    if key not in _kcache:
        d = device()
        ses = d.create_slang_session(
            compiler_options=spy.SlangCompilerOptions(
                {
                    "include_paths": [ROOT / "shaders", ROOT / "external/SHARC/include"],
                    "defines": {k: str(v) for k, v in defines.items()},
                    "disable_warnings": ["41018", "15205"],
                }
            )
        )
        mod = ses.load_module(file)
        _kcache[key] = {e: d.create_compute_kernel(ses.link_program([mod], [mod.entry_point(e)])) for e in entries}
    return _kcache[key]


class Timer:
    """Collects named GPU spans over many frames without stalling between them."""

    def __init__(self, frames, spans):
        self.n, self.spans = frames, spans
        self.pool = device().create_query_pool(type=spy.QueryType.timestamp, count=2 * frames * len(spans))
        self.used = {}

    def span(self, enc, frame, name):
        return _Span(self, enc, frame, name)

    def results(self):
        """GPU milliseconds per span and frame; nan where a span was not recorded."""
        out = {k: np.full(self.n, np.nan) for k in self.spans}
        for f, k in self.used:
            t = self.pool.get_timestamp_results(2 * (f * len(self.spans) + self.spans.index(k)), 2)
            out[k][f] = (t[1] - t[0]) * 1e3
        return out


class _Span:
    def __init__(self, t, enc, f, name):
        self.t, self.e, self.i = t, enc, 2 * (f * len(t.spans) + t.spans.index(name))
        t.used[(f, name)] = 1

    def __enter__(self):
        self.e.global_barrier()
        self.e.write_timestamp(self.t.pool, self.i)

    def __exit__(self, *a):
        self.e.global_barrier()
        self.e.write_timestamp(self.t.pool, self.i + 1)


MAT = np.dtype(
    [
        ("base", "f4", 3),
        ("rough", "f4"),
        ("base2", "f4", 3),
        ("metal", "f4"),
        ("spec", "f4"),
        ("tex", "u4"),
        ("scale", "f4"),
        ("texid", "u4"),
    ]
)
LIGHT = np.dtype(
    [
        ("p", "f4", 3),
        ("pmf", "f4"),
        ("u", "f4", 3),
        ("area", "f4"),
        ("v", "f4", 3),
        ("cdf", "f4"),
        ("n", "f4", 3),
        ("pad0", "f4"),
        ("Le", "f4", 3),
        ("nominal", "f4"),
    ]
)


class SceneGPU:
    """Static mesh plus rigid objects. Poses are 4x4 object-to-world matrices; the top level structure is rebuilt when they change."""

    def __init__(self, scene):
        self.scene, d = scene, device()
        meshes = [scene.mesh] + list(scene.objects.values())
        self.names = list(scene.objects)
        mats = []
        V, N, T, F, K, first, nv, self.parts = [], [], [], [], [], [0], 0, []
        for m in meshes:
            v, f = np.concatenate(m.v).astype(np.float32), np.concatenate(m.f).astype(np.uint32)
            V.append(v)
            N.append(np.concatenate(m.n).astype(np.float32))
            T.append(np.concatenate(m.uv).astype(np.float32))
            F.append(f + nv)
            K.append(np.concatenate(m.m) + len(mats))
            mats += m.mats
            nv += len(v)
            first.append(first[-1] + len(f))
            self.parts.append((v, f))
        self.tris = first[-1]
        self.pos, self.nrm, self.idx = (
            buf(np.concatenate(V), 12),
            buf(np.concatenate(N), 12),
            buf(np.concatenate(F), 12),
        )  # scalar layout: float3 stride is 12
        self.uv = buf(np.concatenate(T), 8)
        self.trimat = buf(np.concatenate(K).astype(np.uint32), 4)
        self.first = buf(np.stack([np.asarray(first[:-1], np.uint32), np.zeros(len(first) - 1, np.uint32)], 1), 8)
        a = np.zeros(len(mats), MAT)
        for i, x in enumerate(mats):
            a[i] = (x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7])
        self.mats = buf(a.view(np.uint8), MAT.itemsize)
        self._lights = {}
        self.tex = scene.textures(d) if scene.textures else None
        self._keep = []
        self._ring = []
        self._tlas = {}
        self.hash = hashlib.md5(
            b"".join(
                [np.concatenate(V).tobytes(), np.concatenate(F).tobytes(), np.concatenate(K).tobytes(), a.tobytes()]
            )
        ).hexdigest()
        enc = d.create_command_encoder()
        self.blas = [self._blas(enc, v, f) for v, f in self.parts]
        enc.global_barrier()
        d.submit_command_buffer(enc.finish())
        d.wait()
        self.default = self.tlas(None)

    def _build(self, enc, desc, scratch=None, dst=None):
        d = device()
        sz = d.get_acceleration_structure_sizes(desc)
        scratch = scratch or d.create_buffer(size=sz.scratch_size, usage=spy.BufferUsage.unordered_access)
        a = dst or d.create_acceleration_structure(size=sz.acceleration_structure_size)
        enc.build_acceleration_structure(desc=desc, dst=a, src=None, scratch_buffer=scratch)
        return a, scratch

    def _blas(self, enc, v, f):
        bi = spy.BufferUsage.acceleration_structure_build_input
        vb, ib = buf(v, 12, extra=bi), buf(f, 4, extra=bi)
        tri = spy.AccelerationStructureBuildInputTriangles(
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
        a, sc = self._build(
            enc,
            spy.AccelerationStructureBuildDesc(
                {"inputs": [tri], "flags": spy.AccelerationStructureBuildFlags.prefer_fast_trace}
            ),
        )
        self._keep += [vb, ib, sc]
        return a

    def tlas(self, poses, enc=None):
        """poses: {object: 4x4} (missing objects are left out of the scene). Static calls are cached; pass enc to record a per-frame build."""
        P = self.scene.poses(0.0) if poses is None else poses
        d = device()
        live = [(0, np.eye(4))] + [
            (1 + self.names.index(k), np.asarray(m, float)) for k, m in P.items() if m is not None
        ]
        key = (
            None
            if enc is not None
            else hashlib.md5(b"".join(np.r_[i, np.round(m, 6).ravel()].tobytes() for i, m in live)).hexdigest()
        )
        if key in self._tlas:
            return self._tlas[key]
        inst = d.create_acceleration_structure_instance_list(len(live))
        for j, (i, m) in enumerate(live):
            inst.write(
                j,
                {
                    "transform": spy.float3x4(m[:3].astype(np.float32)),
                    "instance_id": i,
                    "instance_mask": 0xFF,
                    "instance_contribution_to_hit_group_index": 0,
                    "flags": spy.AccelerationStructureInstanceFlags.none,
                    "acceleration_structure": self.blas[i].handle,
                },
            )
        own = enc is None
        e = enc or d.create_command_encoder()
        a, sc = self._build(
            e,
            spy.AccelerationStructureBuildDesc(
                {
                    "inputs": [inst.build_input_instances()],
                    "flags": spy.AccelerationStructureBuildFlags.prefer_fast_build,
                }
            ),
        )
        e.global_barrier()
        if own:
            d.submit_command_buffer(e.finish())
            d.wait()
            self._tlas[key] = a
            self._keep.append(inst)
        else:
            self._ring = self._ring[-64:] + [(a, sc, inst)]
        return a

    def key(self, phase, poses, cam):
        """Fingerprint of everything a reference depends on."""
        P = self.scene.poses(0.0) if poses is None else poses
        L = self.scene.lights(round(float(phase), 6))
        h = hashlib.md5(self.hash.encode())
        for k in sorted(P):
            h.update(k.encode())
            h.update(np.round(np.asarray(P[k], float), 6).tobytes() if P[k] is not None else b"-")
        for l in L:
            [h.update(np.round(np.asarray(l[x], float), 6).tobytes()) for x in ("p", "u", "v", "Le")]
        c = cam or self.scene.cam
        h.update(repr([np.round(np.asarray(c[x], float), 6).tolist() for x in ("pos", "look", "fov")]).encode())
        h.update(
            repr(
                (
                    tuple(map(float, self.scene.env(phase) if callable(self.scene.env) else self.scene.env)),
                    self.scene.eps,
                )
            ).encode()
        )
        return h.hexdigest()[:12]

    def lights(self, phase):
        key = round(float(phase), 6)
        if key not in self._lights:
            L = self.scene.lights(key)
            a = np.zeros(max(len(L), 1), LIGHT)
            w = []
            for i, l in enumerate(L):
                n = np.cross(l["u"], l["v"])
                ar = np.linalg.norm(n)
                a[i]["p"], a[i]["u"], a[i]["v"], a[i]["n"], a[i]["area"], a[i]["Le"] = (
                    l["p"],
                    l["u"],
                    l["v"],
                    n / ar,
                    ar,
                    l["Le"],
                )
                a[i]["nominal"] = l.get("nominal", 1.0)
                w.append(ar * np.mean(l["Le"]))
            if L:
                a["pmf"] = np.asarray(w) / max(np.sum(w), 1e-12)
                a["cdf"] = np.cumsum(a["pmf"])
            self._lights[key] = (buf(a.view(np.uint8), LIGHT.itemsize), len(L))
        return self._lights[key]

    def vars(self, phase, tlas=None):
        lb, n = self.lights(phase)
        v = dict(
            gTlas=tlas or self.default,
            gPos=self.pos,
            gNrm=self.nrm,
            gIdx=self.idx,
            gTriMat=self.trimat,
            gInst=self.first,
            gMats=self.mats,
            gLights=lb,
            gNumLights=n,
            gEnv=spy.float3(*map(float, self.scene.env(phase) if callable(self.scene.env) else self.scene.env)),
            gEps=float(self.scene.eps),
        )
        if self.tex:
            v.update(gTexBase=self.tex[0], gTexMr=self.tex[1], gSamp=self.tex[2], gUv=self.uv)
        return v


def camera_vars(cam, res):
    p, l = np.asarray(cam["pos"], float), np.asarray(cam["look"], float)
    f = l - p
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 1, 0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    t = np.tan(np.radians(cam["fov"]) / 2)
    v3 = lambda a: spy.float3(*map(float, a))
    return dict(gCamPos=v3(p), gCamR=v3(r * t), gCamU=v3(u * t * res[1] / res[0]), gCamF=v3(f), gRes=spy.uint2(*res))
