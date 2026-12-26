import sys, itertools, numpy as np, slangpy as spy
from pathlib import Path

R = Path(__file__).resolve().parents[1]
dev = spy.Device(type=spy.DeviceType.vulkan, enable_debug_layers=False)
CAP = 1 << 16
N = 4096
for sh, demod, fade, resp in itertools.product((0, 1), (0, 1), (0, 1), (0, 1)):
    defs = {
        "SHARC_ENABLE_SH_ENCODING": sh,
        "SHARC_MATERIAL_DEMODULATION": demod,
        "SHARC_ENABLE_FADE_ACCELERATION": fade,
        "SHARC_ENABLE_RESPONSIVE_LIGHTING": resp,
        "SHARC_SEPARATE_EMISSIVE": 1,
    }
    name = f"sh={sh} demod={demod} fade={fade} responsive={resp}"
    try:
        k = {}
        for mode, eps in (("SHARC_UPDATE", ["update_main"]), ("SHARC_QUERY", ["resolve_main", "query_main"])):
            ses = dev.create_slang_session(
                compiler_options=spy.SlangCompilerOptions(
                    {
                        "include_paths": [R / "external/SHARC/include", R / "tests"],
                        "defines": {**{a: str(b) for a, b in defs.items()}, mode: "1"},
                    }
                )
            )
            mod = ses.load_module("smoke_sharc.slang")
            for e in eps:
                k[e] = dev.create_compute_kernel(ses.link_program([mod], [mod.entry_point(e)]))
        U = spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource
        buf = lambda stride, n: dev.create_buffer(
            size=stride * n, struct_size=stride, usage=U, data=np.zeros(stride * n, np.uint8)
        )
        b = dict(
            gHash=buf(8, CAP), gAccum=buf(32 if sh else 16, CAP), gResolved=buf(24 if sh else 16, CAP), gOut=buf(16, N)
        )
        for f in range(4):
            v = dict(b, gCapacity=CAP, gFrame=f)
            if resp and f:
                dev_enc = dev.create_command_encoder()
                dev_enc.clear_buffer(b["gAccum"])
                dev.submit_command_buffer(dev_enc.finish())
            k["update_main"].dispatch([N, 1, 1], vars=v)
            k["resolve_main"].dispatch([CAP, 1, 1], vars=v)
        k["query_main"].dispatch([N, 1, 1], vars=v)
        out = b["gOut"].to_numpy().view(np.float32).reshape(N, 4)
        print(
            f"{name}: found {out[:, 3].mean():.3f}  max|err| {np.abs(out[:, :3]).max():.4f}  mean|err| {np.abs(out[:, :3]).mean():.4f}"
        )
    except Exception as e:
        print(f"{name}: FAIL {type(e).__name__}: {str(e)[:700]}")
        if "-v" in sys.argv:
            raise
