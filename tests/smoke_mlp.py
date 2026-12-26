"""fp16 cooperative-vector MLP: forward + backward against float64 NumPy, plus raw throughput."""

import numpy as np, slangpy as spy, time
from pathlib import Path

R = Path(__file__).resolve().parents[1]
dev = spy.Device(type=spy.DeviceType.vulkan)
LAY = spy.CoopVecMatrixLayout
F16, F32 = spy.DataType.float16, spy.DataType.float32
U = spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource
rng = np.random.default_rng(0)


def layout(IN, W, H, OUT, et, lay):
    dims = [(W, IN)] + [(W, W)] * (H - 1) + [(OUT, W)]
    off, descs, o = [], [], 0
    esz = 2 if et == F16 else 4
    for r, c in dims:
        d = dev.create_coop_vec_matrix_desc(r, c, lay, et, o)
        descs.append(d)
        off.append(o)
        o = (o + dev.get_coop_vec_matrix_size(r, c, lay, et) + 63) // 64 * 64
        off.append(o)
        o = (o + r * esz + 63) // 64 * 64
    return dims, off, descs, o


def run(IN, W, H, OUT, gt, N=16384):
    dims, off, descs, size = layout(IN, W, H, OUT, F16, LAY.training_optimal)
    _, goff, gdescs, gsize = layout(IN, W, H, OUT, gt, LAY.training_optimal)
    Ws = [(rng.normal(size=d) * np.sqrt(2 / d[1])).astype(np.float16) for d in dims]
    bs = [(rng.normal(size=d[0]) * 0.1).astype(np.float16) for d in dims]
    blob = bytearray(size)
    for i, (r, c) in enumerate(dims):
        src = Ws[i].tobytes()
        sd = dev.create_coop_vec_matrix_desc(r, c, LAY.row_major, F16, 0, c * 2)
        dev.convert_coop_vec_matrices(blob, [descs[i]], src, [sd])
        blob[off[2 * i + 1] : off[2 * i + 1] + r * 2] = bs[i].tobytes()
    defs = dict(
        NN_IN=IN,
        NN_W=W,
        NN_H=H,
        NN_OUT=OUT,
        NN_OFFSETS=",".join(map(str, off)),
        NN_GRAD_OFFSETS=",".join(map(str, goff)),
        NN_GRAD_TYPE="CoopVecComponentType::Float16" if gt == F16 else "CoopVecComponentType::Float32",
    )
    ses = dev.create_slang_session(
        compiler_options=spy.SlangCompilerOptions(
            {"include_paths": [R / "shaders", R / "tests"], "defines": {k: str(v) for k, v in defs.items()}}
        )
    )
    mod = ses.load_module("smoke_mlp.slang")
    k = {e: dev.create_compute_kernel(ses.link_program([mod], [mod.entry_point(e)])) for e in ("main", "infer")}
    X = rng.uniform(-1, 1, (N, IN)).astype(np.float16)
    g = (rng.normal(size=(N, OUT)) * 0.3 + 0.2).astype(np.float16)
    B = lambda a: dev.create_buffer(size=a.nbytes, struct_size=a.itemsize, usage=U, data=a)
    b = dict(
        gW=B(np.frombuffer(blob, np.uint8)),
        gG=B(np.zeros(gsize, np.uint8)),
        gX=B(X.ravel()),
        gGOut=B(g.ravel()),
        gY=B(np.zeros(N * OUT, np.float32)),
        gGX=B(np.zeros(N * IN, np.float32)),
    )
    k["main"].dispatch([N, 1, 1], vars=b)
    # float64 reference
    a, pres, acts = X.astype(np.float64), [], [X.astype(np.float64)]
    for i in range(H + 1):
        p = a @ Ws[i].astype(np.float64).T + bs[i]
        pres.append(p)
        a = np.where(p > 0, p, 0.01 * p) if i < H else p
        acts.append(a)
    gg = g.astype(np.float64)
    refs = []
    for i in range(H, -1, -1):
        if i < H:
            gg = gg * np.where(pres[i] > 0, 1, 0.01)
        refs.insert(0, (gg.T @ acts[i], gg.sum(0)))
        gg = gg @ Ws[i].astype(np.float64)
    y = b["gY"].to_numpy().view(np.float32).reshape(N, OUT)
    gx = b["gGX"].to_numpy().view(np.float32).reshape(N, IN)
    raw = b["gG"].to_numpy().tobytes()
    nt = np.float16 if gt == F16 else np.float32
    esz = nt().itemsize
    errs = []
    for i, (r, c) in enumerate(dims):
        out = bytearray(r * c * esz)
        dev.convert_coop_vec_matrices(
            out, [dev.create_coop_vec_matrix_desc(r, c, LAY.row_major, gt, 0, c * esz)], raw, [gdescs[i]]
        )
        G = np.frombuffer(out, nt).reshape(r, c).astype(np.float64)
        gb = np.frombuffer(raw, nt, r, goff[2 * i + 1]).astype(np.float64)
        rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
        errs.append(f"{rel(G, refs[i][0]):.1e}/{rel(gb, refs[i][1]):.1e}")
    print(
        f"IN{IN} W{W} H{H} grad={'f16' if gt == F16 else 'f32'}: forward rel err {np.linalg.norm(y - pres[-1]) / np.linalg.norm(pres[-1]):.1e}, input-grad rel err {np.linalg.norm(gx - gg) / np.linalg.norm(gg):.1e}, param-grad rel err (matrix/bias per layer) {errs}"
    )
    # throughput
    q = dev.create_query_pool(type=spy.QueryType.timestamp, count=2)
    M = 1920 * 1080
    for rep in range(30):
        k["infer"].dispatch([M, 1, 1], vars=b)
    ts = []
    for rep in range(15):
        k["infer"].dispatch([M, 1, 1], vars=b, query_pool=q, query_index_before=0, query_index_after=1)
        dev.wait()
        t = q.get_timestamp_results(0, 2)
        ts.append((t[1] - t[0]) * 1e3)
    tr = []
    for rep in range(15):
        k["main"].dispatch([N, 1, 1], vars=b, query_pool=q, query_index_before=0, query_index_after=1)
        dev.wait()
        t = q.get_timestamp_results(0, 2)
        tr.append((t[1] - t[0]) * 1e3)
    print(
        f"      inference for 1920x1080 queries {np.median(ts):.3f} ms; forward+backward for {N} samples {np.median(tr):.3f} ms"
    )


import sys

if len(sys.argv) > 1:
    for c in sys.argv[1:]:
        run(*map(int, c.split(",")), 3, F16)
    raise SystemExit
for gt in (F16,):  # float32 accumulation returns garbage on GB10 / driver 580.173, so fp16 only
    run(64, 64, 2, 3, gt)
for W, H in ((32, 2), (32, 3)):
    run(32, W, H, 3, F16)
