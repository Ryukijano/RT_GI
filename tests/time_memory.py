"""Task-5 renderer timing: Vulkan passes, PyTorch sections, wall clock and synchronisation overhead."""

import sys, os, json, time, gc, subprocess
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
import numpy as np
from rtgi import gpu, fleet as F, fleet_arms as A

gpu.device(interop=True)
from rtgi.memory_arm import FleetMemory

W, RES, T, WARM, TIMED = 256, (128, 96), 30, 30, 60


def other_gpu_processes():
    p = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], capture_output=True, text=True
    )
    me = str(os.getpid())
    return [x.strip() for x in p.stdout.splitlines() if x.strip() and x.split(",", 1)[0].strip() != me]


def make_arm(fg, kind):
    if kind == "state":
        mc = dict(model=R / "outputs/model_state_0.pt", memory=False)
    else:
        paths = int(kind.split("_")[1])
        mc = dict(model=R / "outputs/model_memory_0.pt", paths=paths, memory=True, shader_phi=True)
    return FleetMemory(fg, dict(render=dict(max_bounce=48, rr_start=5), memory=mc))


def time_one(fg, kind):
    arm = make_arm(fg, kind)
    A.run(arm, [T] * WARM)  # warm up kernels, cublas handles, caches and command paths
    before = other_gpu_processes()
    t0 = time.perf_counter()
    ms = A.run(arm, [T] * TIMED)
    wall_ms = (time.perf_counter() - t0) * 1000 / TIMED
    after = other_gpu_processes()
    vulkan = {}
    for k, v in ms.items():
        med = float(np.nanmedian(v))
        if not np.isnan(med):
            vulkan[k] = med
    cts = arm.cuda_times[-TIMED:]
    cuda = {k: float(np.median([x[k] for x in cts])) for k in cts[0]}
    hts = arm.host_times[-TIMED:]
    host = {k: float(np.median([x[k] for x in hts])) for k in hts[0]}
    gpu_sum = sum(vulkan.values()) + sum(cuda.values())
    missing = wall_ms - gpu_sum
    out = dict(
        wall_ms_per_frame=wall_ms,
        wall_fps=1000 / wall_ms,
        vulkan_ms=vulkan,
        pytorch_cuda_ms=cuda,
        host_sections_ms=host,
        measured_gpu_sum_ms=gpu_sum,
        unmeasured_host_sync_ms=missing,
        measured_over_wall=gpu_sum / wall_ms,
        accounting_within_15pct=0.85 <= gpu_sum / wall_ms <= 1.15,
        gpu_before=before,
        gpu_after=after,
        gpu_exclusive=not before and not after,
    )
    del arm
    gc.collect()
    return out


def main():
    fg = F.FleetGPU(W, RES).load(F.Fleet(W, 64, 4242))
    result = dict(warmup_frames=WARM, timed_frames=TIMED, frame=T, runs={})
    for kind in ("memory_1024", "memory_6144", "state"):
        result["runs"][kind] = time_one(fg, kind)
        print(kind, json.dumps(result["runs"][kind], indent=2), flush=True)
    result["pass"] = all(x["gpu_exclusive"] for x in result["runs"].values())
    with open(R / "outputs/time_memory.json", "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"pass": result["pass"]}, indent=2), flush=True)
    if not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
