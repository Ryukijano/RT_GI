"""Task-3 correctness check for the PyTorch memory renderer."""

import sys, json
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
import torch
from rtgi import gpu, fleet as F, evalset
from rtgi.memory_arm import TorchMemoryRenderer

W, RES, T = 256, (128, 96), 30
TASK1_MEMORY_32K = 0.0180
TASK1_MEMORY_MODEL_STATE_ONLY = 0.0280


def run():
    z = evalset.load(4242, T)
    gpu.device(interop=True)
    fg = F.FleetGPU(W, RES).load(F.Fleet(W, 64, 4242))
    m = TorchMemoryRenderer(fg, R / "outputs/model_memory_0.pt", paths_per_room=6144, forget=1.0, memory=True)
    out = None
    for _ in range(3):
        out = m.step(T)
    err_mem = evalset.rel(out["I"], z["I"], z["mask"])
    bright_mem = float(
        out["I"][torch.from_numpy(z["mask"]).cuda()].mean()
        / torch.from_numpy(z["I"]).cuda()[torch.from_numpy(z["mask"]).cuda()].mean()
    )
    del m

    s = TorchMemoryRenderer(fg, R / "outputs/model_memory_0.pt", paths_per_room=6144, forget=1.0, memory=False)
    off = s.step(T)
    err_off = evalset.rel(off["I"], z["I"], z["mask"])
    bright_off = float(
        off["I"][torch.from_numpy(z["mask"]).cuda()].mean()
        / torch.from_numpy(z["I"]).cuda()[torch.from_numpy(z["mask"]).cuda()].mean()
    )
    result = dict(
        memory_error=err_mem,
        memory_target=TASK1_MEMORY_32K,
        memory_rel_difference=abs(err_mem - TASK1_MEMORY_32K) / TASK1_MEMORY_32K,
        memory_brightness=bright_mem,
        context_off_error=err_off,
        context_off_target=TASK1_MEMORY_MODEL_STATE_ONLY,
        context_off_rel_difference=abs(err_off - TASK1_MEMORY_MODEL_STATE_ONLY) / TASK1_MEMORY_MODEL_STATE_ONLY,
        context_off_brightness=bright_off,
    )
    result["pass"] = result["memory_rel_difference"] <= 0.10 and result["context_off_rel_difference"] <= 0.03
    print(json.dumps(result, indent=2), flush=True)
    with open(R / "outputs/check_memory_arm.json", "w") as f:
        json.dump(result, f, indent=2)
    if not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    run()
