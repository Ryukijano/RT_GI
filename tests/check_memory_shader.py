"""Task-4 parity check: memory.slang against the PyTorch memory renderer."""

import sys, json
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
import torch
from rtgi import gpu, fleet as F, fleet_arms as A, evalset

gpu.device(interop=True)  # must precede the first FleetGPU/device creation
from rtgi.memory_arm import TorchMemoryRenderer, FleetMemory

W, RES, T, PATHS, FRAMES = 256, (128, 96), 30, 1024, 3


def run():
    z = evalset.load(4242, T)
    fg = F.FleetGPU(W, RES).load(F.Fleet(W, 64, 4242))

    pt = TorchMemoryRenderer(fg, R / "outputs/model_memory_0.pt", paths_per_room=PATHS, forget=1.0, memory=True)
    out = None
    for _ in range(FRAMES):
        out = pt.step(T)
    pytorch = out["I"]

    sh = FleetMemory(
        fg,
        dict(
            render=dict(max_bounce=48, rr_start=5),
            memory=dict(model=R / "outputs/model_memory_0.pt", paths=PATHS, forget=1.0, memory=True, seed=100),
        ),
    )
    A.run(sh, [T] * FRAMES)
    _, shader_np = sh.image()
    shader = torch.from_numpy(shader_np).cuda()

    mask = torch.from_numpy(z["mask"]).cuda()
    eps = 0.01 * pytorch[mask].mean()
    rel = (shader - pytorch).abs() / (pytorch.abs() + eps)
    err_pt = evalset.rel(pytorch, z["I"], z["mask"])
    err_sh = evalset.rel(shader, z["I"], z["mask"])
    side = torch.from_numpy(fg.f.side).cuda().view(W, 1, 1).expand(W, RES[1], RES[0])
    mirrored = mask & (side < 0)
    unmirrored = mask & (side > 0)
    result = dict(
        paths_per_room_per_frame=PATHS,
        frames=FRAMES,
        mean_relative_difference=float(rel[mask].mean()),
        mirrored_mean_relative_difference=float(rel[mirrored].mean()),
        unmirrored_mean_relative_difference=float(rel[unmirrored].mean()),
        pytorch_error=err_pt,
        shader_error=err_sh,
        shader_error_change=abs(err_sh - err_pt) / err_pt,
        mirrored_rooms=int((fg.f.side < 0).sum()),
        epsilon_rule="mean(|shader-pytorch|/(pytorch+1% of mean pytorch))",
    )
    result["pass"] = (
        result["mean_relative_difference"] < 0.02
        and result["mirrored_mean_relative_difference"] < 0.02
        and result["shader_error_change"] < 0.05
    )
    print(json.dumps(result, indent=2), flush=True)
    with open(R / "outputs/check_memory_shader.json", "w") as f:
        json.dump(result, f, indent=2)
    if not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    run()
