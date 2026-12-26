"""Shared evaluation sets for the fleet experiments.

A set contains converged direct light ``D``, converged bounced light ``I``, a noisier repeat ``I2`` for the reference noise floor, and the pixel mask of visible surfaces.
"""

from pathlib import Path
import numpy as np
import torch
import slangpy as spy

from . import gpu, fleet as F, fleet_arms as A

ROOT = Path(__file__).resolve().parents[2]
W, X, Y = 256, 128, 96


def path(seed, frame=30):
    return ROOT / "outputs" / f"eval_{seed}_f{frame}.npz"


def _pixel_mask(fg, frame):
    """Visible-surface mask from one grid ordered records pass, one record per pixel."""
    kern = gpu.kernels("records.slang", ["make_records"], dict(NV=1, SCENE_TEXTURES=0, TEX_LOD=0, NO_NEE=0))[
        "make_records"
    ]
    n = fg.W * X * Y
    d = gpu.device()
    b = d.create_buffer(size=n * 96, struct_size=96, usage=gpu.U | spy.BufferUsage.shared)
    v = b.to_torch(spy.DataType.float32).view(n, 24)
    enc = d.create_command_encoder()
    fg.upload(enc, frame)
    fg.build(enc)
    enc.global_barrier()
    kern.dispatch(
        spy.uint3(X * Y, fg.W, 1),
        vars={**fg.vars(), "gFrame": 1, "gSeed": 1, "gR": X * Y, "gMaxB": 32, "gGrid": 1, "gRec": b},
        command_encoder=enc,
    )
    d.submit_command_buffer(enc.finish())
    d.wait()
    return (v[:, 15] > 0).view(fg.W, Y, X).cpu().numpy()


def make(seed, frame=30, spp=4096, noise_spp=1024):
    """Create ``outputs/eval_<seed>_f<frame>.npz`` and return its path.

    Seed 4242 frame 30 reuses the already rendered development reference in ``fleet_test_b.npz``; only its mask is generated here.
    ``spp`` is the reference sample count and ``noise_spp`` the independent repeat count; the defaults are the fixed Task-1 values.
    """
    out = path(seed, frame)
    if out.exists():
        z = np.load(out)
        have = int(z["reference_spp"]) if "reference_spp" in z.files else 4096
        have_noise = int(z["noise_repeat_spp"]) if "noise_repeat_spp" in z.files else 1024
        if have != int(spp) or have_noise != int(noise_spp):
            raise RuntimeError(
                f"{out} already exists with reference_spp={have}, noise_spp={have_noise}, requested {spp}/{noise_spp}"
            )
        return out
    gpu.device(interop=True)  # must happen before the first device creation in this process
    fg = F.FleetGPU(W, (X, Y)).load(F.Fleet(W, 64, seed))
    old = ROOT / "outputs" / "fleet_test_b.npz"
    if seed == 4242 and frame == 30 and old.exists() and int(spp) == 4096 and int(noise_spp) == 1024:
        z = np.load(old)
        D, I, I2 = z["D"].copy(), z["I"].copy(), z["I2"].copy()
    else:
        a = A.FleetPT(fg, dict(render=dict(max_bounce=48, rr_start=5)))
        A.run(a, [frame])
        D, I = a.probe(int(spp))
        I2 = a.probe(int(noise_spp), seed_off=55)[1]
    mask = _pixel_mask(fg, frame)
    np.savez(
        out, D=D, I=I, I2=I2, mask=mask, reference_spp=np.array(int(spp)), noise_repeat_spp=np.array(int(noise_spp))
    )
    return out


def load(seed, frame=30):
    p = path(seed, frame)
    if not p.exists():
        raise FileNotFoundError(p)
    z = np.load(p)
    return {k: z[k] for k in z.files}


def rel(x, ref, mask):
    """Trimmed relative MSE of bounced light, copied from tests/proto_room.py.

    Epsilon is one percent of the room mean of the reference; the error is the per-pixel mean over RGB; the worst 0.1% of valid pixels is dropped.
    """
    if not torch.is_tensor(x):
        x = torch.as_tensor(x)
    if not torch.is_tensor(ref):
        ref = torch.as_tensor(ref)
    if not torch.is_tensor(mask):
        mask = torch.as_tensor(mask)
    dev = x.device
    ref = ref.to(dev)
    mask = mask.to(dev).bool()
    if mask.ndim == 3:
        nw, ny, nx = mask.shape
    elif ref.ndim == 4:
        nw, ny, nx = ref.shape[:3]
        mask = mask.view(nw, ny, nx)
    else:
        raise ValueError("mask must be shaped (W,Y,X) or ref must be shaped (W,Y,X,3)")
    xf = x.reshape(-1, 3)
    rf = ref.reshape(-1, 3)
    ok = mask.reshape(-1)
    if xf.shape[0] != nw * ny * nx or rf.shape[0] != nw * ny * nx:
        raise ValueError("x/ref do not match mask shape")
    w = torch.arange(nw, device=dev).repeat_interleave(ny * nx)
    e = 0.01 * rf.view(nw, -1).mean(1)[w][:, None]
    q = ((xf - rf) ** 2 / (rf**2 + e**2)).mean(1)[ok]
    return q.sort()[0][: int(len(q) * 0.999)].mean().item()
