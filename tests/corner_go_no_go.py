"""Is a person behind the corner visible in bounced light? Compares patch means with and without the person."""

import sys, numpy as np
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from PIL import Image
from rtgi import gpu, arms, metrics as M
from rtgi.scene import blind_corner, pose

res = (320, 240)
BX = 20
rng = np.random.default_rng(0)


def camera(
    x, k, rng
):  # auto-exposed 8-bit robot camera: 9000 e- full well, 3 e- read noise, 10 % of images' mean at 18 % grey
    e = np.clip(x * k, 0, 1) * 9000
    e = rng.poisson(e) + rng.normal(0, 3, e.shape)
    v = np.clip(e / 9000, 0, 1)
    return np.round(255 * np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)) / 255


blk = lambda x: x.reshape(res[1] // BX, BX, res[0] // BX, BX, -1).mean((1, 3, 4))
spp = 8192
rows = []
for hidden, near in (("up", 0.0), ("up", 0.3), ("up", 1.0), ("down", 0.3)):
    sg = gpu.SceneGPU(blind_corner(hidden=hidden, near_light=near))
    a = arms.make(sg, res, dict(arm="none", render=dict(max_bounce=48, rr_start=6)))
    D0, I0 = a.probe(0, spp, batch=64, poses=dict(person=None))
    D0b, I0b = a.probe(0, spp, batch=64, seed_off=77, poses=dict(person=None))
    k = 0.18 / (D0 + I0).mean()
    cam = [blk(camera(D0 + I0, k, rng)) for _ in range(24)]
    sd = np.std(cam, 0)
    base = np.mean(cam, 0)
    mc = np.abs(blk(I0) / blk(I0b) - 1)
    print(
        f"hidden lamp {hidden}, near lamp x{near}: indirect share {I0.mean() / (D0 + I0).mean():.2f}, Monte Carlo noise of a 20x20 patch {np.median(mc):.2%}",
        flush=True,
    )
    for dist in (0.5, 1, 2, 3):
        D, I = a.probe(0, spp, batch=64, poses=dict(person=pose(1 + dist, 0, -1.0, -np.pi / 2)))
        seen = np.abs(D - D0).max(-1) > 0
        dt, di = blk(D + I) / blk(D0 + I0) - 1, (blk(I) - blk(I0)) / blk(D0 + I0)
        dd = (blk(D) - blk(D0)) / blk(D0 + I0)
        snr = np.abs(np.mean([blk(camera(D + I, k, rng)) for _ in range(24)], 0) - base) / np.maximum(sd, 1e-4)
        j = np.unravel_index(np.argmax(snr), snr.shape)
        print(
            f"   person {dist} m behind the corner: best patch row {j[0]} col {j[1]}: total change {dt[j]:+.1%} (bounced light {di[j]:+.1%}, direct {dd[j]:+.1%}), {snr[j]:.0f}x camera noise of one frame; patches above 5x: {(snr > 5).mean():.0%}",
            flush=True,
        )
        if near == 0.3:
            rows.append(
                np.concatenate(
                    [
                        np.clip((D0 + I0) * k * 1.6, 0, 1) ** (1 / 2.2),
                        np.clip(D * k * 1.6, 0, 1) ** (1 / 2.2),
                        np.clip(
                            0.5 + 5 * np.repeat(((D + I) / (D0 + I0 + 1e-6) - 1).mean(-1, keepdims=True), 3, -1), 0, 1
                        ),
                    ],
                    1,
                )
            )
Image.fromarray((np.concatenate(rows, 0) * 255).astype(np.uint8)).save(R / "outputs/corner_go_no_go.png")
