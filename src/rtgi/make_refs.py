"""python -m rtgi.make_refs scene[,scene] phase[,phase] [seconds]: writes references and prints their noise floor."""

import sys, numpy as np
from . import gpu, metrics as M
from .scene import SCENES
from .reference import reference


def block(x, b=4):
    h, w = x.shape[0] // b * b, x.shape[1] // b * b
    return x[:h, :w].reshape(h // b, b, w // b, b, -1).mean((1, 3))


if __name__ == "__main__":
    res = (1920, 1080)
    sec = float(sys.argv[3]) if len(sys.argv) > 3 else 20
    for s in sys.argv[1].split(","):
        sg = gpu.SceneGPU(SCENES[s]())
        for p in map(float, sys.argv[2].split(",")):
            r = reference(sg, res, p, sec)
            A, B, T = r["DA"] + r["IA"], r["DB"] + r["IB"], r["D"] + r["I"]
            print(
                f"{s} phase {p} tris {sg.tris} spp {int(r['spp'])}: mean {T.mean():.4f} indirect share {r['I'].mean() / T.mean():.2f}; noise floor of the mean image: pixel {M.relmse(A, B) / 4:.2e} (indirect {M.relmse(r['IA'], r['IB']) / 4:.2e}), 4x4 blocks {M.relmse(block(A), block(B)) / 4:.2e}",
                flush=True,
            )
