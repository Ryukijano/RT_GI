import sys, time, numpy as np
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from PIL import Image
from rtgi import gpu, arms
from rtgi.scene import SCENES

res = (1280, 720)
names = sys.argv[1].split(",") if len(sys.argv) > 1 else ["diffuse_room"]
kinds = sys.argv[2].split(",") if len(sys.argv) > 2 else ["none", "sharc"]
tm = lambda x: (np.clip(x / (1 + x), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
for n in names:
    sg = gpu.SceneGPU(SCENES[n]())
    row = []
    for kind in kinds:
        t0 = time.time()
        a = arms.make(sg, res, dict(arm=kind))
        t = arms.run(a, 120)
        D, I = a.image()
        s = {k: round(float(np.nanmedian(v[60:])), 3) for k, v in t.items()}
        print(
            f"{n} {kind} tris {sg.tris} ms {s} total {sum(s.values()):.2f} mean D {D.mean():.4f} I {I.mean():.4f} nan {np.isnan(D + I).any()} {a.stats()} wall {time.time() - t0:.1f}s",
            flush=True,
        )
        P = a.probe(0.0, 128)
        print(f"   probe mean D {P[0].mean():.4f} I {P[1].mean():.4f}")
        row.append(np.concatenate([tm(D + I), tm(P[0] + P[1])], 0))
    Image.fromarray(np.concatenate(row, 1)).resize((640 * len(kinds), 720)).save(R / f"outputs/first_{n}.png")
