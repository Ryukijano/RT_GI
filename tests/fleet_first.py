import sys, time, numpy as np
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from PIL import Image
from rtgi import fleet as F, fleet_arms as A

W, res = 256, (128, 96)
t0 = time.time()
f = F.Fleet(W, 64, 1)
t1 = time.time()
fg = F.FleetGPU(W, res).load(f)
print(
    f"build {t1 - t0:.2f}s, pack {time.time() - t1:.2f}s, state size {fg.ns}, kinds {np.bincount(f.kind, minlength=5)}"
)
expo = lambda x: 0.18 / x.reshape(W, -1).mean(1)[:, None, None, None]
tm = lambda x: (np.clip(x, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
sheet = lambda x, n=8: tm(x[: n * n].reshape(n, n, res[1], res[0], 3).swapaxes(1, 2).reshape(n * res[1], n * res[0], 3))
arms = [
    A.FleetPT(fg, dict(name="direct only", render=dict(mode=2))),
    A.FleetPT(fg, dict(name="path traced 1 spp")),
    A.FleetSharc(fg, dict(name="sharc gather", sharc=dict(mode=0))),
    A.FleetSharc(fg, dict(name="sharc primary", sharc=dict(mode=1))),
]
out = {}
for a in arms:
    ms = A.run(a, range(0, 40))
    D, I = a.image()
    out[a.name] = D + I
    s = {k: round(float(np.nanmedian(v[10:])), 2) for k, v in ms.items()}
    print(
        f"{a.name:20s} ms {s} total {sum(s.values()):.2f} -> {W / sum(s.values()) * 1e3:,.0f} camera frames/s; mean D {D.mean():.4f} I {I.mean():.4f} nan {np.isnan(D + I).sum()} {a.stats() if hasattr(a, 'stats') else ''}",
        flush=True,
    )
r = A.FleetPT(fg, dict(render=dict(max_bounce=48, rr_start=5)))
D, I = r.probe(1024)
T = D + I
print(f"reference mean D {D.mean():.4f} I {I.mean():.4f}; person visible in {(arms[1].seen_np() > 0).sum()} worlds")
e = expo(T)
Image.fromarray(np.concatenate([sheet(T * e), sheet(out["direct only"] * e)], 1)).save(R / "outputs/fleet_sheet.png")
Image.fromarray(
    np.concatenate(
        [sheet(x * e, 4) for x in (T, out["path traced 1 spp"], out["sharc gather"], out["sharc primary"])], 1
    )
).save(R / "outputs/fleet_arms.png")
