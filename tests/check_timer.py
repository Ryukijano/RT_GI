import sys, time, numpy as np
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from rtgi import gpu, arms
from rtgi.scene import SCENES

sg = gpu.SceneGPU(SCENES["diffuse_room"]())
res = (1920, 1080)
for spp in (1, 16, 64):
    a = arms.make(sg, res, dict(arm="none", render=dict(spp=spp)))
    arms.run(a, 10)
    n = 40
    t0 = time.perf_counter()
    t = arms.run(a, n)
    w = time.perf_counter() - t0
    print(
        f"spp {spp}: timestamps sum {np.nansum(t['render']):.1f} ms, wall {w * 1e3:.1f} ms for {n} frames; per frame {np.nanmedian(t['render']):.3f} ms; bounces/path {a._np(a.out['gOutI'])[..., 3].mean():.2f}"
    )
