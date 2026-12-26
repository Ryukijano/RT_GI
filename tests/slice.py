"""First vertical slice: one scene, static light, all arms at several sample counts."""

import sys, json, time, numpy as np
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from rtgi import gpu, arms, bench as B
from rtgi.scene import SCENES

name = sys.argv[1]
extra = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
sg = gpu.SceneGPU(SCENES[name]())
refs = B.Refs(sg)
r = refs(0.2)
cfgs = [
    dict(name="none", arm="none"),
    dict(name="sharc-default", arm="sharc"),
    dict(name="neural", arm="neural", neural=extra),
]
cal = B.calibrate(cfgs, sg, (2, 4, 8, 16))
print(f"{name}: reference mean {r['T'].mean():.4f}, floor {r['floor']:.1e}, block floor {r['bfloor']:.1e}")
for c in cfgs:
    k = cal[c["name"]]
    a = arms.make(sg, B.RES, c)
    arms.run(a, 300, lambda f: 0.2)
    s = B.score_raw(a, r)
    q = B.score_cache(a, r, 0.2) if c["arm"] != "none" else {}
    print(
        f"{c['name']:14s} upkeep {k['upkeep']:.2f} ms { ({x: round(y, 2) for x, y in k['spans'].items()}) } render {k['a']:.2f} + {k['b']:.2f}/spp | spp at budget {k['spp']} | 1spp raw {s['raw']:.3f} indirect {s['raw_i']:.3f} bias {s['bias']:+.4f} | cache error {q.get('cache', float('nan')):.2e} indirect {q.get('cache_i', float('nan')):.2e}",
        flush=True,
    )
print(B.gpu_state())
