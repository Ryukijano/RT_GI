"""SHaRC's own responsive-lighting mode, with every light marked as responsive, on the same light switch."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
from headroom import POSES, reference
from rtgi import living_room, metrics
from rtgi.gpu import SceneGPU
from rtgi.viewer import Viewer

scene = SceneGPU(living_room.build())
# Rendered here, not loaded: outputs/room_truth.npz can be older than the scene (docs/RESPONSIVE.md).
truth = {phase: reference(scene, phase, 1536).astype(np.float32) for phase in (0, 1)}
for frames in (4, 1):
    for resampling in (1, 0):
        config = dict(arm="sharc", sharc=dict(responsive=1, responsive_frames=frames, resampling=resampling, prop_depth=3 if resampling else 4))
        for start, end in ((0, 1), (1, 0)):
            view = Viewer(scene, config)
            for _ in range(60):
                image = view.frame(start, POSES)
            line = [f"responsive {frames} frames, resampling {resampling}, {start}->{end}: settled {metrics.relmse(image, truth[start]):.4f}"]
            for i in range(65):
                image = view.frame(end, POSES)
                if i in (1, 4, 8, 16, 32, 64):
                    line.append(f"f{i} {metrics.relmse(image, truth[end]):.4f}")
            line.append(f"{sum(np.median([m[k] for m in view.ms[20:]]) for k in view.ms[-1]):.2f} ms")
            view.reconstruct.close()
            print(*line, flush=True)
