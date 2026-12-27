"""Pipeline correctness checks for the lamp-memory renderer.

Every check fails loudly on the failure modes that used to pass silently: black frames, flat images,
NaN/Inf pixels, an empty cache, bounced light that is not there, a reconstruction that returns its input,
and a light switch the cache does not feel. The last check is the core regression: after a light switch,
one memory per lamp must beat plain SHaRC at equal settings.

One process, quarter resolution, a few minutes. Exit code 1 if anything fails.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
from rtgi import arms, kitchen, living_room, metrics  # noqa: E402
from rtgi.assets import spot  # noqa: E402
from rtgi.gpu import SceneGPU, buf, device  # noqa: E402
from rtgi.viewer import Viewer, halton  # noqa: E402

RENDER, OUTPUT = (480, 270), (960, 540)
FAILURES = []


def check(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name:42s} {detail}", flush=True)
    if not ok:
        FAILURES.append(name)


def finite_image(x):
    return bool(np.isfinite(x).all())


def stats(x):
    lum = x.mean(-1)
    return dict(mean=float(lum.mean()), std=float(lum.std()), black=float((lum < 1e-3).mean()))


def reference(scene, phase, samples, poses):
    """Converged image at OUTPUT resolution; same construction as tests/headroom.py, smaller."""
    arm = arms.make(scene, OUTPUT, dict(arm="none", render=dict(max_bounce=48, rr_start=5)))
    kernel, count = arm._render_kernel(False, True), OUTPUT[0] * OUTPUT[1]
    out = {k: buf(np.zeros((count, 4), np.float32), 16) for k in ("gOutD", "gOutI")}
    variables, camera = scene.vars(phase, scene.tlas(poses)), arm.cam(None)
    for i in range(samples // 8):
        arm.jitter = (halton(i + 1, 2) - 0.5, halton(i + 1, 3) - 0.5)
        encoder = device().create_command_encoder()
        arm.render(encoder, variables, camera, i, 8, out, kernel, seed_off=77)
        device().submit_command_buffer(encoder.finish())
    device().wait()
    direct, indirect = arm._np(out["gOutD"]), arm._np(out["gOutI"])
    return (direct[..., :3] + indirect[..., :3]) / direct[..., 3:4]


def main():
    print(f"pipeline checks at {RENDER[0]}x{RENDER[1]} -> {OUTPUT[0]}x{OUTPUT[1]}", flush=True)

    # 1. scene and assets: the room is there, the lights have nominal strengths, Spot actually walks
    scene = SceneGPU(living_room.build())
    lights = living_room.lights(0.0)
    poses_a = living_room.spot_poses(0.0)
    poses_b = living_room.spot_poses(2.0)
    moved = any(not np.allclose(poses_a[k], poses_b[k]) for k in poses_a) if poses_a else False
    check("scene/assets load", scene.tris > 100_000, f"tris {scene.tris}")
    check("lights have nominal strengths", len(lights) == 3 and all(l["nominal"] > 0 for l in lights),
          f"{len(lights)} lights, nominals {[l['nominal'] for l in lights]}")
    check("spot walk animates", bool(poses_a) and moved, f"{len(poses_a)} posed bodies")

    poses = spot.poses((-2.0 + 0.55 * 3.6, living_room.FLOOR, 5.75), 0.0, 0.55 * 3.6)

    # 2-5. SHaRC viewer: warm up in daylight
    view = Viewer(scene, dict(arm="sharc", render=dict(spp=1)), render=RENDER, output=OUTPUT)
    for _ in range(24):
        image = view.frame(0.0, poses)
    s = stats(image)
    check("render finite", finite_image(image), f"shape {image.shape}")
    check("render not black or flat", 0.02 < s["mean"] < 20.0 and s["std"] > 0.01,
          f"mean {s['mean']:.3f} std {s['std']:.3f} black {s['black']:.3f}")

    direct0, indirect0 = view.arm.image()
    di, ii = direct0[..., :3].mean(), indirect0[..., :3].mean()
    check("bounced light present", ii > 0.02 * di and ii > 1e-4, f"indirect/direct {ii / max(di, 1e-9):.3f}")

    st = view.arm.stats()
    check("cache populated", st["entries"] > 20_000, f"entries {st['entries']} occupancy {st['occupancy']:.3f}")

    day_mean = stats(image)["mean"]
    for _ in range(24):
        evening = view.frame(1.0, poses)
    direct, indirect = view.arm.image()
    es = stats(evening)
    check("light switch changes image", finite_image(evening) and es["mean"] < 0.8 * day_mean,
          f"day {day_mean:.3f} -> evening {es['mean']:.3f}")
    view.reconstruct.close()

    # 6. reconstruction is not a passthrough: it must differ from a naive upscale of the raw input
    raw = np.kron((direct + indirect)[..., :3], np.ones((2, 2, 1), np.float32))
    if raw.shape != evening.shape:
        raw = raw[: evening.shape[0], : evening.shape[1]]
    diff = float(np.abs(raw / raw.mean() - evening / evening.mean()).mean())
    check("ray reconstruction active", diff > 0.005, f"mean |RR - upscale| relative {diff:.4f}")

    # 7. no-cache arm also produces a real image
    view_none = Viewer(scene, dict(arm="none", render=dict(spp=1)), render=RENDER, output=OUTPUT)
    for _ in range(4):
        img_none = view_none.frame(0.0, poses)
    ns = stats(img_none)
    check("no-cache arm finite and non-black", finite_image(img_none) and 0.02 < ns["mean"] < 20.0 and ns["std"] > 0.01,
          f"mean {ns['mean']:.3f} std {ns['std']:.3f}")
    view_none.reconstruct.close()

    # 8. core regression: after the sun goes, one memory per lamp beats plain SHaRC at equal settings
    print("core regression: warming both arms, then switching the sun off", flush=True)
    truth = reference(scene, 1.0, 512, poses)
    errors = {}
    for name, config in (
        ("plain sharc", dict(arm="sharc", render=dict(spp=1))),
        ("one memory per lamp", dict(arm="sharc", render=dict(spp=1), sharc=dict(light_groups=4))),
    ):
        v = Viewer(scene, config, render=RENDER, output=OUTPUT)
        for _ in range(40):
            v.frame(0.0, poses)
        errs = {}
        for i in range(17):
            img = v.frame(1.0, poses)
            if i in (8, 16):
                errs[i] = metrics.relmse(img, truth)
        errors[name] = errs
        v.reconstruct.close()
        print(f"  {name}: f8 {errs[8]:.4f} f16 {errs[16]:.4f}", flush=True)
    ratio = errors["one memory per lamp"][8] / max(errors["plain sharc"][8], 1e-9)
    check("memory beats plain sharc after switch (f8)",
          errors["one memory per lamp"][8] < 0.5 * errors["plain sharc"][8],
          f"ours {errors['one memory per lamp'][8]:.4f} vs plain {errors['plain sharc'][8]:.4f} (ratio {ratio:.3f})")
    check("memory accurate after switch (f16)",
          errors["one memory per lamp"][16] < 0.5 * errors["plain sharc"][16],
          f"ours {errors['one memory per lamp'][16]:.4f} vs plain {errors['plain sharc'][16]:.4f}")

    # 9. kitchen builds and renders a real frame
    kscene = SceneGPU(kitchen.build())
    kv = Viewer(kscene, dict(arm="sharc", render=dict(spp=1)), render=RENDER, output=OUTPUT)
    for _ in range(8):
        kimg = kv.frame(0.0, {})
    ks = stats(kimg)
    check("kitchen finite and non-black", finite_image(kimg) and 0.02 < ks["mean"] < 20.0 and ks["std"] > 0.01,
          f"tris {kscene.tris} mean {ks['mean']:.3f} std {ks['std']:.3f}")
    kv.reconstruct.close()

    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILURES:", *FAILURES, flush=True)
        return 1
    print("all pipeline checks passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
