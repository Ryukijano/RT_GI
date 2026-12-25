"""Self-test of the DLSS Ray Reconstruction shim. Each mode stays under a minute.

    python test_dlssrr.py                quality on a noisy sequence for three motion settings, then GPU time
    python test_dlssrr.py --conventions  sign of each jitter and motion axis, matrix layout, upscaling

Quality: 32 frames with a static camera, then 32 frames of slow camera motion at 960x540, one noisy sample per
pixel, compared with a noise-free supersampled image of the same camera. Errors are
relMSE = mean((x - ref)^2 / (ref^2 + 0.01)) over the pixels that show geometry, averaged over the last 4 frames
of each part. Exit code 0 means every check passed. Images and numbers go to test_out/.
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

import test_scene as ts
from dlssrr import DlssRR, specular_albedo

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "test_out")
W, H = 960, 540
STATIC, MOVING, LAST = 32, 32, 4
results, failures = {}, []


def check(name, ok, detail):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: {detail}")
    if not ok:
        failures.append(name)


def rel_mse(image, ref, mask):
    return float(np.mean(((image - ref) ** 2 / (ref ** 2 + 0.01))[mask]))


def tonemap(x):
    return (np.clip(x / (1 + 0.6 * x), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)


def save(name, rows):
    os.makedirs(OUT, exist_ok=True)
    Image.fromarray(np.concatenate([np.concatenate([tonemap(i) for i in row], 1) for row in rows], 0)).save(
        os.path.join(OUT, name))


def render_sequence(cameras, seed):
    """Frames with all guides; seed None renders without noise."""
    def one(i):
        return ts.render_frame(cameras[i], cameras[max(i - 1, 0)], ts.jitter(i), None if seed is None else seed + i,
                               specular_albedo)
    with ThreadPoolExecutor(12) as pool:
        return list(pool.map(one, range(len(cameras))))


def run(rr, i, cam, f, *, motion=None, guide="hit_distance", jitter_sign=(1, 1), matrices=None):
    view, proj = matrices or (cam.view, cam.proj)
    sx, sy = ts.jitter(i)
    return rr.denoise(f["color"], f["diffuse_albedo"], f["specular_albedo"], f["normal"], f["roughness"], f["depth"],
                      f["motion"] if motion is None else motion, f[guide] if guide else None,
                      (jitter_sign[0] * sx, jitter_sign[1] * sy), view, proj, reset=i == 0)


def quality():
    cameras = [ts.Camera((-0.3 + 0.035 * s, 2.7, -4.4 + 0.012 * s), (0, 0.55, 2.0), W, H)
               for s in (max(0, i - STATIC + 1) for i in range(STATIC + MOVING))]
    frames = render_sequence(cameras, 1000)
    n = len(frames)
    static_ref = ts.reference(cameras[0])
    refs = {i: static_ref for i in range(STATIC - LAST, STATIC)}
    refs.update({i: ts.reference(cameras[i]) for i in range(n - LAST, n)})
    parts = {"static": range(STATIC - LAST, STATIC), "moving": range(n - LAST, n)}

    def error(images, part):
        return float(np.mean([rel_mse(images[i], refs[i], frames[i]["solid"]) for i in parts[part]]))

    noisy = {i: frames[i]["color"] for i in refs}
    before = {part: error(noisy, part) for part in parts}
    average = rel_mse(np.mean([f["color"] for f in frames[:STATIC]], 0), static_ref, frames[0]["solid"])
    speed = float(np.linalg.norm(frames[-1]["motion"][frames[-1]["solid"]], axis=-1).mean())
    print(f"noisy input: relMSE static {before['static']:.3f}, moving {before['moving']:.3f}; "
          f"plain mean of the {STATIC} static frames {average:.4f}; camera motion {speed:.2f} px per frame")
    results["quality"] = {"resolution": [W, H], "input_relmse": before, "mean_of_static_frames_relmse": average,
                          "motion_px_per_frame": speed}

    after, last = {}, {}
    for name, sign in (("previous - current", 1), ("current - previous", -1), ("zero", 0)):
        kept = {}
        with DlssRR(W, H) as rr:
            if sign == 1:
                results["capabilities"] = rr.capabilities()
            for i, f in enumerate(frames):
                image = run(rr, i, cameras[i], f, motion=sign * f["motion"])
                if i in refs:
                    kept[i] = image
        after[name] = {part: error(kept, part) for part in parts}
        last[name] = kept[n - 1]
        ratio = {part: float(np.mean([kept[i].mean() / refs[i].mean() for i in parts[part]])) for part in parts}
        results["quality"][name] = {"relmse": after[name], "mean_ratio": ratio}
        print(f"motion = {name:18s}: relMSE static {after[name]['static']:.4f}, moving {after[name]['moving']:.4f}, "
              f"mean out/ref {ratio['static']:.3f} / {ratio['moving']:.3f}")
        if sign == 1:
            finite = all(np.isfinite(image).all() for image in kept.values())
            check("finite output", finite, f"minimum {min(float(image.min()) for image in kept.values()):.4f}")
            for part in parts:
                check(f"{part} error drops at least 50 times", after[name][part] < before[part] / 50,
                      f"{before[part]:.3f} -> {after[name][part]:.4f}")
                check(f"{part} brightness kept within 3 %", abs(ratio[part] - 1) < 0.03, f"{ratio[part]:.3f}")
    good, bad, none = (after[k]["moving"] for k in ("previous - current", "current - previous", "zero"))
    check("motion = previous - current is the right sign", good < 0.7 * bad and good < 0.7 * none,
          f"moving relMSE {good:.4f} against {bad:.4f} (opposite) and {none:.4f} (zero)")
    save("quality.png", [[frames[-1]["color"], refs[n - 1]], [last["previous - current"], last["current - previous"]]])


def other_gpu_users():
    """Processes other than this one and the desktop that hold a GPU context (CUDA or graphics)."""
    listing = subprocess.run(["nvidia-smi", "pmon", "-c", "1"], capture_output=True, text=True).stdout
    rows = [line.split() for line in listing.splitlines() if line.strip() and not line.startswith("#")]
    return [int(r[1]) for r in rows if r[1].isdigit() and int(r[1]) != os.getpid()
            and r[-1] not in ("Xorg", "gnome-shell")]


def wait_for_idle_gpu(limit):
    """Waits until no other process uses the GPU. Never touches those processes."""
    end = time.time() + limit
    while other_gpu_users() and time.time() < end:
        time.sleep(0.5)
    return not other_gpu_users()


def timing():
    print("GPU time of the evaluation alone (CUDA events on the feature's stream), 100 frames after 50 warm-up frames")
    results["timing"] = []
    inputs = {}
    for w, h in ((960, 540), (1920, 1080)):
        cams = [ts.Camera((x, 2.7, -4.4), (0, 0.55, 2.0), w, h) for x in (-0.30, -0.26)]
        inputs[w] = cams[1], ts.render_frame(cams[1], cams[0], (0.1, -0.2), 7, specular_albedo)
    for (w, h), (ow, oh), preset in (((960, 540), (960, 540), "default"), ((960, 540), (960, 540), "D"),
                                     ((1920, 1080), (1920, 1080), "default"), ((1920, 1080), (1920, 1080), "D"),
                                     ((960, 540), (1920, 1080), "default")):
        cam, f = inputs[w]
        for attempt in range(2):
            alone = wait_for_idle_gpu(8)
            with DlssRR(w, h, ow, oh, preset=preset) as rr:
                samples = []
                for i in range(150):
                    rr.denoise(f["color"], f["diffuse_albedo"], f["specular_albedo"], f["normal"], f["roughness"],
                               f["depth"], f["motion"], f["hit_distance"], (0.1, -0.2), cam.view, cam.proj, reset=i == 0)
                    samples.append((rr.last_ms, rr.last_timing["sync_ms"]))
                vram = rr.vram_bytes() / 1e6
            alone = alone and not other_gpu_users()
            if alone:
                break
        event, sync = np.array(samples[50:]).T
        row = {"render": [w, h], "output": [ow, oh], "preset": preset, "median_ms": float(np.median(event)),
               "min_ms": float(event.min()), "p90_ms": float(np.percentile(event, 90)),
               "wall_median_ms": float(np.median(sync)), "vram_mb": vram, "gpu_was_free": alone}
        results["timing"].append(row)
        print(f"  {w}x{h} -> {ow}x{oh} preset {preset:7s}: median {row['median_ms']:.2f} ms, min {row['min_ms']:.2f}, "
              f"p90 {row['p90_ms']:.2f}, wall {row['wall_median_ms']:.2f}, {vram:.0f} MB"
              + ("" if alone else "  (another process used the GPU)"))
        check("event time agrees with wall time", abs(row["wall_median_ms"] - row["median_ms"]) < 0.3,
              f"{row['median_ms']:.2f} against {row['wall_median_ms']:.2f} ms")


def conventions():
    print("jitter sign: 64 noise-free jittered frames, static camera, last frame against the supersampled image")
    cam = ts.Camera((-0.3, 2.7, -4.4), (0, 0.55, 2.0), W, H)
    frames, ref = render_sequence([cam] * 64, None), ts.reference(cam)
    errors = {}
    for name, sign in (("sample offset", (1, 1)), ("x flipped", (-1, 1)), ("y flipped", (1, -1)),
                       ("both flipped", (-1, -1)), ("zero", (0, 0))):
        with DlssRR(W, H) as rr:
            for i, f in enumerate(frames):
                image = run(rr, i, cam, f, jitter_sign=sign)
        errors[name] = rel_mse(image, ref, frames[0]["solid"])
        print(f"  jitter = {name:14s}: relMSE {errors[name]:.5f}")
    results["jitter"] = errors
    check("jitter is the sample offset on both axes",
          errors["sample offset"] < 0.8 * min(v for k, v in errors.items() if k != "sample offset"), "see above")

    print("motion axes: noisy frames while the camera moves up")
    cameras = [ts.Camera((-0.3, 2.0 + 0.03 * i, -4.4), (0, 0.03 * i, 2.0), W, H) for i in range(32)]
    frames, refs = render_sequence(cameras, 7000), {i: ts.reference(cameras[i]) for i in (30, 31)}
    errors = {}
    for name, sign in (("x right, y down", (1, 1)), ("x flipped", (-1, 1)), ("y flipped", (1, -1))):
        with DlssRR(W, H) as rr:
            images = [run(rr, i, cameras[i], f, motion=f["motion"] * np.float32(sign)) for i, f in enumerate(frames)]
        errors[name] = float(np.mean([rel_mse(images[i], refs[i], frames[i]["solid"]) for i in refs]))
        print(f"  motion = {name:15s}: relMSE {errors[name]:.4f}")
    results["motion_axes"] = errors
    check("motion is x right, y down",
          errors["x right, y down"] < 0.9 * min(errors["x flipped"], errors["y flipped"]), "see above")

    print("matrices: error inside the planar mirror while the camera moves sideways")
    cameras = [ts.Camera((-1.6 + 0.10 * i, 2.7, -3.2), (0.10 * i - 1.3, 0.75, 2.4), W, H) for i in range(32)]
    frames, refs = render_sequence(cameras, 5000), {i: ts.reference(cameras[i]) for i in (30, 31)}
    flip = np.diag([1.0, 1.0, -1.0, 1.0])
    errors = {}
    for name, guide, matrices in (
            ("exact motion of the reflection", "mirror_motion", lambda c: (c.view, c.proj)),
            ("hit distance + matrices", "hit_distance", lambda c: (c.view, c.proj)),
            ("hit distance + matrices, camera along -z", "hit_distance", lambda c: (flip @ c.view, c.proj @ flip)),
            ("hit distance + transposed matrices", "hit_distance", lambda c: (c.view.T, c.proj.T)),
            ("no specular guide", None, lambda c: (c.view, c.proj))):
        with DlssRR(W, H) as rr:
            images = [run(rr, i, cameras[i], f, guide=guide, matrices=matrices(cameras[i])) for i, f in enumerate(frames)]
        errors[name] = float(np.mean([rel_mse(images[i], refs[i], frames[i]["mirror"]) for i in refs]))
        print(f"  {name:41s}: relMSE {errors[name]:.4f}")
    results["matrices"] = errors
    exact, wrapper = errors["exact motion of the reflection"], errors["hit distance + matrices"]
    check("hit distance with the matrices equals exact reflection motion", abs(wrapper - exact) < 0.15 * exact,
          f"{wrapper:.4f} against {exact:.4f}")
    check("a camera along -z gives the same result",
          abs(errors["hit distance + matrices, camera along -z"] - wrapper) < 1e-3 * wrapper, "see above")
    check("wrong or missing matrices are worse",
          min(errors["hit distance + transposed matrices"], errors["no specular guide"]) > 1.15 * wrapper, "see above")

    print("upscaling 960x540 -> 1920x1080: 32 noisy frames, static camera, against a 1920x1080 reference")
    big = ts.reference(ts.Camera((-0.3, 2.7, -4.4), (0, 0.55, 2.0), 2 * W, 2 * H), grid=3)
    frames = render_sequence([cam] * 32, 9000)
    with DlssRR(W, H, 2 * W, 2 * H) as rr:
        for i, f in enumerate(frames):
            image = run(rr, i, cam, f)
    mask = np.kron(frames[-1]["solid"], np.ones((2, 2), bool))
    noisy = frames[-1]["color"].repeat(2, 0).repeat(2, 1)
    error, before = rel_mse(image, big, mask), rel_mse(noisy, big, mask)
    results["upscaling"] = {"relmse": error, "input_relmse_nearest": before}
    check("upscaled output matches the large reference", error < before / 50, f"{before:.3f} -> {error:.4f}")
    save("upscaling.png", [[noisy, image, big]])


if __name__ == "__main__":
    start = time.time()
    mode = "conventions" if "--conventions" in sys.argv[1:] else "selftest"
    if mode == "conventions":
        conventions()
    else:
        quality()
        timing()
    results.update(passed=not failures, failures=failures)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, mode + ".json"), "w") as file:
        json.dump(results, file, indent=1)
    print(f"{'PASSED' if not failures else 'FAILED: ' + ', '.join(failures)} in {time.time() - start:.0f} s")
    sys.exit(bool(failures))
