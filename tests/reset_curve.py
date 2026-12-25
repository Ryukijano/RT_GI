"""Task-6 equal-time reset-curve experiment.

Long script with resumable artifacts:
- outputs/reset_calib.json: wall-clock calibration for 3/6/12 ms budgets
- outputs/reset_forget.json: memory forgetting-factor tuning on seed 4242 only
- outputs/reset_curve.csv: one row per method/eval-seed/train-seed/budget/frame
- outputs/reset_curve.png, outputs/reset_verdict.csv, outputs/reset_summary.json
"""
import sys, os, csv, json, time, gc, subprocess
from pathlib import Path
R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
import numpy as np
import torch
from rtgi import gpu, fleet as F, fleet_arms as A, evalset
gpu.device(interop=True)  # required before FleetGPU for FleetMemory shared buffers
from rtgi.memory_arm import FleetMemory

W, RES, TEP = 256, (128, 96), 64
SCORE_FRAMES = [1, 2, 4, 8, 16, 32, 63]
EVAL_SEEDS = [9001, 9002, 9003]
TRAIN_SEEDS = [0, 1, 2]
BUDGETS = [3.0, 6.0, 12.0]
# Task 6 allows more reference samples when the noise check requires them. The default
# 4096/1024 reference has an estimated noise floor close to the best historical errors,
# so these runs use 4x references before any reset-curve results are inspected.
REF_SPP, REF_NOISE_SPP = 16384, 4096
WARM, TIMED, CAL_FRAME = 150, 60, 30
FORGET_VALUES = [1.0, 0.95, 0.9, 0.8]
CALIB_VERSION = 7
OUTCSV = R / "outputs/reset_curve.csv"
FIELDS = ["method", "budget_ms", "train_seed", "eval_seed", "frame", "error", "achieved_ms", "params", "fit"]

# Frozen Task-2 SHaRC winner. Only tile is adjusted downward when a budget requires it.
SHARC_TUNED = dict(mode=1, bounces=48, voxel=0.3, tile=1, accum_frames=30, stale_frames=32, jitter=0.0)


def other_gpu_processes():
    p = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], capture_output=True, text=True)
    me = str(os.getpid())
    return [x.strip() for x in p.stdout.splitlines() if x.strip() and x.split(",", 1)[0].strip() != me]


def time_wall(arm, frame=CAL_FRAME):
    """150 warm-up frames (the handoff requires 30+) then 60 timed frames.

    FleetMemory is fully synchronous inside step(), so its host_times total is a genuine per-frame
    wall time and we use its median. The pure-Vulkan baselines are deliberately pipelined; there is
    no per-frame completion event without changing their synchronization, so for them we use mean
    throughput over the 60-frame loop. GPU/CUDA span medians are retained for the breakdown.
    """
    A.run(arm, [frame] * WARM)
    before = other_gpu_processes()
    nh0 = len(getattr(arm, "host_times", []))
    nc0 = len(getattr(arm, "cuda_times", []))
    t0 = time.perf_counter()
    ms = A.run(arm, [frame] * TIMED)
    wall_mean = (time.perf_counter() - t0) * 1000 / TIMED
    after = other_gpu_processes()
    if before or after:
        raise RuntimeError(f"GPU timing contaminated: before={before} after={after}")
    spans = {}
    for k, v in ms.items():
        vv = np.asarray(v, float)
        if np.isfinite(vv).any():
            spans[k] = float(np.nanmedian(vv))
    cuda = {}
    if hasattr(arm, "cuda_times"):
        ct = arm.cuda_times[nc0:nc0 + TIMED]
        for k in ("copy", "branch", "accumulate", "solve"):
            vals = [x[k] for x in ct]
            if vals:
                cuda["cuda_" + k] = float(np.median(vals))
                spans["cuda_" + k] = cuda["cuda_" + k]
    gpu_ms = float(sum(spans.values()))
    ht = getattr(arm, "host_times", [])[nh0:nh0 + TIMED]
    if len(ht) == TIMED:
        vals = [x["total"] for x in ht]
        # host_times excludes the small outer fleet_arms.run submission overhead. Add that overhead
        # (estimated as mean loop wall minus mean step wall) to the median so the fit remains
        # everything-included while still resisting isolated operating-system stalls.
        outer_overhead = max(0.0, wall_mean - float(np.mean(vals)))
        wall = float(np.median(vals) + outer_overhead)
        timing_mode = "median_per_frame_wall_plus_outer_overhead"
        wall_p25 = float(np.percentile(vals, 25) + outer_overhead)
        wall_p75 = float(np.percentile(vals, 75) + outer_overhead)
    else:
        wall = wall_mean
        timing_mode = "mean_pipelined_throughput"
        wall_p25 = wall_p75 = None
    return dict(wall_ms=wall, wall_mean_ms=wall_mean, wall_p25_ms=wall_p25, wall_p75_ms=wall_p75, timing_mode=timing_mode, gpu_sum_ms=gpu_ms, spans=spans)


def make_pt(fg, spp):
    return A.FleetPT(fg, dict(render=dict(spp=int(spp), max_bounce=48, rr_start=5)))


def make_sharc(fg, tile):
    c = dict(SHARC_TUNED)
    c["tile"] = int(tile)
    return A.FleetSharc(fg, dict(render=dict(spp=1, max_bounce=48, rr_start=5), sharc=c))


def make_memory(fg, train_seed, paths, forget=1.0):
    return FleetMemory(fg, dict(render=dict(spp=1, max_bounce=48, rr_start=5), memory=dict(model=R / f"outputs/model_memory_{train_seed}.pt", paths=int(paths), forget=float(forget), memory=True, shader_phi=True, fused=True)))


def make_state(fg, train_seed):
    return FleetMemory(fg, dict(render=dict(spp=1, max_bounce=48, rr_start=5), memory=dict(model=R / f"outputs/model_state_{train_seed}.pt", memory=False)))


def largest_fitting(evaluate, lo, hi, budget):
    """Largest integer parameter whose measured wall time is within budget*1.05, or None."""
    limit = budget * 1.05
    cache = {}

    def ev(x):
        x = int(x)
        if x not in cache:
            cache[x] = evaluate(x)
        return cache[x]

    first = ev(lo)
    if first["wall_ms"] > limit:
        return None, cache
    if ev(hi)["wall_ms"] <= limit:
        return dict(value=hi, measurement=cache[hi]), cache
    # Invariant: lo fits, hi does not.
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ev(mid)["wall_ms"] <= limit:
            lo = mid
        else:
            hi = mid
    return dict(value=lo, measurement=cache[lo], trials={str(k): v for k, v in cache.items()}), cache


def calibrate():
    """Calibrate once on seed 4242 frame 30. Method parameters are architecture-dependent, not weight-dependent."""
    print("calibrating equal-time parameters", flush=True)
    fg = F.FleetGPU(W, RES).load(F.Fleet(W, TEP, 4242))
    out = dict(version=CALIB_VERSION, warmup_frames=WARM, timed_frames=TIMED, frame=CAL_FRAME, budgets={})

    # The GPU idles at 208 MHz and takes roughly two seconds of real work to reach its steady
    # boost clock. Thirty frames are only ~150 ms at these costs, so do one global clock warm-up
    # before the per-candidate 30-frame warm-ups; otherwise early bisection points are biased slow.
    clock_warm = make_sharc(fg, 1)
    A.run(clock_warm, [CAL_FRAME] * 400)
    del clock_warm
    gc.collect()

    # Memory: one object is reused because set_paths only changes context count; timing is independent of the weights.
    mem_probe = make_memory(fg, 0, 1)
    mem_cache = {}
    def mem_eval(paths):
        paths = int(paths)
        if paths not in mem_cache:
            mem_probe.set_paths(paths)
            # Hybrid Vulkan/CUDA wall time has a few tenths of a millisecond of host noise even
            # after clock warm-up. Repeat the full 30+60-frame measurement and take the median
            # run; otherwise bisection can invent impossible one-path discontinuities at the boundary.
            reps = []
            for _ in range(3):
                # Calibration must time the same finite-memory regime as the 64-frame reset
                # experiment, not an unbounded accumulation inherited from earlier bisection trials.
                mem_probe.reset_memory()
                reps.append(time_wall(mem_probe))
            med = sorted(reps, key=lambda x: x["wall_ms"])[1]
            med = dict(med)
            med["repetition_wall_ms"] = [x["wall_ms"] for x in reps]
            mem_cache[paths] = med
        return mem_cache[paths]

    # State is fixed-cost: either it fits or it does not. Repeat because the hybrid pipeline's
    # host synchronization cost varies by a few tenths of a millisecond even when the GPU is empty.
    st_probe = make_state(fg, 0)
    state_reps = [time_wall(st_probe) for _ in range(3)]
    state_time = dict(sorted(state_reps, key=lambda x: x["wall_ms"])[1])
    state_time["repetition_wall_ms"] = [x["wall_ms"] for x in state_reps]

    pt_cache = {}
    def pt_eval(spp):
        spp = int(spp)
        if spp not in pt_cache:
            pt_cache[spp] = time_wall(make_pt(fg, spp))
        return pt_cache[spp]

    for budget in BUDGETS:
        b = {}
        pt, ptc = largest_fitting(pt_eval, 1, 4, budget)
        b["path_tracing"] = dict(fit=pt is not None, params=dict(spp=pt["value"]) if pt else {}, measurement=pt["measurement"] if pt else ptc[1], trials=pt.get("trials", {}) if pt else {})
        # SHaRC: spp stays 1 (it only affects direct light in mode 1); use the smallest tile that fits.
        sharc_trials = {}
        sharc_choice = None
        for tile in (1, 2, 4, 8, 16):
            x = make_sharc(fg, tile)
            m = time_wall(x)
            sharc_trials[str(tile)] = m
            del x
            gc.collect()
            if m["wall_ms"] <= budget * 1.05:
                sharc_choice = dict(tile=tile, measurement=m)
                break
        b["sharc"] = dict(fit=sharc_choice is not None, params=dict(tile=sharc_choice["tile"]) if sharc_choice else {}, measurement=sharc_choice["measurement"] if sharc_choice else sharc_trials["1"], trials=sharc_trials)
        mem, memc = largest_fitting(mem_eval, 1, 4096, budget)
        b["memory"] = dict(fit=mem is not None, params=dict(paths=mem["value"], spp=1) if mem else {}, measurement=mem["measurement"] if mem else memc[1], trials=mem.get("trials", {}) if mem else {})
        b["state"] = dict(fit=state_time["wall_ms"] <= budget * 1.05, params=dict(spp=1), measurement=state_time)
        out["budgets"][str(int(budget))] = b
        print(f"budget {budget}: " + json.dumps({k: dict(fit=v["fit"], params=v["params"], wall=v["measurement"]["wall_ms"]) for k, v in b.items()}), flush=True)
    del mem_probe, st_probe
    gc.collect()
    with open(R / "outputs/reset_calib.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


def refs_for(seed):
    """Generate/load the seven same-frame references for one fleet seed."""
    refs = {}
    noise = {}
    for fr in SCORE_FRAMES:
        print(f"reference seed {seed} frame {fr}", flush=True)
        evalset.make(seed, fr, spp=REF_SPP, noise_spp=REF_NOISE_SPP)
        z = evalset.load(seed, fr)
        refs[fr] = z
        noise[str(fr)] = evalset.rel(z["I2"], z["I"], z["mask"])
    return refs, noise


def score_curves(arm, refs):
    """Run frames 0..63 from a fresh renderer/cache and score the requested frames."""
    scores = {}
    def cb(i, t, arm):
        if t in SCORE_FRAMES:
            indirect = arm.np(arm.o["gOutI"])[..., :3].copy()
            z = refs[t]
            scores[t] = evalset.rel(torch.as_tensor(indirect, device="cuda"), torch.as_tensor(z["I"], device="cuda"), torch.as_tensor(z["mask"], device="cuda"))
    A.run(arm, range(TEP), on_frame=cb)
    return scores


def append_rows(rows):
    new = not OUTCSV.exists()
    with OUTCSV.open("a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in FIELDS})


def existing_keys():
    if not OUTCSV.exists():
        return set()
    keys = set()
    with OUTCSV.open() as f:
        for r in csv.DictReader(f):
            keys.add((r["method"], r["budget_ms"], r["train_seed"], r["eval_seed"], r["frame"]))
    return keys


def tune_forget(fg4242, refs4242, paths):
    """Tune one forgetting factor on seed 4242 only, at the 6-ms memory path count."""
    outp = R / "outputs/reset_forget.json"
    if outp.exists():
        old = json.load(open(outp))
        if old.get("version") == CALIB_VERSION and old.get("paths") == paths:
            print(f"using cached forget factor {old['forget']}", flush=True)
            return old
    rows = []
    for g in FORGET_VALUES:
        per_train = []
        # Average the three training seeds while keeping the evaluation strictly on seed 4242.
        # This tunes one global g without letting a single network initialisation dominate.
        for ts in TRAIN_SEEDS:
            arm = make_memory(fg4242, ts, paths, forget=g)
            sc = score_curves(arm, refs4242)
            per_train.append(dict(train_seed=ts, mean_error=float(np.mean(list(sc.values()))), errors={str(k): v for k, v in sc.items()}))
            del arm
            gc.collect()
        mean_error = float(np.mean([x["mean_error"] for x in per_train]))
        rows.append(dict(forget=g, mean_error=mean_error, per_train=per_train))
        print(f"forget {g}: mean error {mean_error:.6f}", flush=True)
    best = min(rows, key=lambda x: x["mean_error"])
    out = dict(version=CALIB_VERSION, paths=paths, forget=best["forget"], objective="mean error over training seeds 0,1,2 and frames 1,2,4,8,16,32,63 on eval seed 4242 at the 6 ms path count", rows=rows)
    with open(outp, "w") as f:
        json.dump(out, f, indent=2)
    return out


def indirect_only_rows(method, budget, train_seed, eval_seed, fit, params, measurement):
    return [dict(method=method, budget_ms=budget, train_seed=train_seed, eval_seed=eval_seed, frame=fr, error=np.nan, achieved_ms=measurement["wall_ms"], params=json.dumps(params), fit=bool(fit)) for fr in SCORE_FRAMES]


def run_all(calib, forget):
    if OUTCSV.exists():
        OUTCSV.unlink()
    noise_all = {}
    # One FleetGPU is reused across eval seeds; every renderer object is fresh for each run, so caches/memories start empty.
    fg = F.FleetGPU(W, RES)
    for eval_seed in EVAL_SEEDS:
        refs, noise = refs_for(eval_seed)
        noise_all[str(eval_seed)] = noise
        fleet = F.Fleet(W, TEP, eval_seed)
        fg.load(fleet)
        for budget in BUDGETS:
            bc = calib["budgets"][str(int(budget))]
            # Baselines are independent of training seed: render once with train_seed 0, then duplicate rows below.
            for method in ("path_tracing", "sharc"):
                mc = bc[method]
                if not mc["fit"]:
                    append_rows(indirect_only_rows(method, budget, 0, eval_seed, False, mc["params"], mc["measurement"]))
                    continue
                if method == "path_tracing":
                    arm = make_pt(fg, mc["params"]["spp"])
                else:
                    arm = make_sharc(fg, mc["params"]["tile"])
                print(f"run {method} eval{eval_seed} budget{budget} params{mc['params']}", flush=True)
                sc = score_curves(arm, refs)
                rows = [dict(method=method, budget_ms=budget, train_seed=0, eval_seed=eval_seed, frame=fr, error=sc[fr], achieved_ms=mc["measurement"]["wall_ms"], params=json.dumps(mc["params"]), fit=True) for fr in SCORE_FRAMES]
                append_rows(rows)
                del arm
                gc.collect()
            # State and memory depend on the training seed.
            for train_seed in TRAIN_SEEDS:
                stc = bc["state"]
                if not stc["fit"]:
                    append_rows(indirect_only_rows("state", budget, train_seed, eval_seed, False, stc["params"], stc["measurement"]))
                else:
                    arm = make_state(fg, train_seed)
                    print(f"run state train{train_seed} eval{eval_seed} budget{budget}", flush=True)
                    sc = score_curves(arm, refs)
                    append_rows([dict(method="state", budget_ms=budget, train_seed=train_seed, eval_seed=eval_seed, frame=fr, error=sc[fr], achieved_ms=stc["measurement"]["wall_ms"], params=json.dumps(stc["params"]), fit=True) for fr in SCORE_FRAMES])
                    del arm
                    gc.collect()
                mc = bc["memory"]
                if not mc["fit"]:
                    append_rows(indirect_only_rows("memory", budget, train_seed, eval_seed, False, mc["params"], mc["measurement"]))
                else:
                    arm = make_memory(fg, train_seed, mc["params"]["paths"], forget=forget)
                    print(f"run memory train{train_seed} eval{eval_seed} budget{budget} paths{mc['params']['paths']} g{forget}", flush=True)
                    sc = score_curves(arm, refs)
                    append_rows([dict(method="memory", budget_ms=budget, train_seed=train_seed, eval_seed=eval_seed, frame=fr, error=sc[fr], achieved_ms=mc["measurement"]["wall_ms"], params=json.dumps({**mc["params"], "forget": forget}), fit=True) for fr in SCORE_FRAMES])
                    del arm
                    gc.collect()
        del refs
        gc.collect()
    with open(R / "outputs/reset_reference_noise.json", "w") as f:
        json.dump(noise_all, f, indent=2)


def load_rows():
    rows = []
    with OUTCSV.open() as f:
        for r in csv.DictReader(f):
            r["budget_ms"] = float(r["budget_ms"])
            r["train_seed"] = int(r["train_seed"])
            r["eval_seed"] = int(r["eval_seed"])
            r["frame"] = int(r["frame"])
            r["error"] = float(r["error"]) if r["error"] not in ("", "nan") else np.nan
            r["achieved_ms"] = float(r["achieved_ms"])
            r["fit"] = r["fit"] == "True"
            rows.append(r)
    return rows


def finish(calib, forget_info):
    rows = load_rows()
    # Duplicate baseline rows across train seeds: they truly do not depend on network training.
    base = [dict(r) for r in rows if r["method"] in ("path_tracing", "sharc") and r["train_seed"] == 0]
    extra = []
    for r in base:
        for ts in TRAIN_SEEDS[1:]:
            q = dict(r)
            q["train_seed"] = ts
            extra.append(q)
    allrows = [r for r in rows if r["method"] not in ("path_tracing", "sharc") or r["train_seed"] == 0] + extra
    # Rewrite a complete long CSV including duplicated baseline rows for simpler analysis.
    with OUTCSV.open("w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for r in sorted(allrows, key=lambda x: (x["method"], x["budget_ms"], x["train_seed"], x["eval_seed"], x["frame"])):
            w.writerow({k: r.get(k, "") for k in FIELDS})
    rows = load_rows()

    # Aggregate mean/min/max across eval seeds for every method/train/budget/frame.
    agg = {}
    for r in rows:
        key = (r["method"], r["budget_ms"], r["train_seed"], r["frame"])
        agg.setdefault(key, []).append(r)
    means = {}
    for key, xs in agg.items():
        vals = np.array([x["error"] for x in xs], float)
        means[key] = dict(mean=float(np.nanmean(vals)), min=float(np.nanmin(vals)), max=float(np.nanmax(vals)), nfit=int(np.sum([x["fit"] for x in xs])))

    # Verdict: mean over eval seeds per training seed; memory must be at least 10% below both SHaRC and state for every training seed.
    verdict_rows = []
    for budget in BUDGETS:
        for frame in SCORE_FRAMES:
            per_train = {}
            for ts in TRAIN_SEEDS:
                entry = dict((m, means.get((m, budget, ts, frame), {}).get("mean", np.nan)) for m in ("memory", "sharc", "state", "path_tracing"))
                entry["win"] = bool(np.isfinite(entry["memory"]) and np.isfinite(entry["sharc"]) and np.isfinite(entry["state"]) and entry["memory"] <= 0.9 * entry["sharc"] and entry["memory"] <= 0.9 * entry["state"])
                if not np.isfinite(entry["memory"]):
                    entry["status"] = "memory_does_not_fit"
                elif not np.isfinite(entry["sharc"]) or not np.isfinite(entry["state"]):
                    entry["status"] = "comparison_does_not_fit"
                else:
                    entry["status"] = "win" if entry["win"] else "loss"
                per_train[ts] = entry
            point_win = all(per_train[ts]["win"] for ts in TRAIN_SEEDS)
            for ts in TRAIN_SEEDS:
                e = per_train[ts]
                verdict_rows.append(dict(budget_ms=budget, frame=frame, train_seed=ts, memory=e["memory"], sharc=e["sharc"], state=e["state"], path_tracing=e["path_tracing"], win=e["win"], point_win=point_win, status=e["status"]))
    with open(R / "outputs/reset_verdict.csv", "w", newline="") as f:
        fields = ["budget_ms", "frame", "train_seed", "memory", "sharc", "state", "path_tracing", "win", "point_win", "status"]
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for r in verdict_rows:
            w.writerow(r)

    finite = [r["error"] for r in rows if np.isfinite(r["error"]) and r["fit"]]
    min_error = min(finite) if finite else np.nan
    noise = json.load(open(R / "outputs/reset_reference_noise.json")) if (R / "outputs/reset_reference_noise.json").exists() else {}
    flat_noise = [float(v) for per in noise.values() for v in per.values()]
    noise_max_raw = max(flat_noise) if flat_noise else np.nan
    # I2 has 1024 samples while I has 4096. For independent Monte Carlo noise, MSE scales as 1/spp, so the noise in I is approximately raw/4.
    noise_max_scaled = noise_max_raw / 5 if flat_noise else np.nan
    noise_by_frame = {}
    for frame in SCORE_FRAMES:
        nf = [float(noise[es][str(frame)]) for es in noise if str(frame) in noise[es]]
        ef = [r["error"] for r in rows if r["frame"] == frame and np.isfinite(r["error"]) and r["fit"]]
        nraw = max(nf) if nf else np.nan
        emin = min(ef) if ef else np.nan
        noise_by_frame[str(frame)] = dict(
            max_raw_noise=nraw, max_scaled_noise=nraw / 5 if nf else np.nan, min_reported_error=emin,
            raw_ratio_error_over_noise=(emin / nraw if nf and emin else np.nan),
            scaled_ratio_error_over_noise=(emin / (nraw / 5) if nf and emin else np.nan),
        )

    # Plot mean with min-max band over all seed rows available for each method. Training seeds are aggregated too;
    # the verdict CSV keeps the required per-training-seed separation.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(BUDGETS), figsize=(15, 4.5), sharey=True)
    if len(BUDGETS) == 1:
        axes = [axes]
    colors = dict(path_tracing="tab:gray", sharc="tab:blue", state="tab:orange", memory="tab:green")
    labels = dict(path_tracing="path tracing", sharc="tuned SHaRC", state="state network", memory="state + memory")
    for ax, budget in zip(axes, BUDGETS):
        missing = []
        for method in ("path_tracing", "sharc", "state", "memory"):
            xs, ym, ylo, yhi = [], [], [], []
            for frame in SCORE_FRAMES:
                vals = [r["error"] for r in rows if r["method"] == method and r["budget_ms"] == budget and r["frame"] == frame and r["fit"] and np.isfinite(r["error"])]
                if vals:
                    xs.append(frame); ym.append(float(np.mean(vals))); ylo.append(float(np.min(vals))); yhi.append(float(np.max(vals)))
            if xs:
                ax.plot(xs, ym, marker="o", label=labels[method], color=colors[method])
                ax.fill_between(xs, ylo, yhi, color=colors[method], alpha=0.18)
            else:
                missing.append(labels[method])
        ax.set_xscale("log")
        ax.set_xticks(SCORE_FRAMES, [str(x) for x in SCORE_FRAMES])
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.25)
        ax.set_title(f"{int(budget)} ms/frame")
        ax.set_xlabel("frames since reset")
        if missing:
            ax.text(0.03, 0.03, "does not fit: " + ", ".join(missing), transform=ax.transAxes, fontsize=8)
    axes[0].set_ylabel("bounced-light error (log)")
    axes[-1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(R / "outputs/reset_curve.png", dpi=180)

    point_summary = {}
    for r in verdict_rows:
        key = f"{int(r['budget_ms'])}ms_f{r['frame']}"
        point_summary[key] = bool(r["point_win"])
    summary = dict(
        calibration=str(R / "outputs/reset_calib.json"), forget=forget_info,
        min_reported_error=min_error, reference_noise_raw_max=noise_max_raw, reference_noise_scaled_to_4096_max=noise_max_scaled,
        reference_noise_raw_at_least_3x_smaller=bool(np.isfinite(min_error) and noise_max_raw <= min_error / 3),
        reference_noise_scaled_at_least_3x_smaller=bool(np.isfinite(min_error) and noise_max_scaled <= min_error / 3),
        noise_by_frame=noise_by_frame,
        point_wins=point_summary,
        note="raw noise is rel(I2@4096,I@16384); scaled noise divides by five because the independent repeat has one quarter as many samples as the reference, so raw noise is approximately noise(I2)+noise(I)=5x the noise in the reference itself",
    )
    with open(R / "outputs/reset_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    t0 = time.time()
    calib_path = R / "outputs/reset_calib.json"
    if calib_path.exists() and "--force-calib" not in sys.argv:
        old = json.load(open(calib_path))
        if old.get("version") == CALIB_VERSION:
            print("using cached calibration", flush=True)
            calib = old
        else:
            calib = calibrate()
    else:
        calib = calibrate()
    # References and forgetting validation are on seed 4242 only. This uses the 6 ms memory configuration.
    fg4242 = F.FleetGPU(W, RES).load(F.Fleet(W, TEP, 4242))
    refs4242, noise4242 = refs_for(4242)
    paths6 = calib["budgets"]["6"]["memory"].get("params", {}).get("paths", 1)
    forget_info = tune_forget(fg4242, refs4242, paths6)
    del fg4242, refs4242
    gc.collect()
    run_all(calib, forget_info["forget"])
    finish(calib, forget_info)
    print(f"RESET_CURVE_DONE seconds {time.time() - t0:.1f}", flush=True)


if __name__ == "__main__":
    if "--calibrate-only" in sys.argv:
        calibrate()
    else:
        main()
