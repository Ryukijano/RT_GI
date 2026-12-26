"""Write docs/THREAD.md from output artifacts, avoiding hand-transcribed experiment numbers."""

import json, csv
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]


def mean_robot():
    rows = json.load(open(R / "outputs/robot_detector.json"))
    out = {}
    for m in ("direct", "pt1", "sharc", "memory"):
        rs = [r for r in rows if r["method"] == m]
        out[m] = dict(
            share=float(np.mean([r["share_warned"] for r in rs])),
            warning=float(np.nanmean([r["mean_warning_seconds"] for r in rs])),
            test_fpr=float(np.mean([r["episode_false_alarm_rate"] for r in rs])),
            val_fpr=float(np.mean([r["val_episode_false_alarm_rate"] for r in rs])),
            warned=[int(r["warned_episodes"]) for r in rs],
            positives=int(rs[0]["positive_episodes"]),
            negatives=int(rs[0]["negative_episodes"]),
            val_negatives=int(rs[0]["val_negative_episodes"]),
            train_epochs=int(rs[0]["train_epochs"]),
        )
    return rows, out


def mean_reset():
    rows = list(csv.DictReader(open(R / "outputs/reset_verdict.csv")))
    out = {}
    for fr in ("1", "2", "4", "8", "16", "32", "63"):
        sel = [r for r in rows if r["budget_ms"] == "12.0" and r["frame"] == fr]
        out[int(fr)] = {m: float(np.mean([float(r[m]) for r in sel])) for m in ("memory", "state", "sharc")}
    wins = json.load(open(R / "outputs/reset_summary.json"))["point_wins"]
    return out, wins


def main():
    rows, rob = mean_robot()
    reset, wins = mean_reset()
    calib = json.load(open(R / "outputs/reset_calib.json"))
    check = json.load(open(R / "outputs/check_memory_arm.json"))
    params = int(np.load(R / "outputs/robot_scores_memory_0.npz")["params"])
    paths = int(calib["budgets"]["12"]["memory"]["params"]["paths"])
    static_sharc = min(
        float(r["error"]) for r in csv.DictReader(open(R / "outputs/tune_baselines.csv")) if r["method"] == "sharc"
    )
    f32 = reset[32]
    f63 = reset[63]
    win_frames12 = [int(k.split("_f")[1]) for k, v in wins.items() if k.startswith("12ms") and v]
    win_frames6 = [int(k.split("_f")[1]) for k, v in wins.items() if k.startswith("6ms") and v]

    manifest = {
        "difference_amplification_in_corner_figure": 5,
        "memory_context_paths_per_room_per_frame_12ms": {"value": paths, "source": "outputs/reset_calib.json"},
        "memory_off_error": {"value": check["context_off_error"], "source": "outputs/check_memory_arm.json"},
        "memory_on_error": {"value": check["memory_error"], "source": "outputs/check_memory_arm.json"},
        "reset12_frame32_mean_error": {"value": f32, "source": "outputs/reset_verdict.csv"},
        "reset12_frame63_mean_error": {"value": f63, "source": "outputs/reset_verdict.csv"},
        "strict_point_wins": {
            "value": {"12ms_frames": win_frames12, "6ms_frames": win_frames6},
            "source": "outputs/reset_summary.json",
        },
        "static_tuned_sharc_error": {"value": static_sharc, "source": "outputs/tune_baselines.csv"},
        "sharc12_scored_indirect_equivalent_ms": {
            "value": json.load(open(R / "outputs/reset_summary.json"))["budget_utilization"]["12"]["sharc"][
                "scored_indirect_equivalent_ms"
            ],
            "source": "outputs/reset_summary.json",
        },
        "robot_summary": {"value": rob, "source": "outputs/robot_detector.json"},
        "robot_detector_parameters": {"value": params, "source": "outputs/robot_scores_memory_0.npz"},
    }
    with open(R / "outputs/clip_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    def pct(x):
        return f"{100 * x:.1f}%"

    def sci(x):
        return f"{x:.2e}"

    posts = f"""# Draft X thread — room light memory (not posted)

**1/8 — hook**  
A simulated robot rolls toward a blind corner. The person is still hidden.

Hypothesis: **“The wall told it.”**

We tested whether better real-time bounced light could make that true.

Video: `outputs/clip.mp4`  
Frame: `../outputs/thread_post_1_hook.png`

**2/8 — physics**  
Light bounces. In a controlled corner probe, the direct view shows essentially nothing, but the amplified difference view (**×5**) shows a moving shadow left by the hidden person.

Ray tracing means following simulated light paths instead of guessing the final color directly.

Image: `../outputs/thread_post_2_physics.png`

**3/8 — graphics + machine learning**  
One sample per pixel is fast but noisy. A network predicts bounced light from the room state; a small memory then corrects that guess from **{paths}** traced paths per room per frame.

In a separate high-sample renderer correctness check, the same network scores **{check["context_off_error"]:.4f}** with memory off and **{check["memory_error"]:.4f}** with memory on (lower is better).

Image: `../outputs/thread_post_4_ml.png`

**4/8 — statistics**  
The memory is not more training and not a transformer. Each room keeps a few measured residuals; one small least-squares solve, damped so a few bad rays cannot dominate it, updates the light basis.

The closed-form correction itself is not new; ALPaCA and R2D2 use this test-time-regression idea. Here it becomes a per-room radiance memory.

Image: `../outputs/thread_post_5_statistics.png`

**5/8 — the rendering result**  
At **12 ms/frame**, frame 32 mean error is **{f32["memory"]:.3f}** for state+memory, **{f32["state"]:.3f}** for the state network, and **{f32["sharc"]:.3f}** for tuned SHaRC.

The strict protocol points pass at frames **{", ".join(map(str, win_frames12))}** at 12 ms. At 6 ms only frame **{win_frames6[0] if win_frames6 else "—"}** passes; at 3 ms the learned renderer does not fit.

Image: `../outputs/thread_post_6_result.png`

**6/8 — the robot result**  
We trained one small detector (**{params:,} parameters**, **{rob["memory"]["train_epochs"]} epochs**, three seeds) on each renderer and tested on **{rob["memory"]["positives"] + rob["memory"]["negatives"]}** high-quality path-traced episodes.

Share of positive episodes warned: direct **{pct(rob["direct"]["share"])}**, 1-sample path tracing **{pct(rob["pt1"]["share"])}**, tuned SHaRC **{pct(rob["sharc"]["share"])}**, memory **{pct(rob["memory"]["share"])}**. Held-out episode false alarms were **{pct(rob["direct"]["test_fpr"])}**, **{pct(rob["pt1"]["test_fpr"])}**, **{pct(rob["sharc"]["test_fpr"])}**, and **{pct(rob["memory"]["test_fpr"])}** in the same order.

Conditional mean warnings were direct **{rob["direct"]["warning"]:.2f} s**, path tracing **{rob["pt1"]["warning"]:.2f} s**, SHaRC **{rob["sharc"]["warning"]:.2f} s**, memory **{rob["memory"]["warning"]:.2f} s**. Across all three seeds the warned counts were only **{sum(rob["direct"]["warned"])}**, **{sum(rob["pt1"]["warned"])}**, **{sum(rob["sharc"]["warned"])}**, and **{sum(rob["memory"]["warned"])}** episodes out of **{3 * rob["memory"]["positives"]}** positive episode-seeds.

That is a handful of episodes, not a robot win.

Image: `../outputs/thread_post_7_robotics.png`

**7/8 — what did not work**  
At the 12 ms setting, frame 63 is unstable for every method because a tiny near-black pixel tail dominates the relative-error mean: memory **{sci(f63["memory"])}**, state **{sci(f63["state"])}**, SHaRC **{sci(f63["sharc"])}**.

The static converged-frame check is also a warning against hype: tuned SHaRC reaches **{static_sharc:.4f}** error there, essentially tied with the high-sample memory correctness check at **{check["memory_error"]:.4f}**. Fine print: in this SHaRC setup, the extra samples at 12 ms sharpen direct light, which the chart does not score; the scored indirect part effectively uses **{json.load(open(R / "outputs/reset_summary.json"))["budget_utilization"]["12"]["sharc"]["scored_indirect_equivalent_ms"]:.2f} ms**.

And in the robot test, direct light is not clearly worse than the indirect renderers.

Image: `../outputs/thread_post_8_limits.png`

**8/8 — the honest close**  
The positive result is narrow: at 12 ms/frame, memory buys cleaner bounced light soon after reset. It does **not** buy useful hidden-person warnings in this detector test.

Physics + graphics + machine learning + statistics + robotics were all needed to see that clearly.

All in simulation. No real-robot claim. No claim to be first.

Frame: `../outputs/thread_post_8_limits.png`

---

### Number audit

Experimental numbers in this draft were generated programmatically from files in `outputs/`; the mapping is in `outputs/clip_manifest.json`. The corner figure's ×5 difference amplification is part of the figure-generation convention. Validation used an episode-level 5% false-alarm target; because there were {rob["memory"]["val_negatives"]} validation negative episodes, the achieved validation rate was {pct(rob["memory"]["val_fpr"])} rather than exactly 5%.
"""
    with open(R / "docs/THREAD.md", "w") as f:
        f.write(posts)
    print("wrote docs/THREAD.md and outputs/clip_manifest.json")


if __name__ == "__main__":
    main()
