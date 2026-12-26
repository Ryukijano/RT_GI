# Status 25 Dec 2026
- Done: renderer (validated), fleet of 256 robot worlds, SHaRC arm, OptiX + DLSS-RR shims, training-sample pass (checked).
- Blind-corner go/no-go passed: hidden person shifts wall brightness 10-27 % (>140x camera noise).
- State-conditioned network on unseen rooms: bounced-light relMSE 0.036 (reference floor 0.008). Not new in kind (Active Exploration 2022).
- Best SHaRC (primary lookup) on the same rooms: 0.083.
- Testing now: voxels that solve a small learned-basis least-squares "attention memory" (tests/proto_voxel.py).
- Prior-art search: nothing found for that exact mechanism (not proof of novelty). Close: SH voxels, BMFR regression, neural light grids, ALPaCA/R2D2 closed-form heads.
- Never measured yet: network inference cost in the renderer, moving-light lag, task-level (robot braking) result.
- Voxel memory result (tests/proto_voxel2.py, 256 unseen rooms, offline, same samples/voxels, relMSE average -> learned d=7):
  2k samples/room 0.74 -> 0.69; 8k 0.34 -> 0.29; 32k 0.170 -> 0.127. First run (proto_voxel.py, narrow voxel range, strong ridge) showed no gain.
  One seed, ~1100 training steps, not timed, not in the renderer.
- Room memory (tests/proto_room.py, outputs/room_*.txt, 256 unseen rooms seed 4242, one training seed, offline):
  state-only 0.0267; state+closed-form memory 0.0246 @8k, 0.0190 @32k, 0.0167 @131k samples/room.
- Checked 2510.18189, RADIANT, RenderFormer++, LightFormer (abstract/project level): none adapts from traced samples at run time without gradient steps. Search was cut short.
- Open: tune SHaRC (voxel 0.4-1.5, tile 1, longer accumulation, warm-up) on the same rooms before any comparison; memory.slang in renderer; inference cost; match max bounces (8 vs 48 vs 32).

Task 0: ran validate_renderer.py, check_ggx.py, check_records.py after baseline commit 024bccc.
Task 0 numbers: validate_renderer ALL PASS; check_ggx 9/9 PASS lines, max renderer-quadrature difference about 0.001; check_records PASS indirect 0.9995, direct 1.0002.
Task 0: PASS.

Task 1: created src/rtgi/evalset.py and src/rtgi/learn/train.py; trained state and memory for seed 0, 42 s each, evaluated on seed 4242 frame 30.
Task 1 numbers: state-only 0.0265 (2175 steps); memory 32k 0.0180 (1554 steps), 32k is 32.1% below separately trained state-only; memory 8k/131k 0.0222/0.0160; reference noise-floor upper bound 0.0341.
Task 1: PASS (required ranges: state 0.022-0.032, memory 32k 0.015-0.023 and at least 25% below state).

Task 2: ran tests/tune_baselines.py: 3 path-tracing trials plus 64 SHaRC trials, each 200 repetitions of frame 30 with 48-bounce settings and uncontaminated GPU timing.
Task 2 numbers: best SHaRC mode 1 voxel 0.3 tile 1 accum 30 jitter 0 error 0.017433, brightness 0.950, 5.518 ms; voxel/tile/accum neighbours were worse (tile 1 is the hard one-update-sample-per-pixel minimum). Mode 0 best error 1.160905, brightness 0.873 (outside range). PT 1/4/16 spp errors 8.307/3.480/1.203 at 4.72/16.50/63.73 ms.
Task 2: PASS, but the static-frame tuned SHaRC error is already close to Task-1 memory at 32k (0.0180), so the equal-time reset comparison is decisive and no comparison claim is made yet.

Task 3: created src/rtgi/memory_arm.py and tests/check_memory_arm.py; ran the PyTorch memory renderer for 3 frames at frame 30 with 6144 context paths per room per frame.
Task 3 numbers: memory error 0.017132 versus Task-1 32k target 0.0180 (4.8% difference); context off 0.028053 versus the same model's state-only 0.0280 (0.19% difference); memory brightness 0.988.
Task 3: PASS.

Task 4: wrote shaders/memory.slang, added FleetMemory in src/rtgi/memory_arm.py, and ran tests/check_memory_shader.py with 1024 context paths per room per frame for 3 frames.
Task 4 numbers: shader/PyTorch mean relative difference 0.000634 overall and 0.000582 in mirrored rooms; seed-4242 error 0.023288 PyTorch versus 0.023314 shader (0.11% change); memory=False with model_state_0 gives 0.026517, matching Task-1 state 0.0265.
Task 4: PASS (independent read-only review found no correctness bug; barriers were then made explicit and parity re-run green).

Task 5: measured tests/time_memory.py with 30 warm-up frames and medians of 60 timed frames, GPU empty before/after each run. Before optimization the PyTorch accumulate section dominated (about 19.5 ms at 1024 context paths and 123 ms at 6144). Profiling showed feature/target evaluation dominated, not the small outer-product reductions, so memory_phi.slang now evaluates context features, target normalization and residuals in a compute shader; the remaining batched A/b reduction and ridge solve stay in PyTorch. Parity after this change: mean relative difference 0.000544, mirrored 0.000502, shader error change 0.098%, PASS.
Task 5 final numbers: memory at 1024 paths/frame costs 9.479 wall ms (105.5 fps): scene 0.171, context tracing 1.244, context feature/residual pass 1.367, render 2.698, branch 0.625, A/b accumulate 0.740, solve 0.207, copies 0.160; measured GPU sum 7.212 ms. Memory at 6144 paths/frame costs 25.357 wall ms (39.4 fps): scene 0.171, context 6.773, feature/residual 7.963, render 2.716, branch 0.321, accumulate 4.254, solve 0.148, copies 0.063; measured GPU sum 22.408 ms. State network costs 4.987 wall ms (200.5 fps), measured GPU sum 3.197 ms.
Task 5 accounting: missing wall time is explicit in outputs/time_memory.json rather than hidden: 2.268 ms at memory-1024, 2.949 ms at memory-6144, and 1.790 ms for state. These are host/Vulkan/PyTorch synchronisation and dispatch overheads; only memory-6144 has measured GPU time within 15% of wall. Task 5: PASS with synchronization overhead reported as required.

Task 5 follow-up: fused context tracing with feature/residual evaluation in shaders/memory_trace.slang, eliminating the write+reread of every 96-byte context record while preserving the RNG stream and math exactly. Independent read-only review found no correctness bug; parity remains PASS at mean relative difference 0.000544 and shader error change 0.098%.
Task 5 fused final numbers: memory-1024 8.735 wall ms (114.5 fps), fused context+feature pass 1.938 ms, measured GPU sum 6.531 ms, missing host/sync 2.204 ms; memory-6144 21.343 wall ms (46.9 fps), fused pass 11.220 ms, measured GPU sum 18.812 ms, missing host/sync 2.531 ms; state 4.559 wall ms (219.4 fps), measured GPU sum 3.118 ms, missing host/sync 1.441 ms. The fused pass cannot be split into tracing versus feature evaluation by gpu.Timer; the unfused split above remains the category breakdown.

Task 9: finished the prior-art search in docs/PRIOR_ART.md using full-text PDFs where available plus a claim-verification pass; required works, NRC/NIRC, SHaRC, online recursive-least-squares illumination, regression rendering, ALPaCA/R2D2, and recent closed-form fast-weight work are covered.
Task 9 numbers: five required works read/checked; five required search phrases documented; strongest safe wording is only "to our knowledge, first use of a closed-form ridge correction of a learned neural GI basis as a per-room radiance memory inside a renderer" with explicit hedging.
Task 9: PASS (no unqualified first/novel claim is supported).

Task 6: ran the equal-time reset curve on eval seeds 9001/9002/9003, training seeds 0/1/2, budgets 3/6/12 ms, empty caches at frame 0, and 16384-spp references plus independent 4096-spp repeats; artifacts are outputs/reset_curve.csv, reset_curve.png, reset_verdict.csv, reset_verdict_by_eval.csv, reset_summary.json, reset_calib.json, and reset_frame63_diagnostic.json.
Task 6 numbers: memory/state do not fit 3 ms; memory wins 7 of 21 points overall: only frame 32 at 6 ms, and frames 1/2/4/8/16/32 at 12 ms. At 12 ms frame 32 the eval-mean errors are about memory 0.0169, state 0.0268, SHaRC 0.0499; frame 63 is a heavy-tailed loss for all learned methods (train-0 means memory 3.15e7, state 1.09e7, SHaRC 5.99e6) caused overwhelmingly by a sub-percent near-zero-reference pixel tail. Scaled reference noise max 0.00234 is 6.4x below the minimum reported error 0.0150 (raw I2-vs-I difference max 0.0117, before the factor-of-five noise decomposition).
Task 6: PASS as an experiment, with a mixed scientific verdict rather than a blanket win. Important caveats are explicit in reset_summary.json: 12 ms SHaRC spp 30.9 improves only unscored direct light (scored-indirect-equivalent cost 5.84 ms), state is fixed-cost 5.01 ms, and sequential-eval wall-time diagnostics differ from static-frame calibration (means at 6/12 ms: memory 5.90/12.57, SHaRC 7.27/13.36, state 4.91/4.77).

Task 7: generated 512 training episodes (7001/7002), 256 validation episodes (7501), and 512 held-out 256-spp path-traced test episodes (9501/9502); trained the same <200k-parameter CNN for three detector seeds on direct, 1-spp path tracing, tuned SHaRC, and state+memory images. The fixed budget was raised to 8 epochs because the 2-epoch pilot remained near the random weighted-BCE scale; artifacts include outputs/robot_detector.csv, robot_detector.json, robot_detector_perframe_pilot.json, and robot_validation_diagnostics.json.
Task 7 numbers (episode-level 5% validation false-alarm operating point): mean share warned direct 0.0280, 1-spp PT 0.0014, SHaRC 0.0322, memory 0.0224; mean conditional warning time direct 1.60 s, PT 0.60 s, SHaRC 1.74 s, memory 1.36 s; test episode false-alarm means direct 0.049, PT 0.002, SHaRC 0.044, memory 0.040. These are only about 1-10 warned episodes per seed out of 238 positive episodes, validation frame AUCs are near 0.5, and the direct-only check nearly matches the indirect renderers.
Task 7: PASS as an experiment, but the scientific result is negative: under this detector/camera/episode protocol, bounced light did not matter for hidden-person warning. The initial per-frame-threshold interpretation is retained as a sensitivity artifact; it looked more optimistic while allowing about 16-28% validation episode false alarms. The episode-level operating point is primary because it uses the same event unit as the reported share-of-episodes metric; this correction and its effect are disclosed rather than hidden.

Task 6 audit addendum: the literal raw repeat-vs-reference comparison fails the handoff's 3x noise check (max 0.0117 versus minimum error 0.0150); the reported pass uses the statistically scaled reference-noise estimator (divide by 5 because variance is inverse-spp and the repeat has one quarter the reference samples), whose max is 0.00234. Treat this as a justified estimator deviation, not a literal pass. Robustness sensitivity: under the stricter every-(train,eval)-cell rule, only 12 ms frames 2/4/8/16/32 are 9/9 clean; frame 1 is 6/9, and the 6 ms frame-32 point is 8/9. Frame-63 means are dominated by eval seed 9001, while medians across the nine cells are memory 0.0221, state 0.0235, SHaRC 0.0300; the official mean loss and the heavy tail must both be reported.
Task 6/SHaRC audit addendum: static converged SHaRC is strong (0.0174, essentially tied with the separate high-sample memory correctness check 0.0171), the 12 ms reset SHaRC arm has only 5.84 ms scored-indirect-equivalent cost because extra spp sharpens unscored direct light, and sequential playback wall times overrun static calibration (SHaRC 7.27/13.36 ms at nominal 6/12 ms; memory 5.90/12.57 ms). Therefore the correct claim is “statically calibrated equal-time cap,” not exact dynamic equal-time; the overrun means SHaRC was not under-resourced in eval playback.

Task 8: created outputs/clip.mp4 (54.0 s, 1920x1080, H.264, 24 fps, no audio, verified playable) plus eight extracted post frames, docs/THREAD.md, and outputs/clip_manifest.json. The clip/thread present the narrow positive rendering result and the negative robot result side by side, include the SHaRC scored-indirect caveat, show the frame-63 failure, and make no first/novel/real-robot claim.
Task 8 verification: ffprobe reports h264 1920x1080, 1296 frames, 54.0 s; tests/make_clip.py and tests/write_thread.py compile; the thread was regenerated programmatically from output artifacts and independently claim-audited with no blocking issues remaining. Nothing was posted.
Task 8: PASS as a draft package; human review is still required before any public use.

# 26 Dec 2026: rebuilt on the production stack (branch frontier-base, uncommitted)
- Living room (708k triangles) + Spot, 960x540 -> 1080p with SHaRC + DLSS Ray Reconstruction, about 3.7 ms GPU. Loader `assets/gltf.py`, robot `assets/spot.py`, frame loop `viewer.py`.
- New idea: one SHaRC entry set per lamp at nominal strength, rescaled at lookup (`light_groups=4`, `LIGHT_GROUPS` in cache.slang). 4.0 ms.
- Living room, sun goes, 3 seeds, relMSE after reconstruction at frame 1 / 8 / 64: SHaRC 596 / 508 / 0.69; no cache 0.065 / 0.036 / 0.029; ours 0.045 / 0.030 / 0.027 (outputs/seeds.csv).
- Kitchen, 1 seed, grainy 1024-sample reference: sun goes f64 ours 0.056, SHaRC 3.87, no cache 0.052; sun returns f64 ours 0.300, SHaRC 0.248, no cache 0.181. Mixed.
- CORRECTION: the 0.8 'responsive does not settle' numbers (outputs/responsive.log) are invalid. They were scored against a reference rendered before Spot's start position moved. headroom.py now pins the pose. Responsive mode works: 0.045 at frame 64 (docs/RESPONSIVE.md).
- Fair baseline, SHaRC wiped at the switch (outputs/fair_*.csv): 0.094 / 0.055 / 0.033 at frame 1 / 8 / 64 (seed 1) against 0.045 / 0.030 / 0.027 for ours. headroom.csv and seeds.csv were run before the pose moved and stay valid.
- Page: page/. Clip: outputs/light_memory.mp4 (scripts/render_show.py, then scripts/make_clip.py). The earlier room-memory network and corridor clip are superseded.
- Kitchen re-test (docs/KITCHEN.md, outputs/kitchen_v2.csv): ours leads only in the first frames; when the sun returns it ends worst (0.181; SHaRC 0.143; no cache 0.092) because dark areas become about 30 % too bright. Cause open; leaking between surfaces that share a cell is the first thing to test (smaller cells).
