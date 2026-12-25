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
