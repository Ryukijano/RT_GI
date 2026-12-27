# Handoff: build "room light memory"

You are the implementing agent. Read this whole file before running anything. Do the tasks **in order**. Each task ends in a **Check**.
If a check fails, do not go on and do not loosen the check: follow "If it fails". If that also fails, stop and report to the user.

Root folder (every path below is relative to it): the root of this repository

---------------------------------------------------------------------------
## 0. Rules (breaking any of these ruins the work or harms the user)
1. Edit only inside the root folder. Never touch other projects.
2. Do not stop, restart or change any Docker container or process you did not start. Never use ports 80, 8000, 8008, 5432, 7860, 5173, 8010, 8018, 5433. No sudo.
3. Timing runs need the GPU alone. Before and after each, run `nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader`. If any other process is listed, discard the timing.
4. Never run two GPU jobs at once when either one measures time. Quality-only runs may run in parallel (two at most).
5. Keep each command under 2 minutes (`timeout 115 ...`). Run longer work in the background and poll it.
6. Never change the reference renderer, the error formula, or a test set after seeing results. If you must, rerun **every** method.
7. Never write "first", "novel" or "beats SHaRC" anywhere unless Task 9 (search) and Task 2 (fair baseline) are both done and support it.
8. Post nothing online. Send nothing outside this machine.
9. Do not copy `external/`, `.venv/` or `src/denoise_dlssrr/logs/` into anything shared (licences; logs contain the user name).
10. Report what happened, including failures and skipped checks. A negative result is a valid result.

## 1. What this is, in plain words
256 small robot rooms (L-shaped corridors, a robot camera, sometimes a hidden person) are ray traced together.
Bounced light is expensive. Our method:
1. A network gets the simulator's **state** (lamps, room size, wall colours, person position) and outputs, per room, a 3x32 matrix `W0`.
2. A second small network maps each surface point to 32 numbers `phi`.
3. Bounced light at a point = `W0 @ phi` (times a material factor and a light-level factor).
4. **Memory:** trace some random light paths in the room. Solve a ridge regression for a correction `dW` to `W0` from the errors on those samples.
   Accumulate `A = sum phi phi^T` and `b = sum phi residual^T` across frames; reset them to zero when the room resets.
It is a linear-attention-style memory. **It is not a transformer. Do not call it one.**

The state omits furniture and clothing colours, so the memory has something real to fix.

## 2. What exists and what is true today
| File | What it is |
|---|---|
| `src/rtgi/fleet.py` | Random rooms. `Fleet(W, T, seed)`, `FleetGPU(W, (128,96)).load(f)`; `Fleet.state(t)` is W x 46 |
| `src/rtgi/fleet_arms.py` | `FleetPT`, `FleetSharc`, `run(arm, frames)`. `render mode` 0 = bounce then look up, 1 = look up at the visible surface, 2 = direct light only |
| `shaders/records.slang` | Traces paths and writes samples (24 floats each). Layout: p 0:3, world 3, n 4:7, rough 7, wo 8:11, vertex 11, kd 12:15, weight 15, f0 16:19, pad 19, indirect light 20:23, pad 23 |
| `src/rtgi/learn/model.py` | `LightModel`, `point_features` (54 numbers), `target()`, `demod()`, `scale()` |
| `src/rtgi/learn/data.py` | `Records`: endless training samples |
| `shaders/cache.slang`, `shaders/fleet.slang` | Already call `memEnter`, `cacheIndirect` for `ARM >= 3`; `shaders/memory.slang` **does not exist yet** |
| `shaders/mlp.slang` | fp16 MLP on cooperative vectors (leaky ReLU 0.01, same as PyTorch side) |
| `tests/proto_room.py` | The experiment that passed. **It does not save the model** |

Results so far (error = trimmed relative MSE of bounced light, lower is better; 256 unseen rooms, seed 4242, one training run):
state network alone 0.0267; with memory 0.0246 (8k samples per room), 0.0190 (32k), 0.0167 (131k).
Separate, on a different room set (seed 1): best SHaRC tried 0.083, state network 0.036. **SHaRC is not yet tuned, so no comparison may be claimed.**

## 3. Traps that will bite you
- `gpu.device(interop=True)` must be the **first** call that creates the device, or PyTorch sharing fails. `data.Records` does this; in your own scripts call it first.
- Cooperative-vector **float32** gradient accumulation returns garbage on this GPU. Use fp16 only (inference is fine).
- Mirrored rooms: the network works in a canonical frame: `p_c = ((p - origin).x * side, y, z)`, same for normals and view direction. See `canon()` in `records.slang`.
- The memory variant's own "state only" row is worse (0.034) than a separately trained state network (0.027). **Always compare against the separately trained one.**
- `outputs/fleet_test_a.npz` (seed 1) and `fleet_test_b.npz` (seed 4242) have been used to make choices. They are development sets. Final numbers need new seeds (Task 6).
- SharC entries survive between scenes. For a "reset" experiment create a new `FleetSharc` or clear its three buffers.
- Path tracing in `FleetPT` defaults to 8 bounces; references use 48. Set `render=dict(max_bounce=48, rr_start=5)` on **every** method that traces paths (also SHaRC `bounces`), or bias differs.
- The GPU clock idles at 208 MHz. Warm up (30+ frames) before timing; use medians.
- Shader compile warnings from SHaRC headers are harmless.

---------------------------------------------------------------------------
## Fixed conventions (apply to every task)
- **Never import** anything under `tests/`: those scripts train, render and overwrite files when imported. **Copy** the function you need into your module and pass `net`, `loglam`, the room index `w` and the mask as arguments.
- Resolution is `res=(128,96)`, 256 rooms; images are `(256, 96, 128, 3)`.
- Pixel mask: one `make_records` pass with `NV=1, grid=1, R=128*96`; a pixel counts if column 15 (weight) is > 0. `FleetArm.probe()` cannot give you this.
- Bounces: path-traced arms and references `render=dict(max_bounce=48, rr_start=5)`; SHaRC also `sharc=dict(bounces=48)`; records `gMaxB=32` (what the model was trained on; do not change it).

## Task 0. Safety net and sanity
```
cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)"  # the repository root
printf '.venv/\nexternal/\noutputs/\nsrc/denoise_dlssrr/logs/\n__pycache__/\n*.so\n' > .gitignore
git init -q && git add -A && git commit -qm baseline        # local only, never push
timeout 115 .venv/bin/python tests/validate_renderer.py
timeout 60  .venv/bin/python tests/check_ggx.py
timeout 60  .venv/bin/python tests/check_records.py
```
**Check:** first prints `ALL PASS`, second only `PASS` lines, third one `PASS` line. Commit after every task that passes.
**If it fails:** the environment changed. Run `bash scripts/setup_env.sh`, retry, else stop.

## Task 1. One shared evaluation module, and save the models
1. Create `src/rtgi/evalset.py` with: `make(seed)` writing `outputs/eval_<seed>.npz` (rooms `Fleet(256,64,seed)`, frame 30, `FleetPT` `render=dict(max_bounce=48, rr_start=5)`, keys `D`, `I` at 4096 samples, `I2` at 1024 samples with `seed_off=55`); `load(seed)`; and `rel(x, ref, mask)` copied **exactly** from `tests/proto_room.py` (`e = .01 * room mean of ref`, per-pixel mean over RGB, drop worst 0.1 %). `mask` is the pixel mask above; save it in the npz. Signature `make(seed, frame=30)`; files `eval_<seed>_f<frame>.npz`.
   For seed 4242 frame 30, copy `D`, `I`, `I2` from the existing `outputs/fleet_test_b.npz` instead of re-rendering.
2. Copy `tests/proto_room.py` to `src/rtgi/learn/train.py` with arguments `mode` (`state`|`memory`), `seed` (training seed: `torch.manual_seed(seed)` and `seed0 = 30_000 + 1000*seed`), `seconds`. At the end save `dict(sd=net.state_dict(), kw=ck["kw"], loglam=loglam.detach())` to `outputs/model_<mode>_<seed>.pt`. It still starts from `outputs/proto_state.pt`.
3. Train `state` and `memory` for seed 0, 42 s each, and evaluate on seed 4242.

**Check:** state-only error 0.022 to 0.032; memory at 32k samples 0.015 to 0.023; memory at 32k at least 25 % below the separately trained state-only.
If `outputs/proto_state.pt` is missing, recreate it first: `.venv/bin/python tests/proto_state.py '{"secs":40}'`.
**If it fails:** diff your script against `tests/proto_room.py`; you changed something. Restore and retry once.

## Task 2. Make the baselines fair (do this before building more)
New script `tests/tune_baselines.py`, on eval seed 4242, mode 1 and mode 0, all with 48-bounce settings.
You may copy the list of methods from `tests/baselines_static.py`, but **not** its rooms (seed 1), reference file, mask or sample count: use `evalset.load(4242)`.
Sweep SHaRC: `voxel` {0.3, 0.4, 0.6, 1.0, 1.5}, `tile` {1, 2, 4}, `accum_frames` {30, 60, 120} with `stale_frames` = max(32, accum), `jitter` {0, 0.5, 1}.
Do not run the full grid: start at (0.3, 2, 30, 1.0), change one setting at a time, keep the best, repeat until nothing improves.
Run 200 frames at frame 30 (`fleet_arms.run(x, [30]*200)`) before scoring. Also score path tracing at 1, 4 and 16 samples.
Save every trial to `outputs/tune_baselines.csv` (settings, error, brightness, ms).
**Check:** for the best SHaRC, moving `voxel`, `tile` or `accum_frames` one step further does not improve it (or you reached the end of a list: extend the list). Brightness within 0.9 to 1.1; if not, say so in the report.

## Task 3. Memory in the renderer, PyTorch version (correctness first)
Do **not** write shader code yet. New file `src/rtgi/memory_arm.py`:
- per frame: get visible-surface records with `records.slang` (`NV=1, grid=1, R=128*96`), one per pixel, in pixel order;
- get context records with `NV=2, grid=0, R=<paths per room per frame>`, new `gSeed` every frame;
- `A = g*A + phi.T @ phi`, `b = g*b + phi.T @ (target - phi @ W0.T)` per room (mask weight 0), `g` = forget factor, start 1.0;
- `dW = solve(A + diag(exp(loglam) + 1e-3), b).T`; bounced light = `clamp((phi @ (W0+dW).T), 0) * demod(kd, f0) * scale(state)`;
- image = direct light from `FleetSharc`/`FleetPT` mode 2 + bounced light.
Use `outputs/model_memory_0.pt` (load `sd` **and** `loglam`). `accumulate()` and `solve()` take `net` and `loglam` as arguments.
`A` and `b` come from the context records only, both vertices; never from the visible-surface records. Records use `gMaxB=32`, as in training.
**Check:** with 6144 paths per room per frame, `g = 1`, after 3 frames at frame 30 the error on seed 4242 is within 10 % of the Task 1 memory number at 32k samples; with context switched off it equals **that same model's** own "state only" row within 3 % (about 0.034, not the 0.027 of the separate state model).
**If it fails:** usual causes, in order: records not in pixel order; `weight` not masked; `W0` used for residual differs from `W0` used for output; `scale`/`demod` applied twice or not at all.

## Task 4. Memory in the renderer, shader version (for honest timing)
1. Write `shaders/memory.slang` with `memEnter(w, origin, side)`, `cacheCell`, `cacheQuery`, `cacheIndirect`. Port `point_features` **line by line** from `model.py`. Order (54): clamp(q,-4,6)/2 (3), a (2), n (3), wo (3), rough (1), **f0** (3, record columns 16:19; **not** kd), reflected*(1-rough) (3), for k in 0..2: sin(pi 2^k u)(5), cos(pi 2^k u)(5), then person terms (6). `u` = (q.x/2, q.y/2, a.x, a.y, q.z/2) using the **unclamped** q. With `w1 = s[0]+1`, `w2 = s[1]+1`, `h = s[2]+2.7`: `q = (x/w1, 2y/h - 1, z/w2/2 + 0.5)`, `a = ((x-w1)/5, z/5)`. State indices are the `S_*` constants in `model.py`; bind `gState`.
2. Trunk = `nnForward` from `mlp.slang` with `NN_IN=54, NN_W=64, NN_H=2, NN_OUT=32`. Load **all** weights and biases of `trunk.0`, `trunk.2`, `trunk.4` from the checkpoint. `Neural.setup()` in `src/rtgi/arms.py` only shows the blob layout and the `convert_coop_vec_matrices` call:
   it writes random weights with 3 outputs and a bias hack, so do not reuse it. Build `NN_OFFSETS` and `NN_GRAD_OFFSETS` for the 32-output shape.
3. Compute `(W0 + dW) * scale(state)[:,None,None]` (256 x 3 x 32) in PyTorch and upload it once per frame. The shader then does `L = max(W @ phi, 0) * demodFactor(s)`.
4. Add `class FleetMemory(FleetArm)` with `arm = 3`, mode 1, and a flag `memory=False` that keeps `A = b = 0`. With the flag off and `model_state_<seed>.pt` it **is** the "state network" method.
   (`fleet.slang` already calls `memEnter`; `cache.slang` only includes the file.)
**Check (parity):** for the same pixels, shader bounced light and PyTorch bounced light differ by less than 2 % mean relative difference, and error on seed 4242 changes by less than 5 %. Test a mirrored room (`side = -1`) separately.
**If it fails:** write `phi` (or the 54 features) from the shader to a buffer and compare column by column with PyTorch.
5. Optional speed-up, only after parity: retrain with at most 48 trunk inputs (drop one sine octave) and width 48; keep it only if error rises less than 5 %.

## Task 5. Timing
Measure per frame, separately, GPU ms of: scene rebuild, render, context tracing, accumulate (`A`,`b`), solve, branch network, buffer copies. Use `gpu.Timer` for Vulkan passes and `torch.cuda.Event` for PyTorch.
30 warm-up frames, then median of 60. Also report wall-clock frames per second of the whole loop (it includes Vulkan/PyTorch syncs).
**Check:** sum of parts within 15 % of wall-clock time per frame. If not, the missing time is synchronisation: report it, do not hide it.
**If accumulate is the largest cost:** move it to a compute shader with atomics, or use fewer context paths. Re-check parity.

## Task 6. The main result: error against frames since reset, equal GPU time
- New eval seeds **9001, 9002, 9003** (never used before). Training seeds 0, 1, 2.
- Methods: path tracing, tuned SHaRC (Task 2 settings, frozen), state network, state + memory.
- At each budget (3, 6, 12 ms per frame, everything included) find each method's samples or paths by bisection on the median of 60 timed frames, timed as in Task 5 (path tracing: `spp`; SHaRC: `spp`, then `tile`; memory: context paths per room, then `spp`). Allowed error in achieved time: 5 %.
- Start all memories and caches empty; advance through frames 0..63 of the episode; score at frames 1, 2, 4, 8, 16, 32, 63 against a 4096-sample reference of **that same frame** (`evalset.make(seed, frame)` for each).
  A method that cannot reach a budget even at its minimum is reported as "does not fit".
- Tune `g` in {1, 0.95, 0.9, 0.8} on seed 4242 only, then freeze.
- Output `outputs/reset_curve.csv` and `outputs/reset_curve.png` (log error, frames since reset, one panel per budget, min-max band over seeds).
**Check:** reference noise (from `I2`) is at least 3 times smaller than the smallest reported error; if not, use more reference samples.
**Verdict rule:** memory "wins" a point only if it is lower than **both** tuned SHaRC and the state network by at least 10 % for all three training seeds. Report every point, wins and losses.

## Task 7. Robot test
- Question: with which renderer's training images does a "person coming round the corner" detector work best on path-traced images?
- Label per frame: 1 if `Fleet.kind == 0` (approaching), the person is **not yet** directly visible (`gSeen == 0` so far), and will be within 2 s (30 frames); else 0. Frames where the person is already visible are excluded.
  `gSeen` is cleared every frame and only counts the current one: first render frames 0..63 of the episode, read `seen_np()` in `on_frame`, and compute "visible so far" and "visible within 30 frames" from that array. Drop frames after 33 whose person has not appeared by frame 63 (unknown label).
- Detector: small CNN (under 200k parameters) on the current frame and its difference to the frames 4 and 12 before. One architecture, one training budget, for all renderers.
- Camera model for every image, train and test: copy `camera()` from `tests/corner_go_no_go.py` (shot noise, read noise, 8 bit).
- Test set: 512 episodes, rooms never used elsewhere, path traced with 256 samples per pixel, 48 bounces.
- Train one detector each on: direct light only, path traced 1 sample, tuned SHaRC, state+memory. Three seeds.
- Report: warning time before direct visibility, and share of episodes warned, at 5 % false alarms.
**Check:** direct-only must do clearly worse than the path-traced test itself allows. If direct-only already matches the others, report that bounced light did not matter here. Do not adjust rooms until it does.

## Task 8. Clip and post (only after Tasks 6 and 7)
**Audience: everyone, not only robotics or graphics people.** The message: this one result needs several fields working together.
A reader with no background must follow it. No unexplained words (say "simulated camera", not "sim sensor"; explain "ray tracing" in one line).

Clip, 40 to 60 s, 1920x1080, H.264, readable with sound off:
1. Hook: a robot at a blind corner brakes for a person it cannot see yet. Caption: "The wall told it."
2. "Physics": light bounces; a hidden person changes the light on a wall (amplification factor written on screen).
3. "Graphics": ray tracing simulates those bounces; many robot rooms at once.
4. "Machine learning": a network guesses the bounced light, a small memory corrects it from a few traced rays.
5. "Statistics": the correction is one regression solve; more rays, less error (the reset curve, drawn simply).
6. "Robotics": the detector result against direct light only.
7. End card: the five fields together, and "All in simulation."

Also write `docs/THREAD.md`: 6 to 8 short posts following the same order, one picture or clip per post, plain words, every number copied from a file in `outputs/`, and one post on what did **not** work or is not yet shown.
Name the fields only where the work really uses them. Show losses as they are. Do not claim "first".
Save the clip to `outputs/clip.mp4`, give both to the user, and do not post anything.

## Task 9. Finish the prior-art search, before any claim
Read in full, not the abstract: arXiv 2510.18189, 2610.32075, 2606.30380, https://wylighting.github.io/lightformer, arXiv 2203.08272.
Search also: "meta-learned radiance cache", "in-context neural rendering", "test-time adaptation global illumination", "ALPaCA/ridge regression rendering", "batch renderer shared radiance cache".
Write `docs/PRIOR_ART.md`: each work, what it does, how ours differs. Credit ALPaCA (arXiv 1807.08912) and R2D2 (arXiv 1805.08136) for the closed-form correction.

If you have no web access, do not guess: tell the user Task 9 is not done and leave all novelty claims out.

## Stop and ask the user when
- tuned SHaRC matches or beats state+memory at equal time (then the honest story changes);
- shader parity cannot be reached after two attempts;
- a task needs sudo, another container, or anything outside the root folder;
- someone else is using the GPU for a long time;
- you find published work that does the same thing.

## What to report after each task
Three lines: what ran, the numbers, pass or fail. Add them to `docs/STATUS.md`.
