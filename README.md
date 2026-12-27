# One memory per lamp

**[Comparison page with the lamp mixer and recovery curves](https://ryukijano.github.io/RT_GI/)** · [Video](outputs/light_memory.mp4)

A path-traced living room with a walking Spot robot, rendered on a DGX Spark. Each frame is traced at 960x540 with one sample per pixel, uses NVIDIA's SHaRC radiance cache for bounced light, and is reconstructed to 1920x1080 by DLSS Ray Reconstruction.

A normal cache stores the sum of all light. When a lamp goes out, the old light has to fade from that sum. Here the cache keeps a separate memory for each light (sun, ceiling lamp, floor lamp) and one for the sky. Light adds up, so switching a lamp rescales its memory instead of relearning the room.

## Results

Error is relMSE against a converged path trace; lower is better. `0->1` is day to evening (the sun goes), `1->0` is evening to day. SHaRC runs with RTXPT 1.9's settings.

**Living room**, mean of three random seeds (`outputs/seeds.csv`):

| Switch | Method | f1 | f4 | f8 | f16 | f32 | f64 |
|---|---|---|---|---|---|---|---|
| 0->1 | No cache | 0.0650 | 0.0420 | 0.0364 | 0.0325 | 0.0300 | 0.0290 |
| 0->1 | SHaRC | 596.2 | 567.8 | 508.3 | 45.23 | 4.848 | 0.6893 |
| 0->1 | One memory per lamp | **0.0446** | **0.0330** | **0.0300** | **0.0282** | **0.0271** | **0.0267** |
| 1->0 | No cache | 0.1973 | 0.1093 | 0.0695 | 0.0419 | 0.0273 | 0.0226 |
| 1->0 | SHaRC | 0.3910 | 0.3261 | 0.2689 | 0.1898 | 0.1010 | 0.0492 |
| 1->0 | One memory per lamp | **0.0385** | **0.0305** | **0.0264** | **0.0234** | **0.0215** | **0.0206** |

A fairer opponent wipes SHaRC at every switch, which a simulator that knows its lamps could do (`tests/fair_baselines.py`, mean of 2 runs). At f1 / f8 / f64 it scores 0.088 / 0.053 / 0.033 when the sun goes and 0.070 / 0.048 / 0.025 when it returns. One memory per lamp is still ahead.

**Kitchen**, one run, repaired scene and 4096-sample reference (`outputs/kitchen_v2.csv`, `docs/KITCHEN.md`; the first attempt is `outputs/kitchen.csv`). Our method leads only in the first frames. When the sun returns it ends worst, because dark areas become too bright. The cause is open.

| Switch | Method | f1 | f8 | f32 | f64 |
|---|---|---|---|---|---|
| 0->1 | No cache | 49.53 | 2.218 | 0.07747 | 0.06045 |
| 0->1 | SHaRC | 44.86 | 13.78 | 3.656 | 1.715 |
| 0->1 | One memory per lamp | 23.62 | 0.5082 | 0.07902 | 0.06701 |
| 1->0 | No cache | 0.2563 | 0.14 | 0.09289 | 0.09157 |
| 1->0 | SHaRC | 0.2871 | 0.1821 | 0.1048 | 0.1427 |
| 1->0 | One memory per lamp | 0.2451 | 0.1283 | 0.1627 | 0.1809 |

The kitchen does not repeat the living-room win. When the sun goes, one memory per lamp beats SHaRC at every frame but ends level with no cache. When the sun returns, it is best only up to f8 and ends worst.

Frame labels differ: `f1` is the second frame after the switch in the living room, and the first in the kitchen.

**GPU time.** In `outputs/headroom.csv`, one memory per lamp takes 4.01-4.05 ms per frame, against 3.70 ms for SHaRC (8-9% more). In the clip render (`outputs/show/show.json`) the stage medians add up to 4.06 ms against 3.38 ms (20% more).

## Set up

Needs Linux, an NVIDIA RTX GPU, CUDA in `/usr/local/cuda` (or `CUDA_HOME`), Python 3.12, `uv`, `g++`, `git-lfs` and `ffmpeg`. Only tested on a DGX Spark (GB10, aarch64).

```bash
scripts/setup_env.sh              # .venv, plus SHARC, RTXNS, RTXGI and DLSS in external/
src/denoise_dlssrr/build.sh       # libdlssrr_cuda.so
scripts/fetch_assets.sh           # rooms and Spot in external/assets/ (about 650 MB)
mkdir -p outputs/show
```

## Reproduce

Run from the repository root, in this order.

| Command | Writes |
|---|---|
| `.venv/bin/python tests/check_pipeline.py` | correctness gate: fails on black, flat, NaN or stale output, and on a lost light-switch regression |
| `.venv/bin/python tests/headroom.py` | `outputs/headroom.csv` (all variants, GPU time), `outputs/room_truth.npz` (references) |
| `.venv/bin/python tests/seeds.py` | `outputs/seeds.csv`; needs `room_truth.npz` |
| `.venv/bin/python tests/kitchen_test.py` | `outputs/kitchen.csv`, `kitchen.png`, `kitchen_day_ref.png` |
| `.venv/bin/python scripts/render_show.py` | `outputs/show/show.mp4` (SHaRC on top, ours below), `show.json` (timings) |
| `.venv/bin/python scripts/make_clip.py /path/to/FamiljenGrotesk.ttf` | `outputs/light_memory.mp4`; needs `show.mp4` and the variable-weight font |
| `.venv/bin/python scripts/page_data.py` | `page/data.js`; needs `seeds.csv` |

## Files

| Path | Contents |
|---|---|
| `src/rtgi/viewer.py` | Frame loop: render, then Ray Reconstruction |
| `src/rtgi/arms.py` | Rendering methods and cache settings; `light_groups=4` turns on one memory per lamp |
| `shaders/cache.slang`, `shaders/sharc_update.slang` | Cache lookup and update, including the per-light groups |
| `src/rtgi/living_room.py`, `src/rtgi/kitchen.py` | Rooms, lights and the clip's lighting cues |
| `src/rtgi/assets/` | glTF loader; Spot's meshes and walk |
| `src/rtgi/gpu.py`, `src/rtgi/scene.py`, `src/rtgi/metrics.py` | Device and buffers, scene description, relMSE and tone mapping |
| `src/denoise_dlssrr/` | CUDA wrapper for DLSS Ray Reconstruction |
| `page/` | Web page with the lamp mixer and recovery curves |
| `docs/` | Experiment notes, reviews and the project history, including the earlier neural-cache and robot-fleet line (removed in favour of this design; see git history) |

## Known limits

- One GPU, two rooms, one camera per test. The kitchen has one seed.
- There are four groups: three lights and the sky. More lights need more groups, and each group gets a smaller share of the update paths.
- A light can only be rescaled if its position and shape stay the same. Moving lights and moving objects still have to be relearned.
- One memory per lamp also turns off SHaRC's blending between adjacent cache levels, so the comparison changes two things.
- The kitchen drops its glass, and both rooms use neutral roughness and metalness textures.

## Licences and credits

The repository code is Apache-2.0 (see `LICENSE`). Downloaded code and models are not redistributed here.

- Living room: Jay-Artist, CC BY 3.0. Kitchen: Jay-Artist ([Blend Swap 5156](https://blendswap.com/blend/5156)), CC BY, modified by Kate Anderson. Both come from [RTXPT-Assets](https://github.com/NVIDIA-RTX/RTXPT-Assets); see its `ArtLicenses.txt`.
- Spot: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), BSD-3; licence in `external/assets/spot/LICENSE`.
- [SHaRC](https://github.com/NVIDIA-RTX/SHARC) and [DLSS](https://github.com/NVIDIA/DLSS): NVIDIA, under the licences in `external/SHARC/` and `external/DLSS/`.

The living room was adapted from the version at https://casual-effects.com/data/ (Morgan McGuire's archive).
