# Protocol (written 25 Dec 2026, before any comparative error was measured)

**Question.** When does a radiance network trained during rendering beat a spatial hash grid at equal GPU time?

**Machine.** DGX Spark, GB10, driver 580.173.02, Vulkan through SlangPy 0.43.1. Verdicts hold for this GPU only.

## Arms
| Arm | Cache | Settings |
|---|---|---|
| `none` | none | path tracing, 8 indirect bounces, Russian roulette |
| `sharc-default` | SHaRC 1.8.3, unmodified headers | exactly RTXPT 1.9's defaults |
| `sharc-tuned` | same | best of a fixed number of trials on the tuning scenes |
| `neural` | own NRC-style cache: hash encoding + small fp16 MLP, trained online | best of the same number of trials on the tuning scenes |

Shared by all arms: surfaces, lights, random number generator, light sampling, BSDF sampling, the ray-cone rule that decides when a path may end in the cache (RTXPT 1.9's), demodulation formula, resolution. The neural arm is not NVIDIA's NRC; that library has no Linux build.

## Scenes
- Tuning: `diffuse_room` (Lambertian, indirect only), `glossy_gallery` (view-dependent second hits), `thin_partitions` (2 cm walls, louvres).
- Held out: `warehouse` (60 x 40 m, many boxes) and one public asset. Never used to choose a setting.

## Lighting
- **Static**: 300 warm-up frames.
- **Step**: after warm-up the light jumps to another place and stays.
- **Moving**: the light travels continuously; one frame is 1/60 s.

## Equal time
- Time is GPU time from timestamps: cache upkeep (update + resolve, or update + training + optimiser) plus the image pass. The denoiser costs the same for every arm and is left out.
- 1920 x 1080. Budgets 2, 4, 8 and 16 ms. Samples per pixel may be fractional (random rounding per pixel), so each arm is set to spend the budget; achieved time must be within 3 %.
- An arm that cannot give 1 sample per pixel inside a budget does not run at that budget.
- Arms are interleaved in one process after the clock has settled. No other GPU work may run. Medians are used.

## Errors
- `raw`: relative MSE of the frame, worst 0.1 % of pixels dropped (untrimmed also saved).
- `denoised`: the same after a temporal denoiser fed the frame sequence. **This is the primary metric**, because it is what a viewer sees.
- `cache`: error of a many-sample image that reads the frozen cache, on 4 x 4 pixel blocks. Isolates bias and lag of the cache from sampling noise.
- Each is given for the whole image and for indirect light only. Reference: no cache, 64 bounces, two independent halves; their difference gives the noise floor, which is subtracted from `cache`.

## Verdict per cell (scene x lighting x budget)
- At least 5 seeds; a seed changes the random numbers and the network initialisation. Compare `neural` with `sharc-tuned` through the ratio of errors, paired by seed.
- **Win**: upper end of the 95 % interval of the ratio is below 0.95. **Loss**: lower end above 1.05. Otherwise **tie**.

## Stop rule
If `neural` has no win in `denoised` on any cell, the answer for this GPU is that the hash grid wins, and the work stops there except for one check: a network trained for thousands of frames on a static scene. That check says whether the loss is due to capacity or to training speed.
