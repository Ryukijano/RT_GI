# Adversarial review: one memory per lamp

Read-only code and CSV review, 26 Dec 2026. No GPU runs. "Inferred" means argued from code and not measured.
Frame numbers fN are from outputs/headroom.csv, outputs/seeds.csv and the kitchen CSV.

## Verdict
No fatal bug found in the energy sum or the keys. The speed-of-recovery result is real against unmodified SHaRC,
but the headline gap is mostly the baseline's stale data. The fair gap, against no cache, is much smaller.

## High
1. **Missing baseline: clear SHaRC when the lamps change.** tests/headroom.py:17-27, tests/seeds.py:22.
   Our method is told the exact lamp strengths (pt_common.slang:107). SHaRC is not told anything. A simulator that knows
   its lamps can also clear the cache on the switch. Inferred: that would start near "no cache" (f1 0.065), not 596.
   Affects page line 103 (heading), 91 ("nothing has to be relearned"), 125 ("did not close the gap").
2. **"No cache" explains most of the headline when the sun goes.** seeds.csv f1: SHaRC 554-628, no cache 0.063-0.067,
   ours 0.044-0.045. f64: 0.029 against 0.027. Cost 3.79 against 4.01 ms. The cache-specific gain is about 1.5x at f1 and
   8% at f64. When the sun returns it is stronger: f1 0.20 against 0.038 (5x), f64 0.0226 against 0.0206.
   Affects line 103, and line 124, which admits this only for steady light.
3. **Kitchen wording is too kind.** Sun returns, f64: ours 0.300 is the worst, SHaRC 0.248, no cache 0.181; f32 ours 0.267,
   SHaRC 0.182, no cache 0.164. One seed, grainy reference. Sun goes: no cache 0.052 beats ours 0.056.
   Affects line 121 ("no method was clearly better"; "the gain held", which is only against SHaRC).

## Medium
4. **No cache is cut at 8 bounces; the reference uses 48.** arms.py:6, headroom.py:33. No cache loses the tail energy,
   cached arms recover it, and the "ceiling" uses 24. This favours both caches over no cache. Affects the chart (104).
5. **The metric cannot resolve small gaps.** Ours beats the 32-sample "ceiling" at f96 (0.0262 against 0.0284, sun goes) and
   at f1 (0.041 against 0.059, sun returns). So Ray Reconstruction bias sets the floor. Differences near 0.002 are not
   evidence of better light. Day "settled" for ours (0.0343) is worse than no cache (0.0280). Affects 103-104, 124.
6. **relMSE divides by a dark image.** metrics.py:8-9: eps is 1% of the mean reference. Evening is dark, so stale daylight
   gives about 600; the same SHaRC delay in the other direction gives 0.39 at f1. The size of the number reflects the
   metric's asymmetry as well as the lag. page/data.js holds only the sun-goes curves (no cache included). Affects 104.
7. **Camera and robot are frozen in the test.** headroom.py:28,56,59. Temporal reconstruction gets ideal history, and new
   cache cells are never needed. Affects 103 and the robotics sentence at 115.

## Low
8. **Other lamps become transparent in group paths.** pt_common.slang:96,156. In the real render a path that meets the front of
   any lit lamp stops; a group path for lamp i passes through lamp j and collects the wall behind it. The sum therefore
   counts a little extra light. Inferred small (0.24 m quads). Affects 91 and 111 ("simply adds") as implemented.
9. **Integer truncation is applied per group.** SharcCommon.h:494 truncates sample * 1000. Four weak parts lose more than one
   mixed value; the sky group (nominal 1, pt_common.slang:105) is most exposed. A dark bias, not measured.
10. **Each group gets a quarter of the update paths.** sharc_update.slang:129. Same total budget, so fair, but steady noise per
    group is higher and grows with lamp count. Line 122 mentions only lookups, not slower learning.
11. **`cacheQuery` leaves a partial sum in L when it returns false.** cache.slang:96-100. Harmless today: both callers check
    the result (render.slang:51, paths.slang:54). Set L = 0 before returning.

## Checked and fine
- Keys: the voxel is 2^level / 35, so the largest shift (768) is 13,440 cells at level 1, inside the signed 17-bit +-65,536.
- Level: camera and surface shift together, so distance is unchanged. 256 * 35 / 2^level is an integer up to level 8, so
  the grids line up. Rounding at 768 is about 6e-5, just under the 1e-4 position bias.
- Overlap of groups needs geometry over 256 units tall. Adjacent-level blending, which the shift would break, is off for ours
  (arms.py:205); the camera is still, so this does not affect the comparison.
- Overflow: u32 at scale 1000 holds a sum of 4.3 million per cell per frame. Unlikely here, not measured.
- Missing entry in one group: the whole lookup fails and the path continues, so no light is dropped.
- Off lamps have strength 0 and are skipped. Lamp choice probability in group mode is 1, matching sampling and MIS.
- Seeds: all methods get the same seed (seeds.py:25). Three seeds share one scene, one view and one jitter sequence.

## Not checked
RTXPT 1.9 default values against its source; actual cell occupancy.

## Do first
Run "SHaRC, cleared on switch" and "no cache, 24 bounces" in both directions, three seeds. Plot both directions.
