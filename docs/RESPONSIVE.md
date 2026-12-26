# SHaRC responsive mode: why it seemed not to settle

**Cause: a stale reference image, not the SHaRC hookup.** `tests/responsive.py` scored against `outputs/room_truth.npz` (written 22:35).
The code was rewritten at 22:44 and responsive mode was first scored after that. The evening image rendered by today's code differs
from the stored one: relMSE 1.34 between the two references, with 2.9 % of pixels off by more than half. The means agree to 0.2 %.
What changed the image between 22:35 and 22:44 was not traced. The old 0.023 came from runs before the change.

Evening, 60 settled frames, relMSE after reconstruction (one run each, 26 December 2026):

| Method | Stored reference | Fresh reference (1536 samples) |
|---|---|---|
| No cache | 0.5444 | 0.0284 |
| SHaRC, normal | 0.3736 | 0.0342 |
| SHaRC, responsive, 4 frames | 0.3812 | 0.0336 |
| SHaRC, responsive, 1 frame | 0.2692 | 0.0676 |

Every method fails against the stored file, including the one with no cache.

Day to evening switch, fresh reference, resampling on:

| Frames after the switch | 1 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|
| SHaRC, normal | 588.7 | 560.3 | 503.0 | 48.2 | 4.91 | 0.686 |
| SHaRC, responsive, 4 frames | 576.0 | 509.7 | 18.3 | 2.40 | 0.197 | 0.045 |

So responsive mode works and recovers faster than normal SHaRC. It is a baseline to beat, not a broken one.

## Change
`tests/responsive.py` now renders its own reference. No shader and no file in `src/` was changed, so other modes are untouched.
The edited script itself has not been run end to end; the numbers above come from a scratch script with the same steps.

## Integration read against SHaRC 1.8.3: no fault found
- The accumulation buffer is cleared before every update, as the guide requires, because resolve no longer clears it.
- The responsive flag is passed on each hit and miss call. Capacity 2^22 fits the 26 index bits.
- Emissive and demodulation are passed the same way as in normal mode.

## Still open
- Day state (0.8073 in the old log) and evening to day were not rescored with a fresh reference.
- `tests/seeds.py` loads the same stored file: any run after 22:44 is invalid. `outputs/responsive.log` is invalid.
- Regenerate `outputs/room_truth.npz` and rerun every method in `tests/headroom.py` before comparing numbers across the change.
