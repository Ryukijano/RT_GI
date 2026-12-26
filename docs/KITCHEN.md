# Kitchen light-switch test

Script: `tests/kitchen_test.py`. Scene: `src/rtgi/kitchen.py`. Numbers: `outputs/kitchen_v2.csv` (`outputs/kitchen.csv` is the older run, with the old lamps and a 1024-sample reference; the two are not directly comparable).

60 warm-up frames, then the light changes. Error is relative MSE against the reference with the worst 0.1% of pixels dropped. Lower is better. 1920x1080 output, 1 sample per pixel, one run per row (no repeated seeds).

## Sun off, lamps only (0->1)

| Method | Frame 1 | Frame 8 | Frame 32 | Frame 64 |
|---|---|---|---|---|
| No cache | 49.5 | 2.22 | **0.077** | **0.060** |
| SHaRC (RTXPT 1.9) | 44.9 | 13.8 | 3.66 | 1.72 |
| Ours: one memory per lamp | **23.6** | **0.508** | 0.079 | 0.067 |

## Sun returns (1->0)

| Method | Frame 1 | Frame 8 | Frame 32 | Frame 64 |
|---|---|---|---|---|
| No cache | 0.256 | 0.140 | **0.093** | **0.092** |
| SHaRC (RTXPT 1.9) | 0.287 | 0.182 | 0.105 | 0.143 |
| Ours: one memory per lamp | **0.245** | **0.128** | 0.163 | 0.181 |

## Where our method does not win

- When the sun returns, ours is the worst of the three at frames 32 and 64: about twice the error of using no cache.
- When the sun goes, no cache is slightly better than ours at frames 32 and 64.
- After the warm-up, before any switch, no cache is also best: 0.178 against 0.263 (ours) in the day, 0.047 against 0.058 in the evening.
- Ours leads only in the first frames: at frame 8, 4.4 times lower error than no cache when the sun goes, but only 8% lower when it returns.

## Why the error rises after the sun returns

There is one measured cause and one likely one.

1. **Noisy reference.** With 4096 samples, the no-cache rise disappears (0.093 to 0.092; it was 0.164 to 0.181 before). The lamps moved in the same rerun, so the reference is the likely cause, not an isolated one. Even now the day reference has an estimated error of 0.056 (evening 0.027), from the difference between two independent 2048-sample halves. That is a large part of the no-cache score, so small differences between methods in the day are not reliable.
2. **Both caches become too bright in dark areas.** This is what remains. Brightness of the darkest quarter of the picture, divided by the reference:

| Method | Frame 8 | Frame 32 | Frame 64 |
|---|---|---|---|
| No cache | 0.77 | 0.94 | 1.01 |
| SHaRC | 0.65 | 1.01 | 1.21 |
| Ours | 1.05 | 1.27 | 1.32 |

The picture brightens after the switch. No cache stops at the right level; the caches go past it. Error falls while they approach the reference and rises once they pass it. Ours fills faster, so it passes sooner. At frame 64 the darkest quarter holds half of our error, and the largest increases are around the kitchen island front and the wall and cabinets beside the window.

Fireflies are not the main cause: the worst 1% of scored pixels hold 21% of our error at frame 64. All methods use the same Ray Reconstruction and no cache does not overshoot, so Ray Reconstruction alone does not explain it. Exposure is not involved: scores use linear values.

Not proven: why the caches are too bright. Light leaking between surfaces that share a cache cell is the likely reason, since the sun arrives through one window beside dark areas. Test it by repeating with smaller cells and checking whether 1.32 falls.

## Scene changes

- Both lamp quads moved from y = 2.16 to 2.26. The shade rims are at 2.185, so the squares are now hidden.
- The bulb meshes are removed, because they fill that space and would block the light.
- References are cached in `outputs/kitchen_truth.npz` as two halves and rebuilt if the lamps or sample count change. Other geometry changes need the file deleted by hand.
- Scored frames are in `outputs/kitchen_frames.npz`.
