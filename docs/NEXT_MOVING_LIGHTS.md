# Next step: lamps, robots and furniture that move

Status: design from reading the code. Nothing here has been run. Numbers marked "target" are proposals.

## What happens today

- Group 0 is the sky and group i + 1 is lamp i, each stored at nominal strength (`kLightGroup`, `groupStrength()` in `pt_common.slang`).
- `groupOffset()` in `cache.slang` separates groups by shifting the key 256 units in y per group.
- `sharc_update` gives each path one group in a fixed rotation. At 960x540 with 4-pixel tiles that is 32,400 paths per frame, so 8,100 per group with 4 groups.
- When a lamp moves, only its own group is wrong. Three things keep the old light alive:
  1. The average covers 10 frames (`accum_frames`).
  2. Update paths end in the group's own old entries (cache resampling), so old light is fed back.
  3. Entries that get no new samples keep their value for 64 frames (`stale_frames`).
- When a robot or a table moves, every group can be wrong, but only near the object and its shadow.

## Options

| Option | Speed of forgetting | Weak point | Verdict |
|---|---|---|---|
| Short window for the moved group | With window 1, `SharcResolveEntry` keeps the old mean at the weight of one average frame. The old part roughly halves per frame that has samples | Never a full reset; does nothing for entries without samples; fails if resampling stays on | Use while a lamp moves slowly |
| Shift the group's key offset | Immediate | Old entries stay in the table up to 64 frames; a lamp that moves every frame fills it; uses up key range | Reject |
| Clear the group in place during resolve | Immediate, and the hash slots are reused | Cold start: lookups fail until new samples arrive, so paths run longer | Use for jumps |
| Most update paths to the moved group | Does not forget by itself; lowers noise after forgetting | Other groups refresh more slowly for those frames | Use with either of the above |
| Compare new samples with the stored value, per voxel | A few frames, only where light changed | Noisy samples cause false alarms | Second step, for robots and furniture |

**Recommended:** clear in place for jumps, window 1 for slow motion, no resampling in the moved group, and half of all update paths for 8 frames. This needs no SDK edit.

## Implementation, step 1: moving lamps

### `src/rtgi/arms.py`

1. Add to `SHARC`: `move_reset=1, move_frames=8, move_jump=0.25`.
2. In `Arm.step`, set `self.phase = phase` before calling `self.update`.
3. Add `Sharc._moved_groups(self)`:
   - Read the lamps with `self.sg.scene.lights(round(float(self.phase), 6))`, as `gpu.py` does.
   - Compare each lamp's position and two edge vectors with the previous frame. Ignore strength and colour. Check the exact field names in the scene code first.
   - Moved further than `move_jump` scene units: add the group's bit to `clear`. Any movement at all: set `self.hot[group] = move_frames`.
   - Return `clear, hot_mask`, then reduce each positive counter by one. The first frame returns 0, 0. Lamp i is bit i + 1.
4. In `Sharc.update`, when `light_groups > 0`, pass `gShClearMask` and `gShHotMask`. Assert `light_groups <= 32`.

### `shaders/cache.slang`

Add, inside `#if LIGHT_GROUPS`, the inverse of `groupOffset()`:

```
int groupOfKey(HashGridKey key)
{
    int y = int((key >> HASH_GRID_POSITION_BIT_NUM) & HASH_GRID_POSITION_BIT_MASK);
    y = (y << (32 - HASH_GRID_POSITION_BIT_NUM)) >> (32 - HASH_GRID_POSITION_BIT_NUM);
    uint level = uint((key >> HASH_GRID_LEVEL_BIT_OFFSET) & HASH_GRID_LEVEL_BIT_MASK);
    return int(round(float(y) * HashGridGetVoxelSize(level, shGrid()) / 256.f));
}
```

This holds while scene heights stay within 128 units and y does not wrap. y has 17 signed bits, so the finest voxel size limits the number of groups.

### `shaders/sharc_update.slang`

1. Add `uniform uint gShClearMask; uniform uint gShHotMask;`.
2. In the non-fleet `sharc_update`, after the rotation picks `kLightGroup`: if `gShHotMask != 0` and `rng.next() < 0.5`, pick a hot group instead (the k-th set bit, k random). Then set `gShOffset`. This adds no bias, because each entry divides by its own sample count.
3. In `updatePath`, change the random number passed to `SharcUpdateHit`. For a hot group pass `8.f`; otherwise pass `rng.next()`. SHaRC computes `round(lerp(2, 3, 8)) = 10`, which is above the maximum path length of 3, so resampling is skipped.
4. In `sharc_resolve`, before `SharcResolveEntry`, when the key is not empty:
   - `g = groupOfKey(gShHash[tid.x])`
   - bit g in `gShClearMask`: `gShResolved[tid.x] = SharcZeroPackedData()`
   - bit g in `gShHotMask`: `r.accumulationFrameNum = 1; r.staleFrameNumMax = 8`

   Leave `gShAccum` alone: it holds this frame's correct samples. After a jump, let the window grow again (use window 1 only on frames where the lamp actually moved), otherwise noise stays high for all 8 frames. Pass a third mask, `gShMoveMask`, for this.

Known limit: `cacheQuery` fails if any one group is missing, so a cleared group makes paths longer for a few frames. Watch GPU time.

## Test: `tests/moving_lamp.py`, copied from `tests/headroom.py`

- Scene: evening lighting with the floor lamp at A for `phase` 0 and at B, 1.5 m away, for `phase` 1. Same strength. Build a light plan the way `living_room.build(show=True)` replaces `lights`.
- Case 1, jump: warm 90 frames at A, switch to B, score with `SCORED` against a converged reference at B. Repeat B to A.
- Case 2, slow: move A to B over 60 frames, stop, then score against the reference at B.
- Methods: no cache; SHaRC; one memory per lamp with `move_reset=0`; the same with `move_reset=1`; and `move_reset=1` without the extra paths.
- Unit check first: read `gShHash` back and confirm that `groupOfKey` gives only 0..3 and that clearing one group leaves the resolved values of the others identical.
- Run 3 seeds and report the median.

| Check (target) | Pass | Fail |
|---|---|---|
| Jump, frame 8, error relative to "no cache" in the same run | at most 1.25x | above 2x |
| Jump, frame 32, same ratio | at most 1.05x | above 1.25x |
| Slow case, 8 frames after stopping, same ratio | at most 1.25x | above 2x |
| Settled error relative to `move_reset=0` | at most 1.03x | above 1.10x |
| Median GPU time, lamp still | at most 4.2 ms | above 4.5 ms |
| Worst GPU time in the 8 frames after a jump | at most 5.5 ms | above 7 ms |
| Existing strength switches in `headroom.py` | within 5% of today | worse by more than 10% |

Between pass and fail: tune `move_frames` (4, 8, 16) once, then decide. For scale, `outputs/headroom.csv` has one memory per lamp at 4.01 ms, and at error 0.030 on frame 8 after a day-to-evening switch against 0.037 for no cache.

## Step 2: robots and furniture

Lamp masks cannot help here, so each voxel must notice the change itself. `sampleDataExt` (32 bits per entry) is unused when `fade=0`, so this costs no memory.

1. In `sharc_resolve`, before `SharcResolveEntry`, take this frame's mean brightness from `gShAccum` if the entry has samples.
2. Keep two 16-bit values in `sampleDataExt`: a fast average of brightness (weight 1/4) and a count of consecutive disagreements.
3. Disagree when fast / stored is above 1.5 or below 0.67, with a small floor for dark voxels. After 3 disagreements in a row, use window 1 for that entry and reset the count.
4. Some paths must skip resampling at all times (start with 1 in 8), or the check compares old light with itself.
5. Raise the share of such paths near moved objects, using their bounding boxes.

Targets: with a still scene, fewer than 1% of voxels triggered per frame and settled error at most 1.03x. After a table moves 1 m, error at frame 16 at most 1.25x no cache. Assert that `fade == 0`.

## More than 8 lamps

- **Memory.** An entry is 40 bytes (8 key, 16 accumulation, 16 resolved), or 64 bytes with SH. The 4,194,304-entry table is 160 MiB, or 256 MiB with SH. Groups share it, so used entries grow about linearly with groups: 100,000 visible voxels cost 4 MB per group, or 128 MB for 32 groups.
- **Clustering.** Give the lamps that move or dim on their own a group each. Merge lamps that share a switch and never move. Put the weakest in one "rest" group. Aim for at most 8. A merged group is exact only while its lamps change by the same factor; otherwise treat the change as a move and clear that group. `kLightGroup` then needs a lamp-to-group table in place of `i + 1`, and light sampling must choose among the group's lamps.
- **Stochastic lookup.** Read the 2 strongest groups always and one other group g with probability p_g, then add `strength * value / p_g`. This is unbiased if p_g is above 0 wherever the group contributes. Take p_g from a cheap estimate (current power over squared distance, mixed with 10% uniform), since using stored values would mean reading every group. Lookup cost stays at 3 reads, in exchange for noise.
- **Update paths.** With 32 groups an equal rotation gives about 1,000 paths per group per frame. Choose groups by current contribution, with a minimum share for each.
- **Key range.** The 256-unit shift in y runs out of 17 bits at a few tens of groups at most. Shift in x and z as well before going past 8.

Order: step 1, its test, step 2, then clustering. Add stochastic lookup only if lookups show up in GPU time at 8 groups.
