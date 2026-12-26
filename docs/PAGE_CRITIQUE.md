# Page critique (most important first)

Verified: data.js curves and table equal the seeds.csv 0->1 means; GPU ms 3.7/3.8/4.0 match headroom.log (0->1); "0.056 against 3.9" matches kitchen.csv.
Not checked: "708,000 triangles", "one path per pixel", "1080p", the chart's run settings. show.json is timing only (ms totals: standard 3.378, ours 4.057) and is not quoted.

## Claims
1. Kitchen sentence hides that no cache was as good or better (0->1, 64 frames: none 0.052, ours 0.056, standard 3.87) and that ours was worse than standard after 1 frame (61.8 vs 37.4).
 OLD: the gain held when the sun went (error 0.056 against 3.9 after 64 frames) but not when it came back, where no method was clearly better and skipping the cache did best.
 NEW: after the sun went, ours beat the standard cache by 64 frames (error 0.056 against 3.9) but not after one frame (62 against 37), and using no cache at all did as well (0.052). When the sun came back, no cache did best and ours did worst (0.30 against 0.25 and 0.18).
2. "a second or more" is not measured (no frame rate; standard is still 0.69 at frame 64, ours 0.027).
 OLD: Nearly right after one frame, instead of a second or more
 NEW: After one frame, far closer than the standard cache after 64
3. OLD: When the light holds still, the cache brings little after Ray Reconstruction in this room.
 NEW: When the light holds still, a cache adds little in this room: with the sun on, using none was slightly more accurate than either cache.
 (headroom.log settled 1->0: none 0.028, standard 0.033, ours 0.034.)

## Accessibility
4. Focus ring is yellow on the yellow .idea section, so it is invisible on the lamp sliders. Add: `.idea :focus-visible { outline-color: var(--ink); }`
5. Looping video has no pause control (WCAG 2.2.2). Add a Pause/Play button. Under reduced motion, offer Play instead of only the still.
6. Yellow chart line on off-white is about 1.7:1 (needs 3:1). OLD `['#f2b705', 7]` NEW `['#9a6b00', 7]`.
7. .side white text sits on the bright render with only a shadow. OLD `text-shadow: 0 1px 10px rgb(0 0 0 / 0.75);` NEW `background: rgb(27 21 18 / 0.72); padding: 0.25rem 0.6rem;`
8. Slider: add ArrowDown/ArrowUp to the key map (`ArrowDown: -0.05, ArrowUp: 0.05`), and in setSplit add `handle.setAttribute('aria-valuetext', Math.round(split*100)+'% standard cache')`. Keyboard arrows, Home, End and the label already work.

## Skill rules
9. Line length over 65ch: OLD `footer p { max-width: 90ch; }` NEW `65ch`; OLD `max-width: 66ch; }` (.limits ul) NEW `max-width: 65ch; }`.
10. Heading should lead with a benefit. OLD: One picture, five fields. NEW: Why the picture keeps up with the lights
Hero word count, font sizes, one family, no eyebrows/chips/em-dashes: no violations seen. No browser render was inspected.

## Plain language
11. OLD: Fast ray tracers remember bounced light, so they keep showing light that is already gone. Drag to compare the fix.
 NEW: To save time, fast renderers reuse old light, so a room can glow after the sun has gone. Drag to compare our fix.
12. OLD: The usual cache stores one mixed colour for every patch of wall.
 NEW: A cache is the renderer's memory. The usual one stores one mixed colour for every patch of wall.
13. OLD: We store what each lamp does at a fixed strength. The picture is the sum, so switching, dimming or recolouring a lamp is a multiplication.
 NEW: We remember each lamp's light separately and add them up. To dim or recolour a lamp, we only rescale its part.
14. OLD: Error of the finished 1080p picture after the sun goes, against a slow, converged render.
 NEW: How far each 1080p picture is from a slow, high-quality one after the sun goes.
15. OLD: Its responsive-lighting mode did not settle correctly in our setup, so it is not judged here.
 NEW: It also has a mode for changing light; we could not get it working correctly, so we did not compare it.
16. OLD: relighting by adding up lamps goes back to at least 2006 for precomputed scenes.
 NEW: adding up separate lamp images to relight a scene was done by 2006, using images prepared in advance.
