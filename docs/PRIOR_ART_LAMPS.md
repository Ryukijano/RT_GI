# Prior art: per-lamp radiance cache

Searched 26 December 2026, in a few minutes. This is a quick check, not a full novelty search.

Claim tested: a live world-space hash-grid radiance cache for path tracing that stores each lamp's bounced light separately at nominal strength and rescales it at lookup, so switching, dimming or recolouring lamps needs no relearning.

"Opened" means the paper or page was downloaded and the relevant passages were read, not the whole text. "Snippet" means only a search result was seen. Other entries say what was seen.

| Work | Year | Link | What it does | Difference from the claim | Checked |
|---|---|---|---|---|---|
| UberBake (Seyb, Sloan, Silvennoinen, Iwanicki, Jarosz) | 2020 | [paper](https://cs.dartmouth.edu/~wjarosz/publications/seyb20uberbake.pdf) | Bakes each "dynamic light set" separately. At run time, light = base + sum of weight × set (Eq. 2). Sparse storage, with hundreds of sets per level. | Offline bake into lightmaps and probes. It does not learn live. Same linear idea as ours. | Opened |
| Semi-Dynamic Light Maps (Öztürk and Akyüz), poster | 2017 | [DOI](https://doi.org/10/ggfk9d) | UberBake calls its basic light-set method "closely related" to this. | Unknown. Read before publishing. | Cited in UberBake only |
| SHaRC issue 7, state snapshots | Oct 2026 | [issue](https://github.com/NVIDIA-RTX/SHARC/issues/7) | Flushes the hash cache on a new lighting state, saves a compact snapshot per state, restores it when that state returns. Reports 162 % error cut to 0.5 % in sunlit areas after nightfall. | Same kind of cache and same problem. Stores one copy per whole lighting state, not per lamp. An unseen combination or dim level is a new state and needs a flush. | Opened |
| SHaRC issue 8 and PR 9, drop reset | Nov 2026 | [issue](https://github.com/NVIDIA-RTX/SHARC/issues/8), [PR](https://github.com/NVIDIA-RTX/SHARC/pull/9) | Shortens history when a cell's brightness falls sharply. Reports light-off lag of 22 frames cut to 15. | Forgets faster, but still relearns. Close to an adaptive-history rule on a world cache. | Opened |
| SHaRC responsive lighting | current docs | [guide](https://github.com/NVIDIA-RTX/SHARC/blob/main/docs/Integration.md) | Marks hits lit by fast-changing lights so that they respond faster. Entries share the normal cache. | Two response speeds, not one entry per lamp. The guide passages read describe no rescaling. | Opened |
| Incrementally Baked GI (Luksch, Wimmer, Schwärzler) | 2019 | [draft](https://www.cg.tuwien.ac.at/research/publications/2019/LUKSCH-2019-IGI/LUKSCH-2019-IGI-draft.pdf) | Updates a lightmap live by subtracting old light and adding new light, prioritised by error. | Lightmap with virtual lights. Re-converges over seconds after an edit. | Opened |
| GI-1.0 (AMD) | 2022 | [report](https://gpuopen.com/download/GPUOpen2022_GI1_0.pdf) | Screen cache plus a persistent hashed world cache. Discusses temporal gradients (Schied 2018) for denoising. | No per-lamp storage seen in the passages read. | Opened |
| Dynamic Light Probes (Wang, Bowles, Weeks) | 2022 | [paper](https://wangningbei.github.io/2022/DLP.pdf) | Updates probe coefficients progressively from screen data. | "Per-light probe" in the text means each light probe, not each lamp. | Opened |
| Precomputed Illuminance Composition (Jendersie, Kuri, Grosch) | 2016 | [paper](https://jcgt.org/published/0005/04/02/paper-lowres.pdf) | Precomputes light paths between surfels and caches, then relights them live. | Fixed transport and changing light. No lamp separation seen in the passages read. | Opened |
| Unity Enlighten | current docs | [manual](https://docs.unity3d.com/Manual/realtime-gi-using-enlighten.html) | Precomputes visibility and updates bounced light at run time. | The manual says changes take several frames, and that it is not for lights that change quickly. | Opened |
| Unreal Lumen | current docs | [docs](https://dev.epicgames.com/documentation/en-us/unreal-engine/lumen-technical-details-in-unreal-engine) | The docs list "Lighting Changes Propagate too Slowly" as a known problem and offer an update-speed setting. | Speeds up relearning at extra cost. | Opened |
| Neural Dynamic GI | 2026 | [arXiv](https://arxiv.org/abs/2604.12625) | Compresses sets of precomputed lightmaps for changing light. | Precomputed, not learned live. | Abstract only |
| GSCache | 2025 | [arXiv](https://arxiv.org/abs/2507.19718) | Radiance cache for volume path tracing using 3D Gaussians, trained on the fly as lights change. | Split by path length, not by lamp. Adapts by retraining. | Snippet |
| DDGI / RTXGI | 2019 on | [volume docs](https://github.com/NVIDIAGameWorks/RTXGI-DDGI/blob/main/docs/DDGIVolume.md) | Ray-traced probes blended over time. | No per-lamp variant found in one search. That is weak evidence. | Docs keyword-searched only |
| Light-group AOVs (Redshift, Octane) | current docs | [Redshift](https://help.maxon.net/r3d/houdini/en-us/Content/html/Light+Group+AOVs.html), [Octane](https://docs.otoy.com/standaloneSE/LightingAOVs.html) | Render each light group to its own image, then rebalance the images. | Per-image, not a world cache. Same linear idea. No equivalent found for Omniverse RTX. | Snippet |
| Direct-to-Indirect Transfer (Hašan, Pellacini, Bala) | 2006 | [paper](https://w1.graphics.cornell.edu/pubs/2006/HPB06.pdf) | Interactive relighting for a fixed view. A precomputed linear transform turns direct light at gather points into multi-bounce light at view samples. | Precomputed for one view and shared by all lights. Not a live world cache. | Snippet: download timed out |
| Lightspeed (Ragan-Kelley and others) | 2007 | [preprint](https://people.csail.mit.edu/jrk/lightspeed/lightspeed_preprint.pdf) | Interactive film lighting preview. Caches surface data in image space and re-shades it when light settings change. | Stores surface data, not each lamp's bounced light. Not a live world cache. | Opened |

## What is not new

- Light adds up linearly, so per-light results can be rescaled. This is long established.
- Rescaling separately stored bounced light at run time. UberBake shipped this in games.
- Noticing that a hash-grid cache lags after a light switches, and fixing it by flushing, snapshots or shorter history.

## Narrowest honest claim

> We combine two known ideas: per-light separation, as used in baked lighting (UberBake), and a world-space hash-grid radiance cache that is learned live during path tracing. Each cache entry keeps the bounced light of each lamp separately at nominal strength and applies the lamp's current strength and colour at lookup. For lamps and geometry already learned, a switch, dim or recolour, including a combination not seen before, needs no flush, snapshot or relearning. We found no earlier published system that does this in a live hash-grid cache, in a brief search.

Do not write "first", and do not claim the linear rescaling itself.

## Conditions the claim depends on

These follow from the method. They have not been checked against our code.

- The lamp's position, shape and beam pattern must stay the same. Only strength and colour can be rescaled.
- Moving geometry still needs relearning, for every lamp.
- A lamp that is off must still be sampled at nominal strength, or its entries go stale when the scene changes.
- Cache-to-cache bounces must stay separated by lamp too, or the old light leaks back in.
- Recolouring needs a nominal colour with no zero channel, and materials that do not fluoresce.
- Memory and update cost grow with the number of lamps. UberBake needed sparse storage for this reason.
- Removing cache lag does not remove lag from a denoiser or other screen-space history.

## Still to check

- Öztürk and Akyüz 2017 and Hašan 2006, from the papers themselves.
- Patents (one web search only, no match), SIGGRAPH Advances talks and engine source code.
- The fairest baselines are SHaRC with flush and snapshots (issue 7) and with drop reset (PR 9), on both repeated and unseen lamp combinations.
