# Room light memory: plan (25 December 2026)

## Goal
Path-traced robot simulation that looks right right after a reset, as a demo worth posting.

## Audience for the post
Everyone, not only robotics or graphics people. The message is that the result needs several fields together:
physics (how light bounces), graphics (ray tracing), machine learning (network and memory), statistics (the one-solve correction) and robotics (braking in time).
Order: a robot brakes for a person it cannot see yet, then one short part per field, then what is not yet shown.

## The idea
One small light memory per room. A network predicts bounced light from the simulator's state (lamps, room shape, person).
It then corrects itself from traced light samples in one solve, with no training at run time.
It is attention-like memory, not a full transformer.

## Where it stands
Error on 256 rooms the network had never seen (lower is better):

| Method | Error |
|---|---|
| Network alone | 0.0267 |
| + memory, 8k samples per room | 0.0246 |
| + memory, 32k samples per room | 0.0190 |
| + memory, 131k samples per room | 0.0167 |

One training run, offline, in the simulator only.

## What is already known
| Area | Work |
|---|---|
| Transformers that render bounced light | [RenderFormer](https://www.microsoft.com/en-us/research/?p=1148059) |
| Light caches trained while rendering | [Müller et al. 2021](https://arxiv.org/abs/2106.12372) |
| Networks fed the scene's settings | [Diolatzis et al. 2022](https://arxiv.org/abs/2203.08272) |
| Seeing round corners | [ShadowCam](https://www.csail.mit.edu/node/7447) |
| Closest to ours | [Light-transport embedding](https://arxiv.org/abs/2510.18189), [RADIANT](https://arxiv.org/abs/2610.32075), [RenderFormer++](https://arxiv.org/abs/2606.30380), [LightFormer](https://wylighting.github.io/lightformer) |

The closest four were read at summary level: none adapts from traced samples without more training.
The wider search was cut short, so we do not claim "first".
The one-solve correction itself is a known technique (ALPaCA, R2D2) and will be credited.

Detailed instructions for the implementing agent: [HANDOFF.md](HANDOFF.md).

## Steps, in order
| # | Step | Done when |
|---|---|---|
| 1 | Tune NVIDIA's cache (SHaRC) fairly on the same rooms; give every method the same bounce limit | SHaRC's best settings are not at the edge of what was tried |
| 2 | Put the memory inside the renderer | Its image matches the offline result |
| 3 | Time everything on this GPU | Cost per frame known, including the solve |
| 4 | Main chart: error against frames since reset, at equal GPU time | New rooms, three training runs |
| 5 | Robot test: one "person coming" detector trained on each method's images, scored on path-traced sequences | Warning time and false alarms per method |
| 6 | 40-60 s clip and a short thread for a general audience (see below) | Clip, chart and thread draft, labelled as simulation |
| 7 | Finish the literature search before writing any claim | Closest works read in full |

## When to change course
- If tuned SHaRC matches the memory at equal GPU time after a reset, report that; the network alone or SHaRC becomes the demo.
- If the network is too slow in the renderer, shrink it before adding anything.

## Still to decide
Nothing blocks the implementing agent: it starts at Task 0 in HANDOFF.md.

