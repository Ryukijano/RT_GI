# Draft X thread — room light memory (not posted)

**1/8 — hook**  
A simulated robot rolls toward a blind corner. The person is still hidden.

Hypothesis: **“The wall told it.”**

We tested whether better real-time bounced light could make that true.

Video: `outputs/clip.mp4`  
Frame: `../outputs/thread_post_1_hook.png`

**2/8 — physics**  
Light bounces. In a controlled corner probe, the direct view shows essentially nothing, but the amplified difference view (**×5**) shows a moving shadow left by the hidden person.

Ray tracing means following simulated light paths instead of guessing the final color directly.

Image: `../outputs/thread_post_2_physics.png`

**3/8 — graphics + machine learning**  
One sample per pixel is fast but noisy. A network predicts bounced light from the room state; a small memory then corrects that guess from **2688** traced paths per room per frame.

In a separate high-sample renderer correctness check, the same network scores **0.0281** with memory off and **0.0171** with memory on (lower is better).

Image: `../outputs/thread_post_4_ml.png`

**4/8 — statistics**  
The memory is not more training and not a transformer. Each room keeps a few measured residuals; one small least-squares solve, damped so a few bad rays cannot dominate it, updates the light basis.

The closed-form correction itself is not new; ALPaCA and R2D2 use this test-time-regression idea. Here it becomes a per-room radiance memory.

Image: `../outputs/thread_post_5_statistics.png`

**5/8 — the rendering result**  
At **12 ms/frame**, frame 32 mean error is **0.017** for state+memory, **0.027** for the state network, and **0.050** for tuned SHaRC.

The strict protocol points pass at frames **1, 2, 4, 8, 16, 32** at 12 ms. At 6 ms only frame **32** passes; at 3 ms the learned renderer does not fit.

Image: `../outputs/thread_post_6_result.png`

**6/8 — the robot result**  
We trained one small detector (**100,097 parameters**, **8 epochs**, three seeds) on each renderer and tested on **512** high-quality path-traced episodes.

Share of positive episodes warned: direct **2.8%**, 1-sample path tracing **0.1%**, tuned SHaRC **3.2%**, memory **2.2%**. Held-out episode false alarms were **4.9%**, **0.2%**, **4.4%**, and **4.0%** in the same order.

Conditional mean warnings were direct **1.60 s**, path tracing **0.60 s**, SHaRC **1.74 s**, memory **1.36 s**. Across all three seeds the warned counts were only **20**, **1**, **23**, and **16** episodes out of **714** positive episode-seeds.

That is a handful of episodes, not a robot win.

Image: `../outputs/thread_post_7_robotics.png`

**7/8 — what did not work**  
At the 12 ms setting, frame 63 is unstable for every method because a tiny near-black pixel tail dominates the relative-error mean: memory **3.24e+07**, state **8.81e+06**, SHaRC **5.99e+06**.

The static converged-frame check is also a warning against hype: tuned SHaRC reaches **0.0174** error there, essentially tied with the high-sample memory correctness check at **0.0171**. Fine print: in this SHaRC setup, the extra samples at 12 ms sharpen direct light, which the chart does not score; the scored indirect part effectively uses **5.84 ms**.

And in the robot test, direct light is not clearly worse than the indirect renderers.

Image: `../outputs/thread_post_8_limits.png`

**8/8 — the honest close**  
The positive result is narrow: at 12 ms/frame, memory buys cleaner bounced light soon after reset. It does **not** buy useful hidden-person warnings in this detector test.

Physics + graphics + machine learning + statistics + robotics were all needed to see that clearly.

All in simulation. No real-robot claim. No claim to be first.

Frame: `../outputs/thread_post_8_limits.png`

---

### Number audit

Experimental numbers in this draft were generated programmatically from files in `outputs/`; the mapping is in `outputs/clip_manifest.json`. The corner figure's ×5 difference amplification is part of the figure-generation convention. Validation used an episode-level 5% false-alarm target; because there were 130 validation negative episodes, the achieved validation rate was 4.6% rather than exactly 5%.
