# Prior art for room light memory

Search completed 25 Dec 2026. The question is narrow:

> Has a renderer already corrected a learned global-illumination prediction **per scene/room at run time** by accumulating statistics from a few traced paths and solving a small least-squares/ridge problem in closed form, without gradient descent?

Our mechanism is not the use of neural networks for GI, not a transformer, and not radiance caching in general. It is the combination of:

1. a state-conditioned prior `W0` and point basis `phi`,
2. per-room sufficient statistics `A = sum phi phi^T`, `b = sum phi residual^T` from traced paths,
3. a ridge/least-squares correction `dW` solved in closed form at run time,
4. reset/forgetting as the room changes, inside a batched multi-room renderer.

The papers below were checked from their arXiv/PDF text where available, not only from abstracts. Search terms included the five required phrases: "meta-learned radiance cache", "in-context neural rendering", "test-time adaptation global illumination", "ALPaCA/ridge regression rendering", and "batch renderer shared radiance cache".

## Required close works

### Xu et al., *A Generalizable Light Transport 3D Embedding for Global Illumination* (2026)

Bing Xu, Mukund Varma T, Cheng Wang, Tzu-Mao Li, Lifan Wu, Bartlomiej Wronski, Ravi Ramamoorthi, Marco Salvi. SIGGRAPH 2026 Conference Papers. arXiv: <https://arxiv.org/abs/2510.18189>; DOI <https://doi.org/10.1145/3799902.3811095>.

- **What it does:** converts geometry, materials and lights into a point-cloud scene representation; a linear-complexity transformer encodes long-range light transport into per-point embeddings; a local query decoder predicts irradiance/radiance for unseen scenes without per-scene training.
- **Adaptation:** none at render time. The paper discusses limited fine-tuning for new domains or glossy radiance decoding; that is offline gradient training (the glossy experiment says the model was fine-tuned for one day on a small low-poly subset).
- **Difference from ours:** this is a strong learned state/geometry prior, but it has no memory built from errors on newly traced paths and no closed-form per-scene correction. It addresses the feed-forward prediction part, not the online residual-regression part.

### Zhang et al., *RADIANT: Object-Centric Feed-Forward Global Illumination* (2026)

Sarah Zhang, Zhiyang Dou, Minghao Guo, Benjamin Tod Jones, Wojciech Matusik. arXiv: <https://arxiv.org/abs/2610.32075>.

- **What it does:** represents each object by 32 surface-patch tokens, uses invariant form-factor attention for inter-object transport, and decodes camera views. It is explicitly aimed at feed-forward GI without per-scene optimization or runtime ray tracing.
- **Adaptation:** zero-shot inference is the main mode. The appendix also evaluates per-scene adaptation by fine-tuning for 400 AdamW steps on four reference views; that is gradient-based fitting, not a run-time closed-form memory.
- **Difference from ours:** RADIANT avoids runtime path-tracing rays for GI by design (primary visibility uses a point-splat rasterizer). Our method deliberately spends a small path-tracing budget in each room and uses the resulting residuals in a per-room ridge solve.

### Du et al., *RenderFormer++: Scalable and Physics-Informed Feed-Forward Neural Rendering* (2026)

Huangsheng Du, Haoran Zhu, Youcheng Cai, Jingyang Meng, Ligang Liu. arXiv: <https://arxiv.org/abs/2606.30380>.

- **What it does:** adds physics-informed transport guidance and hierarchical object-centric tokenization to transformer neural rendering. The physics prior is built into attention/training losses.
- **Adaptation:** none at test time found. Training uses AdamW; the comparison's fine-tuned RenderFormer baseline is also offline gradient fine-tuning.
- **Difference from ours:** RenderFormer++ puts transport physics into the feed-forward architecture. We put transport physics into runtime path samples plus a closed-form residual solve. These are orthogonal ways to inject physics.

### Ren et al., *LightFormer: Light-Oriented Global Neural Rendering in Dynamic Scene* (2024)

Haocheng Ren, Yuchi Huo, Yifan Peng, Hongtao Sheng, Weidong Xue, Hongxiang Huang, Jingzhen Lan, Rui Wang, Hujun Bao. ACM Transactions on Graphics 43(4), Article 1, SIGGRAPH 2024. Project: <https://wylighting.github.io/lightformer>; DOI <https://doi.org/10.1145/3658229>.

- **What it does:** uses a many-lights view of the scene. Direct and indirect virtual point lights, shadow clues, and screen-space information are encoded into light embeddings; pixel-light attention gathers those embeddings for each shading point. It handles dynamic lights, materials, cameras and animated objects in real time within the trained scene family.
- **Adaptation:** the network is trained end-to-end offline with Adam (the paper reports about 50 hours on two RTX A6000s). Dynamic scene changes are handled because the network is conditioned on current light/scene inputs, not because weights or a per-scene memory are updated online.
- **Difference from ours:** LightFormer's light tokens are re-computed conditioning variables, not an error-correcting memory accumulated from path-traced residuals. It contains no per-scene least-squares solve.

### Diolatzis et al., *Active Exploration for Neural Global Illumination of Variable Scenes* (2022)

Stavros Diolatzis, Julien Philip, George Drettakis. ACM Transactions on Graphics 41(1), Article 1. arXiv: <https://arxiv.org/abs/2203.08272>; DOI <https://doi.org/10.1145/3522735>.

- **What it does:** learns a neural renderer for a parameterized variable scene. Active Exploration uses MCMC to choose hard/useful scene configurations, interleaving generation of path-traced training data with network training; sample reuse and progressive resolution reduce cost. At inference the network renders interactively.
- **Adaptation:** this is the closest conceptual relative in the required list because rendering and model improvement are interleaved. However, the model improvement is stochastic-gradient training over hours during scene preparation (the paper reports 5-18 h), not a millisecond run-time solve.
- **Difference from ours:** their network is trained by gradients for a scene family. Our base network is fixed; only a small linear correction is fitted per room, in closed form, while the episode runs.

## Closest adaptive radiance caches

### Müller et al., *Real-time Neural Radiance Caching for Path Tracing* (2021)

Thomas Müller, Fabrice Rousselle, Jan Novák, Alexander Keller. ACM Transactions on Graphics 40(4), Article 36. arXiv: <https://arxiv.org/abs/2106.12372>; DOI <https://doi.org/10.1145/3450626.3459812>.

- **What it does:** trains a small neural radiance cache online while path tracing. Paths are terminated into the cache; a fraction of longer training paths supplies target values. The paper reports about 2.6 ms overhead for updates and queries and describes four gradient-descent steps per frame.
- **Why it is essential prior art:** it *does* adapt a neural radiance cache at run time. Therefore we must not claim the first test-time-adaptive neural radiance cache.
- **Difference from ours:** NRC adapts network weights by online gradient descent/self-training. Our base network weights do not change at run time; adaptation is a per-room sufficient-statistic accumulation and one small ridge solve. NRC is also a cache of radiance values, not a correction to a separately predicted state-conditioned basis.

### Dereviannykh et al., *Neural Two-Level Monte Carlo Real-Time Rendering* (2024)

Mikhail Dereviannykh, Dmitrii Klepikov, Johannes Hanika, Carsten Dachsbacher. arXiv: <https://arxiv.org/abs/2412.04634>.

- **What it does:** introduces a Neural Incident Radiance Cache (NIRC) in a two-level Monte Carlo estimator, using the cache for one part of the integral and tracing the residual. Like NRC, the cache is trained on the fly.
- **Difference from ours:** the cache is optimized by gradient-based neural training. It is not a closed-form correction of a learned per-scene basis and does not maintain per-room ridge statistics.

### Lee et al., *Online Illumination Learning for Interactive Global Illumination in Augmented Reality* (2022)

Wonjun Lee, Piljoong Jeong, Hajin Choi, Jinwoo Kim, Bochang Moon. IEEE Access 10 (2022), DOI <https://doi.org/10.1109/ACCESS.2022.3214516>.

- **What it does:** estimates spatially varying real-world illumination from streaming RGBD images with multiple local linear models. Model coefficients are updated progressively with recursive least squares (including a forgetting factor), while bandwidth parameters are optimized separately; the estimated illumination is then used for interactive AR rendering.
- **Why it is close:** this is a genuine online closed-form linear regression inside an interactive rendering system. It prevents any broad claim that closed-form least-squares adaptation in rendering is new.
- **Difference from ours:** Lee et al. learn an illumination estimate from observed real images; they do not correct a learned neural GI basis from traced-path residuals, do not maintain a neural feature memory per simulated room, and are not in a batched multi-scene renderer.

### SHaRC / spatially hashed radiance caching

NVIDIA SHaRC is the non-neural baseline used in this repository: a spatially hashed radiance cache updated from traced samples and queried by render rays.

- **Why it matters:** it is a runtime-adaptive radiance cache, so broad claims about adaptive caches are unsafe.
- **Difference from ours:** SHaRC stores/interpolates radiance in hash cells. It does not use a learned point basis, a state-conditioned prior, or a per-room closed-form linear correction. Task 2/6 separately test whether our more expensive mechanism has any error advantage over a fairly tuned SHaRC.

## Regression and closed-form adaptation methods to credit

### Harrison et al., *Meta-Learning Priors for Efficient Online Bayesian Regression* / ALPaCA (2018)

James Harrison, Apoorva Sharma, Marco Pavone. arXiv: <https://arxiv.org/abs/1807.08912>.

ALPaCA meta-learns nonlinear features and a prior over last-layer weights so that online adaptation becomes Bayesian linear regression in the learned feature space. Its posterior update has exactly the same sufficient-statistic structure as our memory: accumulated feature outer products and feature-target sums, with a prior/precision term. ALPaCA is robotics regression, not rendering.

**Credit owed:** the idea of closed-form online adaptation in a meta-learned feature space.

### Bertinetto et al., *Meta-Learning with Differentiable Closed-Form Solvers* / R2D2 (2019)

Luca Bertinetto, João Henriques, Philip H. S. Torr, Andrea Vedaldi. ICLR 2019. arXiv: <https://arxiv.org/abs/1805.08136>.

R2D2 uses ridge regression as a differentiable few-shot base learner and shows how the closed-form solver/Woodbury identity makes adaptation fast. It is few-shot image classification, not rendering.

**Credit owed:** use of differentiable closed-form ridge regression as the adaptation mechanism.

### Wang et al., *Test-time regression: a unifying framework for designing sequence models with associative memory* (2026)

Ke Alexander Wang, Jiaxin Shi, Emily B. Fox. Journal of Machine Learning Research 27 (2026) 1-41. <http://jmlr.org/papers/v27/25-0903.html>.

This framework casts associative memorization as test-time regression and shows how linear attention, state-space models, fast-weight programmers and online learners arise from regression design choices. It explicitly connects recursive least squares and closed-form least-squares memory. It is sequence modeling, not rendering, but it is important mechanism credit: the `A`/`b` accumulation used here is an instance of a known linear-memory construction.

### Bao et al., *FAAST: Forward-Only Associative Learning via Closed-Form Fast Weights for Test-Time Supervised Adaptation* (2026)

Guangsheng Bao et al. arXiv: <https://arxiv.org/abs/2605.04651>.

FAAST analytically compiles labeled examples into fast weights in a single forward pass for supervised adaptation. It is further evidence that closed-form fast-weight adaptation is an established machine-learning mechanism; it does not address rendering or radiance caching.

### Koskela et al., *Blockwise Multi-Order Feature Regression for Real-Time Path Tracing Reconstruction* (2019)

Matias Koskela, Kalle Immonen, Markku Mäkitalo, Alessandro Foi, Timo Viitanen, Pekka Jääskeläinen, Heikki Kultala, Jarmo Takala. ACM Transactions on Graphics 38(5), Article 138 (2019). DOI <https://doi.org/10.1145/3269978>.

BMFR uses regression for path-tracing reconstruction/denoising from feature buffers. It shows that least-squares regression is useful in rendering, but it is a screen-space/image reconstruction method, not a persistent per-scene correction to a learned 3D light basis.

## Other learned or regression-based GI representations checked

- Ren et al., *Global Illumination with Radiance Regression Functions* (ACM TOG 32(4), 2013, DOI <https://doi.org/10.1145/2461912.2462009>) fits nonlinear radiance regression functions from offline precomputed shading samples for a given scene. It is offline regression for GI, not online correction during rendering.
- Belcour et al., *A Data-Driven Paradigm for Precomputed Radiance Transfer* (arXiv: <https://arxiv.org/abs/2206.13112>, 2022) extracts a radiance basis and direct-to-indirect transfer function from paired renderings using standard tools such as SVD. This is close conceptually to a learned radiance basis, but the basis/transfer are precomputed offline rather than corrected online per room.
- Vévoda et al., *Bayesian online regression for adaptive direct illumination sampling* (ACM TOG 37(4), Article 125, 2018, DOI <https://doi.org/10.1145/3197517.3201340>) uses online Bayesian regression to adapt direct-light sampling probabilities. It is online regression in a renderer, but for importance sampling direct illumination, not for a persistent indirect-radiance memory.
- Moon et al., *Adaptive Rendering with Linear Predictions* (ACM TOG 34(4), Article 121, 2015, DOI <https://doi.org/10.1145/2766992>) uses linear prediction for adaptive Monte Carlo rendering/reconstruction. It does not maintain the present kind of per-scene learned-basis residual memory.

## Search-phrase outcome

- **"meta-learned radiance cache"**: no exact published use found. Closest adaptive caches are NRC/NIRC, but they use online gradient training rather than meta-learned closed-form adaptation.
- **"in-context neural rendering"**: results are dominated by novel-view synthesis and reconstruction. No renderer was found that treats traced GI paths as context for a closed-form radiance correction.
- **"test-time adaptation global illumination"**: NRC/NIRC occupy the broad area of online/test-time adaptation for GI, but through gradient-based neural cache training.
- **"ALPaCA/ridge regression rendering"**: ALPaCA and R2D2 are established outside rendering. Regression denoisers such as BMFR are inside rendering but solve a different image-reconstruction problem.
- **"batch renderer shared radiance cache"**: batched rendering systems for embodied AI exist, but this part of the search was not exhaustive; no batched renderer with a per-environment learned radiance correction of the form used here was found in the sources checked.

## What can and cannot be claimed

Safe, with hedging:

- "We correct a learned global-illumination basis per room in closed form from traced-path residuals, without run-time gradient descent."
- "To our knowledge, this is the first use of an ALPaCA/R2D2-style closed-form ridge correction **of a learned neural GI basis** as a per-room radiance memory inside a renderer." The hedge is required because literature coverage can never be exhaustive, and Lee et al. already use online recursive least squares for illumination estimation in AR.
- "The memory mechanism itself is known; the contribution is its use as a per-room radiance correction in a batched renderer."

Not safe:

- "First neural radiance cache" or "first test-time-adaptive neural radiance cache" — NRC/NIRC and SHaRC already occupy adaptive radiance caching.
- "Novel regression mechanism" — ALPaCA and R2D2 predate the closed-form adaptation mechanism.
- "First feed-forward neural renderer for GI" — RenderFormer, LightFormer, the light-transport embedding, RADIANT and others occupy that area.
- Any performance claim over SHaRC unless the frozen equal-time Task 6 results support it.

## Bottom line

No paper found in this search combines all four parts of the present mechanism: a feed-forward GI prior, traced-path residuals, a per-scene/room closed-form ridge correction, and online reset/forgetting inside a batched renderer. The closest adaptive methods use gradient-trained caches (NRC/NIRC) or non-neural spatial caches (SHaRC); the closest feed-forward GI methods do not adapt online; the closed-form solver itself is established meta-learning machinery and must be credited to ALPaCA/R2D2.
