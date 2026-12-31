# Experiment design

## Question

Does the current weight spectrum tell us how much to suppress the largest momentum modes, beyond the information available from a typical training trajectory? A smaller held-out character cross-entropy (CE) after 500 updates is better. Compare live feedback first with ordinary Muon and then with replay. AdamW is a separate optimizer baseline. The two fixed controls test the value of simpler allocation.

## Direction and feedback

For each hidden weight matrix, let $s_t = \|W_t\|_F^2 / \|W_t\|_2^2$ be stable rank, with the spectral norm in the denominator. We use the `stable_rank` field from WeightWatcher 0.7.7 on the current weights. A separate FP64 SVD guards against missing, misassigned or inaccurate diagnostics. Matrices are identified by name. Every 25 steps, beginning before step one, set

$$
g_t = 0.25 + 0.75 \min(1,s_t/s_0).
$$

The gate stays fixed until the next reading. A fall in stable rank indicates a greater concentration of squared weight singular values. Our hypothesis is that reducing the relative step in leading momentum directions during such periods could help. **This connection is heuristic.** Weight singular vectors may differ from momentum singular vectors. The clamp, refresh period and top-four cutoff were design choices. We record the fitted power-law exponent, KS distance, tail size and fit status for context. Only 64 singular values are available per matrix, so short fitted tails warrant caution. The optimizer never uses the tail fit or validation gradients.

With gradient $G$, update the EMA $M \leftarrow 0.95 M + 0.05G$ from zero and form $X = 0.95M + 0.05G$. Apply five quintic Newton–Schulz steps to $X/(\|X\|_F+10^{-7})$, using coefficients 3.4445, −4.775 and 2.0315. Multiply by $\sqrt{\max(1,\text{rows}/\text{cols})}$ to give the FP32 Muon direction $D$. This follows [Keller Jordan's implementation](https://github.com/KellerJordan/Muon/blob/master/muon.py) with CPU precision and single-device updates. It uses approximate orthogonalization. See [the independent SVD tests](test_optimizer.py) for the exact scalar polynomial and the separate native PyTorch check.

For a wide or square matrix, let $P$ project onto the top four left singular vectors of **X before orthogonalization**. Compute $P$ through the smaller Gram matrix. For tall matrices transpose both $X$ and $D$ first and transpose back at the end. Define

$$
B = D + (g_t-1)PD, \qquad D' = B\,\frac{\|D\|_F}{\|B\|_F}.
$$

The zero direction stays zero. This multiplies the head-to-bulk coefficient ratio by the gate. The common normalization restores the Frobenius norm of the current Muon proposal. It does not equate norms across different training histories. Weight decay is applied separately. A repeated singular value at the cutoff makes the chosen basis nonunique. Numerical behavior near such ties may depend on the backend.

## Models and data

- [Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt), 1,115,394 bytes. The [loader](model.py) validates SHA-256 `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`. Vocabulary is the sorted set of 65 bytes. No training windows cross split boundaries.
- Contiguous train, validation and test portions have 892,315, 111,539 and 111,540 characters. Evaluation uses all complete 64-target blocks from each held-out split with no repeated targets, 111,488 predictions per split. Context resets at each block. Loss is natural-log cross-entropy. Reported perplexity is the exponential of mean CE across seeds.
- Decoder-only Transformer, 2 pre-LayerNorm blocks, width 64, 4 causal attention heads, fused QKV, 256-unit GELU feedforward, learned positions, no dropout, untied embeddings and readout. There are 111,360 parameters. Each step samples 16 length-64 windows uniformly with replacement. The batch stream uses a separate random generator seeded by 100000 plus the model seed.
- Every run trains from scratch for 500 steps (512,000 next-character targets). The peak rate warms up linearly over 50 steps and follows a cosine curve to 10% of peak. Decoupled weight decay 0.01 applies to all parameters, including vectors. No clipping. AdamW uses betas 0.9 and 0.95, epsilon 1e−8.
- AdamW tunes a single peak rate for all parameters over 0.001, 0.003 and 0.009. Muon variants tune the eight hidden matrices over 0.005, 0.015 and 0.045. Their embedding, position, normalization and readout parameters use AdamW with peak 0.003. This matches the grid size while leaving each family with different rate parameterizations. AdamW and fixed attenuation selected grid boundaries, so the sweep does not establish global optima.

## Controls and inference

1. Train each of AdamW, Muon, fixed and live at each of three rates on seeds 11 and 22. Fixed uses gate 0.5 from the first step. Plain Muon has gate 1.
2. Choose the lowest mean final validation CE per method, breaking exact ties by grid order. Average live gates from those two seeds at the chosen live rate, separately for each layer and time. Save this schedule and all rates to [frozen.json](results/frozen.json) before running test jobs. Replay uses those gates without reading live diagnostics. The momentum subspace itself always comes from the current run.
3. Evaluate all conditions from fresh starts on seeds 101–110. Include an extra same-rate variant whenever the fixed or Muon rate differs from the live rate. Work is shuffled with seed 710 per phase. Training logs give mean minibatch CE over the preceding 50 steps. Test scores use the final model only.
4. Pair runs by seed. For each comparison compute live CE minus comparator CE. Each unadjusted 95% interval is the mean paired difference plus or minus 2.26216 times its sample standard error (9 degrees of freedom). Interpret these descriptively, conditional on the tuning choices and this one test split. They quantify variation across ten training seeds, excluding dataset and hyperparameter-selection uncertainty. No multiple-comparison correction or equivalence margin was applied.
5. Timings cover the training loop including diagnostics, SVD checks and instrumentation. They exclude imports, setup and held-out evaluation. Six concurrent CPU workers shared an AMD EPYC host, one thread per worker. Wall times are approximate. The methods are matched on tokens and steps, with different computational costs.

## Related work

- [WeightWatcher](https://github.com/CalculatedContent/WeightWatcher) supplies the measurements. [WW-PGD](https://weightwatcher.ai/ww_pgd.html) describes direct projection of weight spectra.
- [TempBalance](https://arxiv.org/abs/2312.00359) and [He et al.](https://proceedings.mlr.press/v306/he26ak.html) study layer-level rate adaptation using spectral diagnostics.
- [Wu et al., Spectral Allocation](https://arxiv.org/abs/2608.25990) study momentum singular directions and propose SAMuon. Our experiment tests a distinct stable-rank gate with fixed within-step norm. This independent benchmark makes no claim to priority or replication of SAMuon.
