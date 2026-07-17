# J-lens metrics as order parameters for grokking?

## Question

Do the structural metrics of the J-lens (Gurnee, Sofroniew, et al., 2026) act
as order parameters for the grokking phase transition? And how does their
timing scale with weight decay: as $\lambda^{-1}$ — fixed
${\tilde{t} = \eta\lambda t}$, the scaling the grokking onset itself obeys — or
independently of $\lambda$?

## tl;dr

![Panel A](figures/panel_A.png)

For a 1-layer modular-addition transformer I track
$M = W_U J_{\text{mid}}$ — the unembedding composed with the exact
input-averaged Jacobian of the MLP block (the "J-lens" read-out). Its
effective rank, the participation ratio $\mathrm{PR}(M)$ of the singular
values, falls from ${\sim 48}$ to ${\sim 5}$ across grokking; PR is
scale-invariant, so this is not weight-decay norm shrinkage. The collapse
runs on **two clocks**: a sharp early crash at a weakly $\lambda$-dependent
raw time ($\sim 1\text{–}2 \mathrm{k}$ steps — largely a uniform logit offset the softmax
is exactly blind to), and the settling to the low-rank generalizing value on
the ${\tilde{t} = \eta\lambda t}$ clock, coincident with $t_{\text{grok}}$.
The J-lens structural metrics behave as **order parameters for an
algorithmic phase transition** — provided the two timescales are kept
separate.

Notation: $\eta$ — learning rate (global step size); $\lambda$ — weight
decay strength; $t$ — training step; ${\tilde{t} \equiv \eta\lambda t}$ — the
rescaled clock.

## Background

### Grokking

Grokking is delayed generalization: train well past the point where train
accuracy saturates, and test accuracy — flat at chance for thousands of
steps — suddenly jumps to match it. Panel A shows the classic setting
(Power et al., 2022): a 1-layer transformer on pairs $(a, b)$ labelled
$(a + b) \bmod p$, $p = 113$; train accuracy saturates by
$t \approx 10^2$, test accuracy groks near $t \approx 5500$. The forcing
ingredient is **weight decay** — a standing demand for a simpler
description of the data than rote memorization, the same preference that
favors a theory with a few order-1 parameters over a many-knob fit. The
simple description here is known exactly (Nanda et al., 2023): the network
computes the sum using a handful of Fourier modes on $\mathbb{Z}_p$.

### The J-lens

In *Verbalizable Representations Form a Global Workspace in Language
Models* (July 2026), Anthropic exposed a small, causally privileged
subspace of LLM activations with a single move: **average the Jacobian of
the late residual stream with respect to earlier activations over a broad
corpus**, washing out prompt- and position-specific structure. What
survives, read through the unembedding, is what a hidden state is
*disposed* to make the model say. This repo ports that averaging step to
the smallest model organism that groks: in a 1-layer transformer with no
LayerNorm the averaged Jacobian is not sampled but **closed-form** (see
Setup), and its structure can be watched through an entire phase
transition.

## Setup

Task and model follow Nanda et al. (2023) for comparability:

- **Task:** $c = (a + b) \bmod p$, $p = 113$; sequence $[a, b, {=}]$, vocab
  $p{+}1 = 114$; cross-entropy on the final position only.
- **Model:** 1-layer transformer, $d_{\text{model}}=128$, 4 heads,
  $d_{\text{mlp}}=512$, ReLU, learned positional embeddings, **no
  LayerNorm, no biases**.
- **Data:** 30% of all $p^2$ pairs as train (fixed-seed split), rest test;
  full-batch AdamW, $\eta = 10^{-3}$, $\beta = (0.9, 0.98)$, weight decay
  $\lambda$.

The no-LayerNorm/no-bias choice is load-bearing: the only nonlinearity
between the post-attention residual and the pre-unembed residual is the
position-wise ReLU MLP, so the per-input Jacobian is linear in the ReLU
gate $g(x) \in \{0,1\}^{d_{\text{mlp}}}$ and the exact grid average is
closed-form — no sampling, no materialized per-input Jacobians:

$$J_{\text{mid}}
= I + W_{\text{out}}\,\mathrm{diag}(\bar g)\,W_{\text{in}}, \qquad
\bar g_i = \tfrac{1}{p^2}\textstyle\sum_x g_i(x).$$

Verified per run against `torch.func.jacrev` in float64 (max relative
error $0.0$: same computation, not an approximation). Observable:
$M = W_U J_{\text{mid}}$, shape $(114, 128)$; Fourier metrics use the
residue rows $M_p$ $(113, 128)$.

## Results

- **Panel A — effective rank collapses across grokking.** At $\lambda = 1$,
  $\mathrm{PR}(M)$ falls from $48.4$ (step 0) to $4.9$ (final); $r_{90}$
  from $53$ to $6$. The drop is not a single event tied to the
  test-accuracy rise: a sharp crash at $t^{*} \approx 1919$ (first step
  with $\mathrm{PR} < 15$), a factor $2.85\times$ before
  $t_{\text{grok}} = 5476$; then oscillation; then settling to $\sim\!5$
  near $t_{\text{grok}}$.

![Panel B](figures/panel_B.png)

- **Panel B — energy outside the uniform mode condenses into the key
  frequencies.** The key set $\{1, 2, 18, 38, 44\}$ (top-5 by energy at
  the final $\lambda{=}1$ checkpoint, frozen for all runs and panels)
  carries $0.089$ of $\lVert M_p\rVert_F^2$ at init and $0.725$ at the
  end; other non-uniform frequencies fall from $0.903$ to $0.096$. The
  uniform ($k = 0$) fraction spikes transiently to $\approx 0.78$ around
  step 1900 — the Panel A crash seen in the Fourier basis: a uniform logit
  offset the softmax cannot see — then stays oscillatory through grokking
  before settling to $0.18$.

![Panel C](figures/panel_C.png)

- **Panel C — two timescales; only one collapses under $\tilde{t}$.**
  Across $\lambda \in \{0.25, 0.5, 1, 2, 4\}$ (all grok cleanly; none
  dropped), the **grokking onset** collapses: $t_{\text{grok}}$ spans
  $985 \to 18906$ ($19\times$ in raw $t$) while
  $\tilde{t}_{\text{grok}} = \eta\lambda\,t_{\text{grok}}$ sits in
  $3.9$–$5.5$ (mean $4.8$, coefficient of variation $11\%$). The **initial
  crash** does not: it occurs at raw $t \approx 1$–$2$k nearly
  independently of $\lambda$ (log–log slope $-0.04 \pm 0.17$), so
  $\tilde{t}^{\,*} = \eta\lambda\,t^{*}$ fans out over $0.36$–$4.65$
  ($13\times$). The settling of $\mathrm{PR}(M)$ to its post-grok value
  tracks $t_{\text{grok}}$, aligning near $\tilde{t} \approx 4$–$5$.

| $\lambda$ | $t_{\text{grok}}$ | $\tilde{t}_{\text{grok}} = \eta\lambda\,t_{\text{grok}}$ |
|---|---|---|
| 4    | 985   | 3.94 |
| 2    | 2323  | 4.65 |
| 1    | 5476  | 5.48 |
| 0.5  | 10672 | 5.34 |
| 0.25 | 18906 | 4.73 |

## Next

Already run; landing as documented commits this week: the factor
decomposition of $M$ — $\mathrm{PR}(W_U)$ vs
$\mathrm{PR}(J_{\text{mid}} - I)$ — separating the J-lens dynamics from
the known weight-matrix rank collapse (Yunis et al.; the timings
separate); the centering analysis behind the uniform-offset
identification; threshold-robustness and clock-slope fits for both
timescales. After that: the origin of the offset transient, a vanilla-GD
comparison, and a seed sweep. Outcomes are recorded here as they land.

## Reproduce

```sh
uv run train.py --wd 1.0              # baseline; checkpoints/wd1/ + results/train_wd1.csv
uv run analyze.py --tag wd1           # closed-form J-lens metrics -> results/analysis_wd1.csv
./sweep.sh                            # lambda in {0.25,0.5,1,2,4}; idempotent
uv run figures.py                     # results/*.csv -> figures/ + captions
```

Every results CSV/JSON embeds its full config and seed; identical reruns
reproduce losses exactly (seeded `random`/`numpy`/`torch`, cuDNN
deterministic).

**Hardware.** All results: a single NVIDIA GTX 1080 Ti (Pascal, sm_61,
11 GB), **fp32 only**; total compute $< 1$ GPU-hour. Environment: `uv`
with `torch 2.7.x` / `cu126` wheels (see `uv.lock`).

## References

- Gurnee, Sofroniew, et al. *Verbalizable Representations Form a Global
  Workspace in Language Models.* Transformer Circuits, July 2026.
  https://transformer-circuits.pub/2026/workspace/index.html
- Nanda, Chan, Lieberum, Smith, Steinhardt. *Progress measures for
  grokking via mechanistic interpretability.* 2023. arXiv:2301.05217.
- Power, Burda, Edwards, Babuschkin, Misra. *Grokking: Generalization
  Beyond Overfitting on Small Algorithmic Datasets.* 2022.
  arXiv:2201.02177.
- Gromov. *Grokking modular arithmetic.* 2023. arXiv:2301.02679.
- Yunis et al. *Approaching Deep Learning through the Spectral Dynamics
  of Weights.* 2024.

## License

MIT — see [LICENSE](LICENSE).
