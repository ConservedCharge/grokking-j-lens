# J-lens metrics as order parameters for grokking?

## Question

Do the structural metrics of the J-lens (Gurnee, Sofroniew, et al., 2026) act
as order parameters for the grokking phase transition? And how does their
timing scale with weight decay: as $\lambda^{-1}$ — fixed
${\tilde{t} = \eta\lambda t}$, the scaling the grokking onset itself obeys — or
independently of $\lambda$?

## tl;dr

![Panel A](figures/panel_A.png)

For a 1-layer modular-addition transformer, I track
$M = W_U J_{\text{mid}}$ — the unembedding composed with the exact
input-averaged Jacobian of the MLP block (the "J-lens" read-out). Its
effective rank, as measured by the participation ratio $\mathrm{PR}(M)$ of the singular values, falls from ${\sim 48}$ to ${\sim 5}$ across grokking; PR is
scale-invariant, so this is not weight-decay norm shrinkage. 
After projecting out the uniform logit offset, the collapse runs on a single clock, ${\tilde{t} = \eta\lambda t}$, coincident with $t_{\text{grok}}$. The **raw** curve carries an additional sharp crash near $t \approx 1\text{–}2.3\mathrm{k}$ that is dominated by the offset mode — a direction the loss is nearly flat along.
The J-lens structural metrics 
are candidate order parameters for an algorithmic phase transition — provided the offset mode is projected out first.


**Notation**: 
| Symbol | Description |
| :--- | :--- |
| $\eta$ | learning rate (global step size) |
| $\lambda$ | weight decay strength |
| $t$ | training step |
| $\tilde{t} \equiv \eta\lambda t$ | the rescaled clock |

## Background

### Grokking

Grokking is the delayed generalization phenomenon observed in neural networks, where training well past the point of saturating the training accuracy leads to emergence of sudden jump in test accuracy as well. 
Panel A shows this in a frequently used setting (Power et al., 2022): a 1-layer transformer trained to predict pairs $(a + b) \bmod p$, $p = 113$, given a pair of integers as input $(a, b)$. Training accuracy saturates by
$t \approx 10^2$, while test accuracy crawls slowly at the bottom until $t \approx 5100$, where it suddenly saturates to $1$ as well. In this transformer based instance, the forcing ingredient is **weight decay**,  which forces the model to move towards simpler descriptions of the training same data. This forces the model to pick a few Fourier frequencies on the cyclic group $\mathbb{Z}_p$ to build a robust predictor rather than merely memorizing the training data. This is thematically similar to favoring a model with a few order-1 parameters over one with dramatically more many-knobs to fit. See Nanda et al., 2023 for the transformers case and Gromov, 2023 for the MLP case.

### The J-lens

In *Verbalizable Representations Form a Global Workspace in Language
Models* (July 2026), Gurnee, Sofroniew et al. (2026)  exposed a small, causally privileged
subspace of LLM activations by averaging the Jacobian of
the late residual stream with respect to earlier activations over a broad
corpus, washing out prompt- and position-specific structure. What
survives, read through the unembedding, is what a hidden state is
*disposed* to make the model say. This repo ports that averaging step to
the smallest model organism that groks: in a 1-layer transformer with no
LayerNorm the averaged Jacobian is available in  **closed-form** (see
Setup), and its structure can be tracked through an entire phase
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
- **Observable**: $M = W_U J_{\text{mid}}$, shape $(114, 128)$; Fourier metrics use the residue rows $M_p$ $(113, 128)$. 
The no-LayerNorm and no-bias nature means that the only nonlinearity
between the post-attention residual and the pre-unembed residual is the
position-wise ReLU MLP. This makes per-input Jacobian linear in the ReLU
gate $`g(x) \in \{0,1\}^{d_{\text{mlp}}}`$ and the exact grid average has the closed closed-form expression
```math
J_{\text{mid}}
= I + W_{\text{out}}\,\mathrm{diag}(\bar g)\,W_{\text{in}}, \qquad
\bar g_i = \tfrac{1}{p^2}\textstyle\sum_x g_i(x).
```
Verified against `torch.func.jacrev` in float64 (max relative
error $0.0$. 
The grid average includes pairs the model never trained on. It is not a
train-set artifact: $\lVert J_{\text{train}} - J_{\text{grid}}\rVert_F /
\lVert J_{\text{grid}}\rVert_F$ stays under $1.6\times10^{-2}$ across every
checkpoint at $\lambda=1$ (`jtrain` in `results/analysis_wd1.csv`).

## Results

![Panel A](figures/panel_A.png)

- **Panel A — effective rank collapses across grokking.** Figure repeated from the opening section above. For weight decay parameter $\lambda = 1$, the participation ratio $M$ $\mathrm{PR}(M)$, which is a smooth measure of $M$'s effective dimensionality, falls from $48.4$ (step 0) to $4.87$ (final). A discrete metric  quantifying the same is the hard-threshold rank $r_{90}$, which is the smallest number of leading singular directions needed to carry 90% of the matrix's squared Frobenius energy. $r_{90}$ falls from from $53$ to $6$ over the same window. This overall fall in the effective rank happens through a sharp crash at $t^{*} = 1746$ (first checkpoint
  with $\mathrm{PR} < 15$), followed by oscillation before settling to $`\sim\!5`$ near $t_{\text{grok}}$.

![Panel B](figures/panel_B.png)

- **Panel B — energy outside the uniform mode condenses into the key
  frequencies.** The key frequency set $`\{1, 2, 18, 38, 44\}`$  consists of the 5 modes with the largest Frobenius energies at the final $\lambda{=}1$ checkpoint. This set is then held fixed to allow comparison across all runs and panels. It carries $0.089$ of the Frobenius energy $\lVert M_p\rVert_F^2$ at initialization and $0.725$ at the
  end; other non-uniform frequencies fall from $0.903$ to $0.096$. 
  The uniform ($k=0$) fraction rises to 0.79 near step 1900 and peaks at 0.87 at $t_{\text{grok}}$ — the crash from Panel A seen in the Fourier basis. That mode is a logit offset, uniform over all 114 tokens to within 2%. The loss is nearly flat along it: the derivative along a residue-uniform shift is exactly $-\overline{P(\texttt{=})}$ (the mean softmax entry for the never-correct `=` token), which is $`|\overline{P(\texttt{=})}| \sim\!10^{-10}`$ on the training set from the crash through grokking (`eq_leak.py`).
  The fraction then oscillates through grokking and settles at 0.18.
  

![Panel C](figures/panel_C.png)

- **Panel C — one clock, plus a raw-curve transient that is not on it.**
  Across $`\lambda \in \{0.25, 0.5, 1, 2, 4\}`$ (all grok cleanly; none
  dropped), the **grokking onset** collapses: $t_{\text{grok}}$ spans
  $972 \to 19065$ ($19.6\times$ in raw $t$) while
  $`{\tilde{t}_{\text{grok}} = \eta\lambda\,t_{\text{grok}}}`$ sits in
  $3.9$–$`5.1`$ (mean $4.70$, coefficient of variation $`10\%`$ — sample s.d.,
  $n = 5$). The $\tilde{t}$ collapse is consistent with the inverse-$`\lambda`$ delay laws of Truong et al. (2026a; 2026b), and serves as the reference against which we compare the crashes/transients in our structural metric.
  The **initial crash**, occuring at raw $t \approx 1$–$`2.3`$k across the  $`\lambda`$s, does not collapse. Note the limitation, however: at $\lambda \ge 2$ that crossing coincides with $t_{\text{grok}}$, 
    so those two runs do not independently constrain the early-time clock. 
    The log–log slope of the early crash time against the weight decay ($-0.03\pm0.17$ fit over the 5 weight decay values considered here) is consistent with no $\lambda$-dependence. The settling of $\mathrm{PR}(M)$ to its post-grok value tracks $t_{\text{grok}}$, aligning near
  $`{\tilde{t} \approx 4}`$–$`5`$.

| $\lambda$ | $t_{\text{grok}}$ | $`{\tilde{t}_{\text{grok}} = \eta\lambda\,t_{\text{grok}}}`$ |
|---|---|---|
| 4    | 972   | 3.89 |
| 2    | 2339  | 4.68 |
| 1    | 5107  | 5.11 |
| 0.5  | 10111 | 5.06 |
| 0.25 | 19065 | 4.77 |

![Panel D](figures/panel_D.png)

- **Panel D — the control: is the collapse just $W_U$'s weight rank?** 
This panel answers the question "is the $\mathrm{PR}(M)$ fall that we observe completely a downstream artifact of the known weight-rank
  collapse (Yunis et al.)?"
 The factors of $M = W_U J_{\text{mid}}$ all end up with low ranks 
 ($\mathrm{PR}(W_U)$ falls $60.0 \to 7.0$, $\mathrm{PR}(J_{\text{mid}} - I)$
  $51.1 \to 5.5$, and $\mathrm{PR}(M)$ $48.4 \to 4.9$), and the factors did *initially* seem to separate meaningfully in *timing*. Denoting with $`t^{*}(X)`$ the first checkpoint at which $\mathrm{PR}(X) < \theta = 15$,
  $`t^{*}(M) = 1746`$ and $`t^{*}(J_{\text{mid}} - I) = 1833`$ appear to lead against
  $`t^{*}(W_U) = 5107`$. However, that lead turns out to be a consequence of the uniform-offset mode once we project it out with $`C = I_p - (1/p)\mathbb{1} \mathbb{1}^{\mathsf{T}}`$ — $t^{*}(C M_p) = 4411$, which places it more or less at the same spot as $t_{\text{grok}}$.
  The conclusion is that the large apparent separation observed in the participation ratio was an artifact of the offset rather than the J-specific structure.

## Limitations

- **Single seed.** One run per $\lambda$; the numbers above don't carry no error bar. 
- **One task, one architecture.** $c = (a+b) \bmod 113$ on a 1-layer,
  no-LayerNorm, no-bias transformer. The closed-form $J_{\text{mid}}$ depends on that architecture: with LayerNorm the averaged Jacobian would have to be estimated.
- **Threshold-defined onsets.** $`t^{*}(X)`$ is the first checkpoint with
  $\mathrm{PR}(X) < \theta$, $\theta = 15$; the $`\theta \in \{10, 15, 20\}`$ sensitivity is in `results/two_clock_table.csv`. Onsets are
  also quantized by the geometric checkpoint grid (ratio 1.05), so differences below ~5% in $t$ are not resolved. A denser grid would better ascertain crossings.
- **The offset mode.** Any spectral statistic read through $W_U$ is reported
  raw and centered; only the centered value is interpreted. Raw $\mathrm{PR}$
  in the crash window is dominated by a logit offset that the loss is flat
  along to within $`\sim\!10^{-5}`$ of the gradient norm (`eq_leak.py`), so raw
  crossing times are heavily influenced by the offset.
- **$\lambda \ge 2$.** For the two fastest runs the early crossing coincides
  with $t_{\text{grok}}$ itself, so those points do not independently constrain
  the early-time clock.


## Reproduce

```sh
uv run train.py --wd 1.0              # baseline; checkpoints/wd1/ + results/train_wd1.csv
uv run analyze.py --tag wd1           # closed-form J-lens metrics -> results/analysis_wd1.csv
./sweep.sh                            # lambda in {0.25,0.5,1,2,4}; idempotent
uv run control_wu.py                  # PR decomposition + slingshot flags -> results/control_wu_*.csv
uv run checks.py                      # centering, two-clock table, anchors -> results/two_clock_table.*
uv run eq_leak.py                     # '=' token leak at lambda=1 -> results/eq_leak_wd1.csv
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
- Truong, Truong, Luu, Phan. *The Norm-Separation Delay Law of Grokking: A
  First-Principles Theory of Delayed Generalization.* 2026.
  arXiv:2603.13331.
- Truong, Truong, Luu, Phan. *First-Passage Prediction of Grokking Delay: A
  Calibrated Law under AdamW with Causal Validation.* 2026.
  arXiv:2605.18845.

## License

MIT — see [LICENSE](LICENSE).
