# CLAUDE.md — grokking-j-lens

This is a public research repo. Question: do J-lens structural metrics (Gurnee, Sofroniew, et al., Transformer Circuits, July 2026) act as order parameters for the grokking phase transition in a 1-layer modular-addition transformer — and which training clock / time scale does each metric ride?

`README.md` is the writeup and the single source of narrative truth. Every push must leave it a valid stopping point: complete claims, no placeholders, frontier marked as open questions in the Research log.

## Current state (v0.1.0)

Established, with figures and tables in the README:

- Exact closed-form averaged Jacobian J_mid over the full p² grid; observable M = W_U·J_mid (Panels A–C: PR/r_90 dynamics, Fourier condensation onto the frozen key set {1, 2, 18, 38, 44}, λ-sweep).
- Participation ratio decomposition control: PR(W_U) vs PR(J_mid−I) vs PR(M) separate in level and timing (`control_wu.py`).
- The raw early PR crash is a softmax offset direction: centering removes it (PR 1.6 → 22.3 at the λ=1 crash step). After centering the offset direction, PR(W_U), and t_grok all collate in terms of the ηλt clock (slopes −1.17, −1.10, −1.00, −1.07) (`checks.py`).
- Interregnum PR oscillations coincide with AdamW slingshot flags (12/12,
  11/12, 6/7); the embedding key-frequency fraction (non-J anchor) rises
  through t_grok.

## Open questions (current work;)

1. **offset-transient anatomy** (existing checkpoints, no retraining). The offset
   component of M_p is w̄ᵀJ_mid with w̄ = mean residue row of W_U; decompose
   its amplitude into the I and (J_mid−I) pathways and track both vs t across
   λ. Track the offset *amplitude* (not just fraction). Per-frequency energy
   trajectories of C·D_p (frequency-resolved functional condensation).
   Correlate offset-surge onset with the first slingshot flag per run.
   Discriminates the three standing hypotheses: zero-mode-as-sink
   (slingshot-driven), differential decay, memorization signature.
2. **Vanilla full-batch GD run** (λ = 1 first). Predictions: 
   no slingshots → offset surge shrinks or vanishes if slingshot-driven; 
   t̃ = ηλt collapse tightens (cv < 11%).
   GD groks slower than AdamW: allow an lr grid {1e-2, 3e-2, 1e-1}, timebox
   to 500k steps at the best lr; if it doesn't grok in budget, that is a
   reportable optimizer-dependence finding, not a bug.
3. **Seed sweep**: 5 seeds at λ = 1 (3 at λ = 0.25 if budget allows). Error
   bars on t_grok, t̃_grok, centered t*, and the clock slopes. Check top-5
   key-frequency stability across seeds; report. Upgrade README Limitations.
4. *(Optional)* 2-layer extension: does a depth profile of W_U·J_ℓ emerge?
   New question, new section — do not let it dilute 1–3.

## Standing analysis rules (learned the hard way; non-negotiable)

- **Centering rule.** Any spectral statistic of a logit-space matrix (M_p, D_p,
  anything read through W_U) is computed both raw and centered with
  C = I_p − (1/p)·11ᵀ. Only the centered value may be *interpreted*; raw
  values appear only when the offset mode itself is the subject.
- **Clock rule.** No timing claim enters the README without the log–log
  slope test of the event time against λ, and threshold sensitivity
  (θ ∈ {10, 15, 20}) whenever the event is threshold-defined.
- **Optimizer-weather rule.** Any oscillatory feature is checked against
  slingshot flags (train loss > 5× running minimum) before being described
  as structure.
- **Null-test rule.** A new statistic runs on a synthetic null (e.g., a
  Gaussian matrix of matching shape) before being interpreted on real data.
- **Prediction rule.** For discriminating experiments, the prediction of
  each live hypothesis is written in the Research log before the run.

## Claim discipline

- Never write "grokking creates a workspace" — anywhere. A 1-layer model
  cannot test broadcast-across-depth, verbal report/introspection, or
  automatic-vs-flexible selectivity. We borrow the paper's *structural*
  observables only; the README's scope section states this.
- Approved framing: "J-lens structural metrics as order parameters for an
  algorithmic phase transition."
- Keep observation ("PR(C·M_p) reaches 7 by t_grok") separate from
  interpretation ("consistent with condensation onto the key-frequency
  subspace") everywhere, including commit messages.
- Known results stay credited: t_grok ∝ λ⁻¹ (2026 scaling papers), rank
  collapse at grokking (Yunis et al.), Fourier condensation (Nanda et al.),
  slingshots (Thilak et al.). Our novelty claims live only in the README's
  "What is new here" section, hedged and dated.

## Hardware & environment (hard constraints)

- GPU: GTX 1080 Ti (Pascal, sm_61, 11 GB). **fp32 only.** No bf16, no fp16
  autocast, no `torch.compile`, no Triton, no FlashAttention.
- PyTorch pinned to 2.7.x + cu126 wheels, Python managed with uv. Never
  change the torch pin.
- Everything here is tiny; full-batch training and full-grid analysis fit
  trivially in 11 GB. If you think you need checkpointing tricks, sharding,
  or mixed precision, you have made an error — stop and reconsider.
- Every script must also run on CPU (`device = "cuda" if available else
  "cpu"`).

## Code philosophy

- Flat single-file scripts at repo root. No `src/` package, no class
  hierarchies (`nn.Module` is fine).
- Each script opens with an ALL-CAPS CONFIG block of plain constants; a tiny
  argparse loop may override them. No hydra/omegaconf/click.
- Dependencies: torch, numpy, matplotlib (pandas optional). **No
  TransformerLens, no HuggingFace, no wandb, no notebooks.**
- Outputs: CSV/JSON in `results/` (committed), PNG+PDF in `figures/`
  (committed), checkpoints in `checkpoints/` (gitignored). Every results
  file embeds its full config + seed.
- Comments explain the math/physics, not the syntax.
- Determinism: fixed seeds; identical reruns reproduce losses exactly.

## Repo layout

```
train.py        # one training run -> checkpoints/<tag>/ + results/train_<tag>.csv
analyze.py      # checkpoints -> J_mid, PR/r_90 (raw + centered), Fourier energies
control_wu.py   # PR decomposition + loss rows + slingshot flags -> figures/control_wu.*
checks.py       # centering, two-clock table, embedding anchor -> results/two_clock_table.*
figures.py      # results/*.csv -> figures/panel_{A,B,C}.{png,pdf} + captions
sweep.sh        # zsh loop over WEIGHT_DECAY; idempotent
results/  figures/  checkpoints/(gitignored)  README.md
```

## Experiment spec (fixed; documented for reproducibility)

- Task: c = (a + b) mod p, p = 113; sequence [a, b, =]; vocab 114; cross-entropy on the final position only. Model: 1-layer transformer, d_model = 128, 4 heads, d_head = 32, d_mlp = 512, ReLU, learned positional embeddings, no LayerNorm, no biases (load-bearing: keeps the averaged Jacobian closed-form; also means nothing in the pipeline suppresses the offset mode — see Standing analysis rules).
- Data: 30% of the p² pairs as train (fixed-seed split); full batch.
- Optimizer: AdamW, η = 1e-3, betas (0.9, 0.98), weight decay λ; sweep λ ∈ {0.25, 0.5, 1, 2, 4}, step budget ≈ 40k/λ capped at 250k.
- Checkpoints: geometric from step 1, ratio ≈ 1.05 (log-uniform; every step ≤ 20 stored).
- Conventions: t_grok = first step with test acc > 0.9; t*(X) = first checkpoint with PR(X) < θ, θ = 15 default; t̃ = ηλt; slingshot flag = train loss > 5× running minimum; frozen key-frequency set {1, 2, 18, 38, 44} from the final λ=1 checkpoint, reused everywhere by design.

## Jacobian & metrics (the core)

At the answer position, J(x) = I + W_out·diag(g(x))·W_in with g the ReLU gate pattern; linearity in g gives the exact grid average J_mid = I + W_out·diag(ḡ)·W_in, ḡ = mean gate. Never sample; never materialize per-input Jacobians. **Mandatory once per run:** closed form vs `torch.func.jacrev` on ≥16 random inputs in float64, max relative error < 1e-6, else fail loudly.

Observables: M = W_U·J_mid (114×128); residue restriction M_p (113×128); D = W_U·(J_mid − I); centered variants C·M_p, C·D_p; residual-space offset projection with v = normalize(pinv(W_U,p) @ 1). Metrics: PR = (Σσ²)²/Σσ⁴ and r_90 (raw + centered), Fourier energy fractions on the output index, logit-lens distance (row spaces of M vs W_U), offset amplitude and fraction.

## Verification checklist (run before calling anything done)

1. Grokking at λ = 1: train acc > 0.99 by ~2k; test acc < 0.5 at 5k; > 0.99 by end.
2. Closed-form J_mid == jacrev (float64 check above).
3. Determinism: 200-step rerun at the same seed reproduces losses exactly.
4. Fourier sanity: top-5 frequencies carry the large majority of energy (outside the softmax offset) at the final λ=1 checkpoint.
5. Centering null: PR(C·G) − PR(G) is negligible for Gaussian G of matching shape (the pipeline cannot manufacture centering effects).
6. Full analysis pass over all checkpoints finishes in < 5 min.
7. Fresh-clone test: `uv sync && uv run train.py` runs at defaults and reproduces committed λ=1 curves at 3 spot-checked checkpoints.

## Publishing discipline (public repo)

- Every push leaves the README a valid stopping point.
- No history rewrites, no force-push, ever. Tag releases (v0.1.0, ...).
- No TODOs, dead code, or placeholder sections in committed files.
- Commit messages follow the claim ladder: state what was measured, not what
  it means.

## Session protocol

- Start structural changes in plan mode; one script per session; `/clear`
  between scripts.
- After edits, run the relevant checklist items and paste the numbers into
  the session before concluding.
- Prefer deleting code to abstracting it. A handful of flat scripts is the
  correct size for this repo.
