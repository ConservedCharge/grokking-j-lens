"""One grokking run: 1-layer transformer on (a+b) mod p, full-batch AdamW.

Produces checkpoints/<tag>/step_*.pt and results/train_<tag>.csv (+ .json config).
Model has NO LayerNorm and NO biases, on purpose: the only nonlinearity between
the post-attention residual (h_mid) and the pre-unembed residual (h_final) is the
position-wise MLP, so the per-input Jacobian is exactly

    J(x) = I + W_out @ diag(g(x)) @ W_in ,   g(x) = ReLU gate at the answer pos.

That exactness is what analyze.py depends on. Importing this module (for its
Transformer / make_data) has no side effects; training only runs under __main__.
"""

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# --- CONFIG (defaults; overridable via argparse in __main__) -----------------
SEED = 0
P = 113
VOCAB = P + 1  # residues 0..p-1 plus the '=' token (id = p)
D_MODEL = 128
N_HEADS = 4
D_HEAD = 32
D_MLP = 512
N_CTX = 3  # sequence is [a, b, =]
TRAIN_FRAC = 0.3  # fixed-seed split; rest is test
LR = 1e-3
BETAS = (0.9, 0.98)
WEIGHT_DECAY = 1.0  # this is lambda
N_STEPS = 40_000  # baseline (lambda = 1); sweep uses ~40k/lambda capped 250k
CKPT_START = 1  # log-uniform grid: geometric from step 1...
CKPT_RATIO = 1.05  # ...deduped, so every integer step < 1/(ratio-1) ~ 20 is kept
ANSWER_POS = 2  # loss + Jacobian live at the '=' position
# -----------------------------------------------------------------------------


class Transformer(nn.Module):
    """1-layer, attention-only-style block + MLP. No LayerNorm, no biases.

    Weight shapes are chosen so the analysis math reads off directly:
      W_in : (d_mlp, d_model)   pre  = W_in @ h_mid
      W_out: (d_model, d_mlp)   mlp  = W_out @ relu(pre)
      W_U  : (vocab, d_model)   logits = W_U @ h_final
    """

    def __init__(
        self,
        p=P,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        d_head=D_HEAD,
        d_mlp=D_MLP,
        n_ctx=N_CTX,
    ):
        super().__init__()
        vocab = p + 1
        s = 1.0 / math.sqrt(d_model)  # Nanda-style 1/sqrt(fan_in) init
        self.W_E = nn.Parameter(torch.randn(vocab, d_model) * s)
        self.W_pos = nn.Parameter(torch.randn(n_ctx, d_model) * s)
        self.W_Q = nn.Parameter(torch.randn(n_heads, d_model, d_head) * s)
        self.W_K = nn.Parameter(torch.randn(n_heads, d_model, d_head) * s)
        self.W_V = nn.Parameter(torch.randn(n_heads, d_model, d_head) * s)
        self.W_O = nn.Parameter(
            torch.randn(n_heads, d_head, d_model) / math.sqrt(d_head)
        )
        self.W_in = nn.Parameter(torch.randn(d_mlp, d_model) * s)
        self.W_out = nn.Parameter(torch.randn(d_model, d_mlp) / math.sqrt(d_mlp))
        self.W_U = nn.Parameter(torch.randn(vocab, d_model) * s)
        self.d_head = d_head
        self.register_buffer("mask", torch.tril(torch.ones(n_ctx, n_ctx)))

    def forward(self, x, return_gate=False):
        # x: (batch, n_ctx) token ids
        resid = self.W_E[x] + self.W_pos[None, : x.shape[1], :]  # (b, pos, d_model)
        q = torch.einsum("bpm,hmd->bphd", resid, self.W_Q)
        k = torch.einsum("bpm,hmd->bphd", resid, self.W_K)
        v = torch.einsum("bpm,hmd->bphd", resid, self.W_V)
        scores = torch.einsum("bphd,bqhd->bhpq", q, k) / math.sqrt(self.d_head)
        scores = scores.masked_fill(self.mask[None, None] == 0, -1e9)  # causal
        pattern = scores.softmax(dim=-1)
        z = torch.einsum("bhpq,bqhd->bphd", pattern, v)
        attn_out = torch.einsum("bphd,hdm->bpm", z, self.W_O)
        h_mid = resid + attn_out  # post-attention residual
        pre = torch.einsum("bpm,fm->bpf", h_mid, self.W_in)  # (b, pos, d_mlp)
        mlp_out = torch.einsum("bpf,mf->bpm", torch.relu(pre), self.W_out)
        h_final = h_mid + mlp_out  # pre-unembed residual
        logits = torch.einsum("bpm,vm->bpv", h_final, self.W_U)
        if return_gate:
            # gate (pre > 0) is what the closed-form Jacobian needs, per position
            return logits, h_mid, (pre > 0).to(resid.dtype)
        return logits


def make_data(p=P, train_frac=TRAIN_FRAC, seed=SEED, device="cpu"):
    """All p^2 pairs; fixed-seed permutation splits train/test. Returns full grid too."""
    a, b = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    a, b = a.flatten(), b.flatten()
    eq = torch.full_like(a, p)  # '=' token id = p
    x = torch.stack([a, b, eq], dim=1)  # (p*p, 3)
    y = (a + b) % p
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(x.shape[0], generator=g)
    n_train = int(train_frac * x.shape[0])
    tr, te = perm[:n_train], perm[n_train:]
    to = lambda t: t.to(device)
    return (to(x[tr]), to(y[tr]), to(x[te]), to(y[te]), to(x), to(y))


def checkpoint_steps(n_steps, start=CKPT_START, ratio=CKPT_RATIO):
    # Log-uniform checkpoint grid: geometric steps from `start`, deduped by
    # rounding. Below s ~ 1/(ratio-1) the rounded steps coincide, so every
    # early integer step is stored; beyond it the grid is uniform in log t,
    # the axis every clock / log-log slope test in this repo lives on.
    steps = {0, n_steps}
    s = float(start)
    while s <= n_steps:
        steps.add(int(round(s)))
        s *= ratio
    return sorted(steps)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _acc(logits, y):
    return (logits[:, ANSWER_POS].argmax(-1) == y).float().mean().item()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wd", type=float, default=WEIGHT_DECAY)
    ap.add_argument(
        "--steps", type=int, default=None, help="default: min(round(40000/wd), 250000)"
    )
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--tag", type=str, default=None)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    wd = args.wd
    n_steps = args.steps if args.steps is not None else min(round(40_000 / wd), 250_000)
    seed = args.seed
    tag = args.tag or f"wd{wd:g}"
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    set_seed(seed)
    ckpt_dir = Path("checkpoints") / tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    train_x, train_y, test_x, test_y, _, _ = make_data(P, TRAIN_FRAC, seed, device)
    model = Transformer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=BETAS, weight_decay=wd)
    ckpts = set(checkpoint_steps(n_steps))
    loss_fn = nn.CrossEntropyLoss()

    # config echoed beside results (CLAUDE.md: every results file carries config+seed)
    config = {k: v for k, v in globals().items() if k.isupper()}
    config.update(
        dict(
            WEIGHT_DECAY=wd,
            N_STEPS=n_steps,
            SEED=seed,
            TAG=tag,
            DEVICE=device,
            LR=LR,
            BETAS=list(BETAS),
            N_CHECKPOINTS=len(ckpts),
            N_TRAIN=int(train_x.shape[0]),
            N_TEST=int(test_x.shape[0]),
        )
    )
    Path(f"results/train_{tag}.json").write_text(
        json.dumps(config, default=str, indent=2)
    )

    cols = [
        "step",
        "train_loss",
        "test_loss",
        "train_acc",
        "test_acc",
        "norm_W_E",
        "norm_W_pos",
        "norm_W_Q",
        "norm_W_K",
        "norm_W_V",
        "norm_W_O",
        "norm_W_in",
        "norm_W_out",
        "norm_W_U",
    ]
    csv_path = Path(f"results/train_{tag}.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(cols)

        print(
            f"[{tag}] wd={wd} steps={n_steps} ckpts={len(ckpts)} device={device} "
            f"train={train_x.shape[0]} test={test_x.shape[0]}"
        )
        t0 = time.perf_counter()
        for step in range(n_steps + 1):
            logits = model(train_x)
            train_loss = loss_fn(logits[:, ANSWER_POS], train_y)

            if step == 0:
                init = train_loss.item()
                assert (
                    4.0 < init < 5.5
                ), f"init loss {init:.3f} not ~ln(vocab)={math.log(VOCAB):.3f}"

            if step in ckpts:
                with torch.no_grad():
                    test_logits = model(test_x)
                    test_loss = loss_fn(test_logits[:, ANSWER_POS], test_y).item()
                    tr_acc, te_acc = _acc(logits, train_y), _acc(test_logits, test_y)
                    norms = [
                        model.get_parameter(p).norm().item()
                        for p in [
                            "W_E",
                            "W_pos",
                            "W_Q",
                            "W_K",
                            "W_V",
                            "W_O",
                            "W_in",
                            "W_out",
                            "W_U",
                        ]
                    ]
                writer.writerow(
                    [step, train_loss.item(), test_loss, tr_acc, te_acc] + norms
                )
                f.flush()
                torch.save(
                    {"step": step, "model": model.state_dict()},
                    ckpt_dir / f"step_{step:07d}.pt",
                )
                print(
                    f"  step {step:>7}  train_loss {train_loss.item():.4f}  "
                    f"test_loss {test_loss:.4f}  train_acc {tr_acc:.3f}  test_acc {te_acc:.3f}"
                )

            if step < n_steps:
                opt.zero_grad(set_to_none=True)
                train_loss.backward()
                opt.step()

        print(f"[{tag}] done in {time.perf_counter()-t0:.1f}s -> {csv_path}")
