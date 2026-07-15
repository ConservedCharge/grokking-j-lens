"""J-lens structural metrics over the checkpoints of one run.

Reads checkpoints/<tag>/step_*.pt (written by train.py) and emits
results/analysis_<tag>.csv with, per checkpoint, the order parameters we test:

  M = W_U @ J_mid ,    J_mid = I + W_out @ diag(g_bar) @ W_in

where g_bar_i is the fraction of the full p^2 grid on which MLP neuron i fires at
the answer position. Because J(x) = I + W_out diag(g(x)) W_in is *linear in the
gate* g(x) in {0,1}^d_mlp (no LayerNorm, no biases -> the only nonlinearity
between h_mid and h_final is the position-wise ReLU MLP), the exact grid average
is the closed form above: one forward pass collects g_bar, one matmul builds
J_mid. We never materialize per-input Jacobians or sample.

Metrics per checkpoint:
  PR        participation ratio of M's singular values, (Σσ²)²/Σσ⁴ (scale-invariant)
  r90       min k whose top-k σ² capture >= 90% of Σσ²
  e_uniform/e_key/e_other
            Fourier energy fractions of M_p (residue rows only) over the output
            index c, in the orthonormal DFT basis on Z_p; key frequencies =
            top-5 by energy at the final λ=1 ckpt, frozen
            (results/key_freqs.json) across all runs/panels
  ll_ang    mean principal angle (rad) between the dominant (top-r90) row
            subspaces of M and of W_U -- what the J-lens adds over the logit lens
  jtrain    ||J_train - J_grid||_F / ||J_grid||_F (stretch: memorization diagnostic)

Observation vs interpretation stay separate: this script only measures.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from train import ANSWER_POS, P, Transformer, make_data

# --- CONFIG (defaults; overridable via argparse) -----------------------------
TAG = "wd1"
KEYFREQS_JSON = "results/key_freqs.json"  # frozen top-5 key frequencies (shared)
N_KEY = 5
JACREV_N = 16  # random grid inputs for the float64 verification
JACREV_TOL = 1e-6  # max relative error allowed vs torch.func.jacrev
RANK_EPS = 1e-3  # σ/σ_max threshold when counting effective rank for angles
# -----------------------------------------------------------------------------


def load_model(ckpt_path, device):
    sd = torch.load(ckpt_path, map_location=device)["model"]
    model = Transformer().to(device)
    model.load_state_dict(sd)
    model.eval()
    return model


@torch.no_grad()
def gate_mean(model, x):
    """g_bar over inputs x: fraction firing per MLP neuron at the answer pos."""
    _, _, gate = model(x, return_gate=True)  # gate: (b, pos, d_mlp)
    return gate[:, ANSWER_POS].mean(dim=0)  # (d_mlp,)


def build_J_mid(model, g_bar):
    """J_mid = I + W_out @ diag(g_bar) @ W_in, shape (d_model, d_model)."""
    W_in, W_out = model.W_in, model.W_out  # (d_mlp,d_model), (d_model,d_mlp)
    d_model = W_in.shape[1]
    I = torch.eye(d_model, device=W_in.device, dtype=W_in.dtype)
    return I + W_out @ (
        g_bar[:, None] * W_in
    )  # diag(g_bar) @ W_in = g_bar[:,None]*W_in


def verify_jacobian(model, grid_x, device):
    """Compare closed-form J(x) against torch.func.jacrev in float64 (once/run).

    The MLP is position-wise, so h_final at the answer position is
        f(h) = h + W_out @ relu(W_in @ h)
    a function of the answer-position h_mid vector alone. Its Jacobian is
    I + W_out diag(1[W_in h > 0]) W_in = I + W_out diag(g(x)) W_in, i.e. exactly
    the per-input closed form we then average. Verifying this per-input identity
    is what licenses averaging g -> g_bar.
    """
    from torch.func import jacrev, vmap

    m = Transformer().to("cpu").double()
    m.load_state_dict({k: v.double() for k, v in model.state_dict().items()})
    m.eval()
    W_in, W_out = m.W_in.detach(), m.W_out.detach()

    idx = torch.randperm(grid_x.shape[0])[:JACREV_N]
    x = grid_x[idx].to("cpu")
    with torch.no_grad():
        _, h_mid, gate = m(x, return_gate=True)
    h = h_mid[:, ANSWER_POS].detach()  # (n, d_model), float64
    g = gate[:, ANSWER_POS].detach()  # (n, d_mlp), float64

    def f(hvec):
        return hvec + W_out @ torch.relu(W_in @ hvec)

    J_auto = vmap(jacrev(f))(h)  # (n, d_model, d_model)
    I = torch.eye(W_in.shape[1], dtype=torch.float64)
    J_closed = I[None] + torch.einsum("mf,nf,fd->nmd", W_out, g, W_in)
    rel = (J_auto - J_closed).norm() / J_auto.norm()
    max_rel = ((J_auto - J_closed).abs() / (J_auto.abs() + 1e-30)).max().item()
    ok = rel.item() < JACREV_TOL
    print(
        f"[verify] closed-form J vs jacrev (n={JACREV_N}, float64): "
        f"rel_fro={rel.item():.2e} max_elt_rel={max_rel:.2e} -> "
        f"{'OK' if ok else 'FAIL'}"
    )
    if not ok:
        raise SystemExit(
            f"Jacobian verification failed: rel {rel.item():.2e} >= {JACREV_TOL}"
        )


def dft_basis(p, device):
    """Orthonormal real DFT basis on Z_p over the output index c.

    Returns list of (freq_label, F_k) where F_k has shape (p, ncols):
      freq 0 (uniform): single column 1/√p
      freq k=1..(p-1)/2: two columns √(2/p)·cos(2πkc/p), √(2/p)·sin(2πkc/p)
    Columns across all F_k form an orthonormal (p x p) basis.
    """
    c = torch.arange(p, dtype=torch.float32, device=device)
    basis = [(0, torch.full((p, 1), 1.0 / math.sqrt(p), device=device))]
    for k in range(1, (p - 1) // 2 + 1):
        ang = 2 * math.pi * k * c / p
        cos = math.sqrt(2.0 / p) * torch.cos(ang)
        sin = math.sqrt(2.0 / p) * torch.sin(ang)
        basis.append((k, torch.stack([cos, sin], dim=1)))  # (p, 2)
    return basis


def fourier_energies(M_p, basis):
    """Energy fraction ||F_kᵀ M_p||_F² / ||M_p||_F² per frequency (dict k->frac)."""
    total = (M_p**2).sum().item()
    out = {}
    for k, F in basis:
        out[k] = ((F.T @ M_p) ** 2).sum().item() / total
    return out


def singular_metrics(M):
    """PR = (Σσ²)²/Σσ⁴ and r90 = min k with top-k σ² >= 90% of Σσ²."""
    sv = torch.linalg.svdvals(M)
    s2 = sv**2
    pr = (s2.sum() ** 2 / (s2**2).sum()).item()
    frac = torch.cumsum(s2, 0) / s2.sum()
    r90 = int((frac < 0.90).sum().item()) + 1
    return pr, r90, sv


def principal_angle(M, W_U, r):
    """Mean principal angle (rad) between the top-r row subspaces of M and W_U.

    Row space = span of the leading right singular vectors. A small angle means
    the J-lens reads out along the same dominant token directions as the raw
    logit lens (J = I); a growing angle is what the J-lens adds.
    """

    def top_right(A, k):
        _, _, Vh = torch.linalg.svd(A, full_matrices=False)
        return Vh[:k]  # (k, d_model), orthonormal rows

    r = max(1, min(r, M.shape[0], M.shape[1]))
    Qm, Qu = top_right(M, r), top_right(W_U, r)
    s = torch.linalg.svdvals(Qm @ Qu.T).clamp(-1, 1)  # cosines of principal angles
    return torch.arccos(s).mean().item()


def analyze(tag, device, keyfreqs_json, set_keyfreqs):
    ckpt_dir = Path("checkpoints") / tag
    ckpts = sorted(ckpt_dir.glob("step_*.pt"))
    if not ckpts:
        raise SystemExit(f"no checkpoints in {ckpt_dir}")
    train_x, _, _, _, grid_x, _ = make_data(device=device)

    # one-time closed-form vs jacrev verification, on the final checkpoint
    verify_jacobian(load_model(ckpts[-1], device), grid_x, device)

    basis = dft_basis(P, device)

    # frozen key frequencies: load if present, else define from this run's final ckpt
    kf_path = Path(keyfreqs_json)
    if kf_path.exists() and not set_keyfreqs:
        key_freqs = set(json.loads(kf_path.read_text())["key_freqs"])
        print(f"[keyfreqs] loaded {sorted(key_freqs)} from {kf_path}")
    else:
        model = load_model(ckpts[-1], device)
        g_bar = gate_mean(model, grid_x)
        M = model.W_U @ build_J_mid(model, g_bar)
        e = fourier_energies(M[:P], basis)
        key_freqs = set(
            sorted((k for k in e if k != 0), key=lambda k: e[k], reverse=True)[:N_KEY]
        )
        kf_path.parent.mkdir(parents=True, exist_ok=True)
        kf_path.write_text(
            json.dumps(
                {
                    "key_freqs": sorted(key_freqs),
                    "from_tag": tag,
                    "from_step": torch.load(ckpts[-1], map_location="cpu")["step"],
                },
                indent=2,
            )
        )
        print(
            f"[keyfreqs] defined {sorted(key_freqs)} from {tag} final ckpt -> {kf_path}"
        )

    cols = ["step", "PR", "r90", "e_uniform", "e_key", "e_other", "ll_ang", "jtrain"]
    out_path = Path(f"results/analysis_{tag}.csv")
    with open(out_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for cp in ckpts:
            step = torch.load(cp, map_location="cpu")["step"]
            model = load_model(cp, device)
            g_bar = gate_mean(model, grid_x)
            J_grid = build_J_mid(model, g_bar)
            M = model.W_U @ J_grid  # (vocab, d_model)

            pr, r90, _ = singular_metrics(M)
            e = fourier_energies(M[:P], basis)  # residue rows only
            e_uniform = e[0]
            e_key = sum(e[k] for k in key_freqs)
            e_other = 1.0 - e_uniform - e_key
            ll = principal_angle(M, model.W_U, r90)

            g_bar_tr = gate_mean(model, train_x)
            J_train = build_J_mid(model, g_bar_tr)
            jtrain = ((J_train - J_grid).norm() / J_grid.norm()).item()

            w.writerow([step, pr, r90, e_uniform, e_key, e_other, ll, jtrain])
            fh.flush()
    print(f"[{tag}] {len(ckpts)} checkpoints -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, default=TAG)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--keyfreqs", type=str, default=KEYFREQS_JSON)
    ap.add_argument(
        "--set-keyfreqs",
        action="store_true",
        help="(re)define the frozen key-frequency set from this run's final ckpt",
    )
    args = ap.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    analyze(args.tag, device, args.keyfreqs, args.set_keyfreqs)
