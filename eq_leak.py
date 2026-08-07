"""How far is the residue-uniform logit direction from an exact flat direction?

The README calls the k=0 (uniform over residues) mode of M_p "a uniform logit
offset the softmax is exactly blind to". That is not exact here: the loss is a
V-way softmax over V = p+1 = 114 logits (train.py: CrossEntropyLoss on
logits[:, ANSWER_POS], no slice, no mask), and the '=' token (id = p) is never a
label but is always a competing class. So the exact flat direction of the loss is

    u_all = 1_V / sqrt(V)          exact zero mode (a shift of ALL logits)

while the direction the k=0 Fourier mode of M_p actually corresponds to is

    u_res = (1_p , 0) / sqrt(p)    uniform over residues, zero on '='

and these differ. This script quantifies the difference, per checkpoint:

  1. P('='): mean and max over the train set. The exact directional derivative
     of the loss along the residue-uniform shift is dL/dc = -mean P('='), since
     sum_{c<p} (pi_c - y_c) = (1 - pi_=) - 1 = -pi_=. So mean P('=') IS the
     absolute size of the leak, in loss units.
  2. Geometric alignment |<G, U>| / ||G||_F of the logit-space loss gradient
     G = dL/dZ (shape (N, V)) with U = 1_N (x) u / sqrt(N), for u in
     {u_res, u_all}. u_all is the numerical control: it must come out at
     roundoff. Reported both batch-aggregated and per-example.

     Numerics: summing G against u_res means adding V terms whose total is
     ~1e-13 while the partial sums are ~1 -- catastrophic cancellation that fp32
     cannot survive (the exact-zero control alone returns 6e-3). Everything from
     the logits onward is therefore done in float64, and the *primary* value is
     the cancellation-free closed form
         <G, U_res> = -mean(pi_=) / sqrt(N p) ,   <G, U_all> = 0 exactly,
     with the autograd number kept beside it as validation (analytic_err). Where
     the two disagree it is the autograd column that has hit its precision
     floor, and align_all measures exactly where that floor is. The model
     forward stays fp32, as trained.
  3. Whether the realized offset in M is closer to u_all than to u_res: the
     residue-mean row m_bar = (1/p) sum_{c<p} M[c,:] vs the '=' row M[p,:]. If
     they co-move (cosine ~ 1, norms comparable) the realized direction is
     nearly the exact zero mode and the leak is cosmetic. frac_perp is the
     decisive scalar: the fraction of the residue-uniform component of M that is
     NOT an exact zero mode, i.e. the part along u_res orthogonalized against
     u_all.

Reads checkpoints/<tag>/step_*.pt; writes results/eq_leak_<tag>.csv and a
sibling .json with config + seed. Observation only; interpretation stays in the
README.
"""

import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from train import ANSWER_POS, P, make_data, set_seed
from analyze import build_J_mid, gate_mean, load_model

# --- CONFIG ------------------------------------------------------------------
TAG = "wd1"
SEED = 0  # must match the run's seed: fixes the train/test split
VOCAB = P + 1  # 114 = residues 0..p-1 plus '=' (id = p)
# t*(M), t*(J_mid-I), t_grok for wd1 (results/two_clock_table.csv, theta=15)
KEY_STEPS = [1746, 1833, 5107]
# The offset mode only carries appreciable energy in a window; comparing m_bar to
# the '=' row outside it compares two vectors one of which is ~0, so the
# co-movement statistics are reported conditioned on this window. e_uniform is
# the k=0 Fourier energy fraction of M_p, from results/analysis_<tag>.csv.
E_UNIFORM_MIN = 0.25
# -----------------------------------------------------------------------------

COLS = [
    "step",
    "p_eq_mean",  # mean_x P('=' | x), train set   [= |dL/dc| along u_res, exactly]
    "p_eq_max",  # max over the train set
    "p_eq_mean_grid",  # mean over the full p^2 grid (train + held out)
    "align_res",  # |<G, U_res>| / ||G||_F   (closed form; batch-aggregated)
    "align_res_ag",  # same, from autograd    (validation of the closed form)
    "align_all",  # |<G, U_all>| / ||G||_F   (exact zero mode -> roundoff floor)
    "align_res_ex_mean",  # per-example |<g_i, u_res>| / ||g_i||, mean
    "align_res_ex_max",  # per-example, max
    "analytic_err",  # |autograd - closed form| / |closed form|
    "cos_mbar_meq",  # cosine between the residue-mean row of M and its '=' row
    "norm_ratio_meq",  # ||M['=']|| / ||m_bar||
    "frac_perp",  # ||u_perp^T M|| / ||u_res^T M||
]


def directions(device):
    """u_res, u_all, and u_perp = u_res orthogonalized against u_all (all unit)."""
    u_all = torch.full((VOCAB,), 1.0 / math.sqrt(VOCAB), device=device)
    u_res = torch.zeros(VOCAB, device=device)
    u_res[:P] = 1.0 / math.sqrt(P)
    u_perp = u_res - (u_res @ u_all) * u_all
    return u_res, u_all, u_perp / u_perp.norm()


def logit_grad(model, x, y, loss_fn):
    """dL/dZ at the answer position, Z = logits[:, ANSWER_POS], shape (N, V).

    Forward in fp32 (as trained), then float64 from the logits onward: the
    projections below cancel ~1 down to ~1e-13 and fp32 cannot carry that.
    """
    with torch.no_grad():
        logits = model(x)
    z = logits[:, ANSWER_POS].detach().double().clone().requires_grad_(True)
    loss = loss_fn(z, y)
    (g,) = torch.autograd.grad(loss, z)
    return z.detach(), g


def alignment(G, u):
    """|<G, U>| / ||G||_F with U = 1_N (x) u / sqrt(N), unit-norm in R^(N x V)."""
    n = G.shape[0]
    return abs(((G @ u).sum() / math.sqrt(n)).item()) / G.norm().item()


def row(cp, train_x, train_y, grid_x, u_res, u_all, u_perp, loss_fn, device):
    step = torch.load(cp, map_location="cpu")["step"]
    model = load_model(cp, device)

    z, G = logit_grad(model, train_x, train_y, loss_fn)
    pi_eq = z.softmax(-1)[:, P]  # P('=') per train example
    n, gnorm = G.shape[0], G.norm().item()

    # closed form (no cancellation): <G, U_res> = -mean(pi_eq)/sqrt(N p); and
    # per example |<g_i, u_res>|/||g_i|| = (pi_eq_i/sqrt(p)) / ||pi_i - y_i||.
    closed = -pi_eq.mean().item() / math.sqrt(n * P)
    autograd = ((G @ u_res.double()).sum() / math.sqrt(n)).item()
    err = abs(autograd - closed) / abs(closed) if closed != 0 else float("nan")
    per_ex = (pi_eq / math.sqrt(P)) / (G.norm(dim=1) * n)

    with torch.no_grad():
        pi_eq_grid = model(grid_x)[:, ANSWER_POS].softmax(-1)[:, P].mean().item()

    # realized offset in M: residue-mean row vs the '=' row
    M = model.W_U @ build_J_mid(model, gate_mean(model, grid_x))  # (V, d_model)
    m_bar = M[:P].mean(0)
    m_eq = M[P]
    cos = (m_bar @ m_eq / (m_bar.norm() * m_eq.norm())).item()

    return [
        step,
        pi_eq.mean().item(),
        pi_eq.max().item(),
        pi_eq_grid,
        abs(closed) / gnorm,
        abs(autograd) / gnorm,
        alignment(G, u_all.double()),
        per_ex.mean().item(),
        per_ex.max().item(),
        err,
        cos,
        (m_eq.norm() / m_bar.norm()).item(),
        ((u_perp @ M).norm() / (u_res @ M).norm()).item(),
    ]


def load_e_uniform(tag, steps):
    """k=0 Fourier energy fraction of M_p per step, from results/analysis_<tag>.csv."""
    by_step = {
        int(float(r["step"])): float(r["e_uniform"])
        for r in csv.DictReader(open(f"results/analysis_{tag}.csv"))
    }
    return np.array([by_step[int(s)] for s in steps])


def main(tag=TAG):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(SEED)
    train_x, train_y, _, _, grid_x, _ = make_data(seed=SEED, device=device)
    u_res, u_all, u_perp = directions(device)
    loss_fn = nn.CrossEntropyLoss()

    ckpts = sorted((Path("checkpoints") / tag).glob("step_*.pt"))
    if not ckpts:
        raise SystemExit(f"no checkpoints in checkpoints/{tag}")
    rows = [
        row(cp, train_x, train_y, grid_x, u_res, u_all, u_perp, loss_fn, device)
        for cp in ckpts
    ]

    with open(f"results/eq_leak_{tag}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLS)
        w.writerows(rows)
    Path(f"results/eq_leak_{tag}.json").write_text(
        json.dumps(
            {
                "source_script": "eq_leak.py",
                "tag": tag,
                "columns": COLS,
                "n_checkpoints": len(rows),
                "u_res": "(1_p, 0)/sqrt(p): uniform over residues, zero on '='",
                "u_all": "1_V/sqrt(V): uniform over all V logits (exact zero mode)",
                "u_res_dot_u_all": math.sqrt(P / VOCAB),
                "gradient": "autograd dL/dZ, Z = logits[:, ANSWER_POS], train set, "
                "CrossEntropyLoss(reduction='mean')",
                "train_config": json.loads(Path(f"results/train_{tag}.json").read_text()),
            },
            indent=2,
        )
        + "\n"
    )

    a = np.array(rows, dtype=float)

    def c(name):
        return a[:, COLS.index(name)]

    print(f"[{tag}] {len(rows)} checkpoints -> results/eq_leak_{tag}.csv (+ .json)")
    print(f"  <u_res, u_all> = {math.sqrt(P / VOCAB):.6f}  "
          f"(angle {math.degrees(math.acos(math.sqrt(P / VOCAB))):.2f} deg)")
    print(f"  align_all (exact zero mode)   : max {c('align_all').max():.2e}  "
          f"median {np.median(c('align_all')):.2e}   [float64 roundoff floor]")
    print(f"  align_res (closed form)       : max {c('align_res').max():.2e}  "
          f"median {np.median(c('align_res')):.2e}")
    print(f"  align_res (autograd)          : max {c('align_res_ag').max():.2e}  "
          f"median {np.median(c('align_res_ag')):.2e}")
    print(f"  per-example align_res         : max {c('align_res_ex_max').max():.2e}  "
          f"median {np.median(c('align_res_ex_mean')):.2e}")
    print(f"  P('=') mean, train            : max {c('p_eq_mean').max():.2e}  "
          f"median {np.median(c('p_eq_mean')):.2e}")
    print(f"  P('=') max,  train            : max {c('p_eq_max').max():.2e}")
    print(f"  P('=') mean, full grid        : max {c('p_eq_mean_grid').max():.2e}  "
          f"median {np.median(c('p_eq_mean_grid')):.2e}")
    # where autograd still tracks the closed form, and where it has bottomed out
    ok = c("analytic_err") < 0.01
    print(f"  autograd within 1% of closed form: {ok.sum()}/{len(a)} checkpoints "
          f"(fails where |<G,U_res>| sinks under the roundoff floor)")

    # --- co-movement of the realized offset, conditioned on the offset window --
    e_unif = load_e_uniform(tag, c("step"))
    win = e_unif > E_UNIFORM_MIN
    print(f"\n  co-movement of m_bar with the '=' row of M "
          f"(m_bar ~ 0 outside the offset window, so condition on it):")
    print(f"{'':4}{'window':28} {'n':>4} {'cos(m_bar,M[=])':>16} "
          f"{'||M[=]||/||m_bar||':>19} {'frac_perp':>10}")
    for name, m in (("all checkpoints", np.ones(len(a), bool)),
                    (f"e_uniform > {E_UNIFORM_MIN:g}", win)):
        print(f"{'':4}{name:28} {m.sum():>4} {np.median(c('cos_mbar_meq')[m]):>16.4f} "
              f"{np.median(c('norm_ratio_meq')[m]):>19.2f} "
              f"{np.median(c('frac_perp')[m]):>10.4f}")

    # --- the three steps the README quotes ------------------------------------
    print(f"\n  at t*(M) / t*(J_mid-I) / t_grok:")
    print(f"{'':4}{'step':>7} {'P(=) train':>11} {'P(=) grid':>11} {'align_res':>11} "
          f"{'align_all':>11} {'cos':>7} {'frac_perp':>10}")
    for t in KEY_STEPS:
        i = int(np.argmin(abs(c("step") - t)))
        print(f"{'':4}{c('step')[i]:>7.0f} {c('p_eq_mean')[i]:>11.2e} "
              f"{c('p_eq_mean_grid')[i]:>11.2e} {c('align_res')[i]:>11.2e} "
              f"{c('align_all')[i]:>11.2e} {c('cos_mbar_meq')[i]:>7.4f} "
              f"{c('frac_perp')[i]:>10.4f}")
    return a


if __name__ == "__main__":
    main()
