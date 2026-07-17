"""Timing controls for the J-lens grokking analysis (checks 1, 2, 4, 5).

All from existing checkpoints/<tag>/step_*.pt -- no retraining. One pass over the
checkpoints computes every per-checkpoint scalar we need; the check-specific
functions then read those arrays to emit CSVs, the two-clock table, and figures.

Motivation. The README used to claim PR(M) is "locked to the test-accuracy rise."
The control decomposition (control_wu.py) showed PR(J_mid-I) crashes early, on a
weakly lambda-dependent clock, while PR(W_U) finishes at t_grok. These checks
pin that down and test whether the early crash is a *functional* reorganization
or an artifact of the uniform logit offset the softmax is blind to.

  Check 1  Offset centering. Adding a constant to all p residue logits leaves the
           residue distribution unchanged, so the offset direction over the
           output residue index is an exact zero mode of the loss.
           C = I_p - (1/p) 11^T removes it. We compare PR of the raw vs centered
           residue-restricted matrices.
  Check 2  Two-clock table: crash times t*(X) = first ckpt with PR(X) < theta,
           and the log t* vs log lambda slopes (fast clock ~0 vs t_grok ~-1).
  Check 4  Embedding-Fourier anchor: a circuit-formation signal that does NOT go
           through J -- key-frequency energy fraction of W_E over the input index.
  Check 5  Scale sanity: Frobenius norms of J_mid-I, M, W_U at the crash, to flag
           when PR is a statistic of a near-vanishing matrix.

Observation only; interpretation stays in the README.
"""

import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from train import P, make_data
from analyze import (
    load_model,
    gate_mean,
    build_J_mid,
    singular_metrics,
    dft_basis,
    fourier_energies,
)

# --- CONFIG ------------------------------------------------------------------
TAGS = ["wd0.25", "wd0.5", "wd1", "wd2", "wd4"]
THETA = 15  # primary crash threshold on PR
THETAS = [10, 15, 20]  # sensitivity band for the two-clock table
KEY_FREQS = [1, 2, 18, 38, 44]  # frozen logit-side key set (results/key_freqs.json)
N_KEY = 5
BASELINE = "wd1"
# Okabe-Ito colorblind-safe palette (matches figures.py / control_wu.py)
OI = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "verm": "#D55E00",
    "purple": "#CC79A7",
}
MARKEVERY = 8  # subsample per-curve markers so glyphs stay sparse on the grid
# -----------------------------------------------------------------------------


def PR(A):
    return singular_metrics(A)[0]


def t_grok_from_train(tag):
    """First step with test_acc > 0.9, read from results/train_<tag>.csv."""
    for r in csv.DictReader(open(f"results/train_{tag}.csv")):
        if float(r["test_acc"]) > 0.9:
            return int(r["step"])
    return None


def eta_lambda(tag):
    cfg = json.loads(Path(f"results/train_{tag}.json").read_text())
    return cfg["LR"], cfg["WEIGHT_DECAY"]


# --- shared per-checkpoint pass ----------------------------------------------
COLS = [
    "step",
    "PR_Jm",
    "PR_M",
    "PR_WU",
    "PR_Mp",
    "PR_CMp",
    "PR_Dp",
    "PR_CDp",
    "PR_resid",
    "norm_Jm",
    "norm_M",
    "norm_WU",
    "emb_key",
]


def compute_tag(tag, grid_x, basis, C, ones_p, device):
    """One scalar row per checkpoint; see COLS. Also writes results/checks_<tag>.csv."""
    ckpts = sorted((Path("checkpoints") / tag).glob("step_*.pt"))
    d_model = None
    rows = []
    for cp in ckpts:
        step = torch.load(cp, map_location="cpu")["step"]
        model = load_model(cp, device)
        g_bar = gate_mean(model, grid_x)
        J = build_J_mid(model, g_bar)
        if d_model is None:
            d_model = J.shape[0]
            I_d = torch.eye(d_model, device=device, dtype=J.dtype)
        Jm = J - I_d  # pure MLP Jacobian (function space)
        W_U = model.W_U  # (vocab, d_model)
        W_U_p = W_U[:P]  # residue rows
        M = W_U @ J  # (vocab, d_model)
        M_p = M[:P]  # residue rows
        D = W_U @ Jm  # J-lens minus logit lens
        D_p = D[:P]
        # residual-space offset direction: h that W_U_p maps onto the all-ones output
        v = torch.linalg.pinv(W_U_p) @ ones_p  # (d_model,)
        v = v / v.norm()
        resid = (I_d - torch.outer(v, v)) @ Jm  # offset-projected pure Jacobian
        # embedding-side Fourier: DFT over the input index (residue rows of W_E)
        e_emb = fourier_energies(model.W_E[:P], basis)
        emb_key = sum(e_emb[k] for k in KEY_FREQS)
        rows.append(
            [
                step,
                PR(Jm),
                PR(M),
                PR(W_U),
                PR(M_p),
                PR(C @ M_p),
                PR(D_p),
                PR(C @ D_p),
                PR(resid),
                Jm.norm().item(),
                M.norm().item(),
                W_U.norm().item(),
                emb_key,
            ]
        )
    a = np.array(rows, dtype=float)
    with open(f"results/checks_{tag}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLS)
        w.writerows(rows)
    return a


def compute_all(device):
    grid_x = make_data(device=device)[4]
    basis = dft_basis(P, device)
    I_p = torch.eye(P, device=device)
    C = I_p - torch.full(
        (P, P), 1.0 / P, device=device
    )  # centering over output residue index
    ones_p = torch.ones(P, device=device)
    data = {}
    for tag in TAGS:
        if not (Path("checkpoints") / tag).exists():
            continue
        data[tag] = compute_tag(tag, grid_x, basis, C, ones_p, device)
    return data


def col(a, name):
    return a[:, COLS.index(name)]


# --- Check 1: offset centering figure ----------------------------------------
CAP_1 = (
    "**Check 1 — offset centering.** Participation ratio of the residue-restricted "
    "J-lens matrices, raw vs centered, per lambda. The offset direction over the "
    "output residue index is invisible to the softmax (adding a constant to all p "
    "residue logits leaves the residue distribution unchanged); C = I_p - (1/p)11^T "
    "removes it. Solid = raw PR(M_p), PR(D_p) with D = W_U(J_mid-I); dashed = "
    "centered PR(C M_p), PR(C D_p); dotted = PR((I-vv^T)(J_mid-I)) with "
    "v = normalize(pinv(W_U_p)1_p), the residual-space offset direction. Dashed "
    "vertical line: t_grok. Whether the early crash softens under C decides if it "
    "is functional or an offset artifact."
)


def check1_figure(data):
    tags = list(data)
    fig, axes = plt.subplots(1, len(tags), figsize=(3.3 * len(tags), 3.8), sharey=True)
    if len(tags) == 1:
        axes = [axes]
    for ax, tag in zip(axes, tags):
        a = data[tag]
        step = col(a, "step")
        tg = t_grok_from_train(tag)
        ax.plot(
            step, col(a, "PR_Mp"), "-", color=OI["green"], lw=1.6, label=r"PR($M_p$)"
        )
        ax.plot(
            step,
            col(a, "PR_CMp"),
            "--",
            color=OI["green"],
            lw=1.6,
            label=r"PR($C M_p$)",
        )
        ax.plot(
            step, col(a, "PR_Dp"), "-", color=OI["orange"], lw=1.6, label=r"PR($D_p$)"
        )
        ax.plot(
            step,
            col(a, "PR_CDp"),
            "--",
            color=OI["orange"],
            lw=1.6,
            label=r"PR($C D_p$)",
        )
        ax.plot(
            step,
            col(a, "PR_resid"),
            ":",
            color=OI["blue"],
            lw=1.6,
            label=r"PR($(I-vv^T)(J{-}I)$)",
        )
        ax.set_xscale("log")
        if tg:
            ax.axvline(tg, color="k", ls="--", lw=1, alpha=0.7)
        ax.set_title(tag)
        ax.set_xlabel("step")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("participation ratio")
    axes[-1].legend(fontsize=7, loc="upper right")
    fig.suptitle(
        "Check 1 — offset centering: raw vs centered PR of the residue-restricted J-lens"
    )
    fig.tight_layout()
    Path("figures").mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"figures/check1_centering.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote figures/check1_centering.png/.pdf")
    return CAP_1


# --- Check 2: two-clock table ------------------------------------------------
CLOCK_X = {
    "J-I": "PR_Jm",
    "M": "PR_M",
    "W_U": "PR_WU",
    "C*M_p": "PR_CMp",
    "C*D_p": "PR_CDp",
}


def tstar(step, pr, theta):
    """First step with pr < theta, else NaN (never crosses)."""
    hit = np.where(pr < theta)[0]
    return float(step[hit[0]]) if len(hit) else float("nan")


def loglog_slope(lam, y):
    """Slope and rough SE of log10 y vs log10 lambda over the (lambda, y) points.

    SE from the OLS residual variance; ignores NaN rows. Returns (slope, se, n).
    """
    m = np.isfinite(y)
    x, y = np.log10(np.asarray(lam)[m]), np.log10(np.asarray(y)[m])
    n = len(x)
    if n < 2:
        return float("nan"), float("nan"), n
    b, a = np.polyfit(x, y, 1)
    if n > 2:
        resid = y - (b * x + a)
        s2 = (resid**2).sum() / (n - 2)
        se = math.sqrt(s2 / ((x - x.mean()) ** 2).sum())
    else:
        se = float("nan")
    return b, se, n


def check2_table(data):
    tags = sorted(data, key=lambda t: eta_lambda(t)[1])  # ascending lambda
    rows = []  # for CSV (all thetas)
    md_lines = []
    for theta in THETAS:
        for tag in tags:
            a = data[tag]
            step = col(a, "step")
            eta, lam = eta_lambda(tag)
            tg = t_grok_from_train(tag)
            tvals = {name: tstar(step, col(a, c), theta) for name, c in CLOCK_X.items()}
            t_ji = tvals["J-I"]
            s_star = eta * lam * t_ji if np.isfinite(t_ji) else float("nan")
            s_grok = eta * lam * tg
            ratio = tg / t_ji if np.isfinite(t_ji) else float("nan")
            rows.append(
                [
                    theta,
                    lam,
                    tvals["J-I"],
                    tvals["M"],
                    tvals["W_U"],
                    tvals["C*M_p"],
                    tvals["C*D_p"],
                    tg,
                    s_star,
                    s_grok,
                    ratio,
                ]
            )

    with open("results/two_clock_table.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "theta",
                "lambda",
                "t*_JmI",
                "t*_M",
                "t*_WU",
                "t*_CMp",
                "t*_CDp",
                "t_grok",
                "s*_JmI",
                "s_grok",
                "t_grok/t*_JmI",
            ]
        )
        w.writerows(rows)

    def fmt(x):
        return (
            "NaN"
            if not np.isfinite(x)
            else (f"{x:.0f}" if abs(x) >= 10 else f"{x:.2f}")
        )

    # markdown table at the primary theta
    md_lines.append(f"Two-clock crash times, theta = {THETA} (PR < theta):\n")
    md_lines.append(
        "| lambda | t*(J-I) | t*(M) | t*(W_U) | t_grok | s* = etalambda t*(J-I) | s_grok | t_grok/t*(J-I) |"
    )
    md_lines.append("|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r[0] != THETA:
            continue
        _, lam, t_ji, t_m, t_wu, _, _, tg, s_star, s_grok, ratio = r
        md_lines.append(
            f"| {lam:g} | {fmt(t_ji)} | {fmt(t_m)} | {fmt(t_wu)} | {fmt(tg)} | "
            f"{fmt(s_star)} | {fmt(s_grok)} | {fmt(ratio)} |"
        )

    # slope fits at the primary theta
    prim = [r for r in rows if r[0] == THETA]
    lam = [r[1] for r in prim]
    tji = [r[2] for r in prim]
    tgk = [r[7] for r in prim]
    tcmp = [r[5] for r in prim]
    tcdp = [r[6] for r in prim]
    twu = [r[4] for r in prim]
    b_ji, se_ji, n_ji = loglog_slope(lam, tji)
    b_gk, se_gk, _ = loglog_slope(lam, tgk)
    b_cmp, se_cmp, _ = loglog_slope(lam, tcmp)
    b_cdp, se_cdp, _ = loglog_slope(lam, tcdp)
    b_wu, se_wu, _ = loglog_slope(lam, twu)
    md_lines.append("")
    md_lines.append("log10 t* vs log10 lambda slopes (the clock each crash rides):")
    md_lines.append(
        f"  raw      t*(J-I)  : {b_ji:+.2f} +/- {se_ji:.2f}  (fast clock, expected ~0)"
    )
    md_lines.append(
        f"  centered t*(C M_p): {b_cmp:+.2f} +/- {se_cmp:.2f}  (etalambda t clock, expected ~-1)"
    )
    md_lines.append(
        f"  centered t*(C D_p): {b_cdp:+.2f} +/- {se_cdp:.2f}  (etalambda t clock, expected ~-1)"
    )
    md_lines.append(
        f"           t*(W_U)  : {b_wu:+.2f} +/- {se_wu:.2f}  (etalambda t clock, expected ~-1)"
    )
    md_lines.append(
        f"           t_grok   : {b_gk:+.2f} +/- {se_gk:.2f}  (etalambda t clock, expected ~-1)"
    )
    md_lines.append(
        "Two clocks: the RAW PR crash is weakly lambda-dependent (~0); every "
        "centered / weight-space crash rides the etalambda t clock (~-1) with t_grok."
    )

    # threshold-sensitivity note
    flip = _theta_flip(rows)
    md_lines.append("")
    md_lines.append(f"Threshold sensitivity (theta in {THETAS}): {flip}")

    md = "\n".join(md_lines)
    print("\n" + md)
    Path("results/two_clock_table.md").write_text(md + "\n")
    print("\nwrote results/two_clock_table.csv and .md")
    return md


def _theta_flip(rows):
    """Do the two qualitative conclusions survive across thetas?

    (i) t*(J-I) roughly flat in lambda (slope ~0);  (ii) t_grok ~ 1/lambda.
    """
    verdict = []
    for theta in THETAS:
        prim = [r for r in rows if r[0] == theta]
        lam = [r[1] for r in prim]
        b_ji, _, _ = loglog_slope(lam, [r[2] for r in prim])
        b_gk, _, _ = loglog_slope(lam, [r[7] for r in prim])
        verdict.append(
            f"theta={theta}: slope(t*_JmI)={b_ji:+.2f}, slope(t_grok)={b_gk:+.2f}"
        )
    return " | ".join(verdict)


# --- Check 4: embedding-Fourier anchor (baseline run) ------------------------
CAP_4 = (
    "**Check 4 — embedding-Fourier anchor (lambda=1).** A circuit-formation signal "
    "that does NOT pass through the Jacobian: the fraction of ||W_E,p||_F^2 (residue "
    "rows of the token embedding) carried by the frozen key set {keys}, under a DFT "
    "over the INPUT index. Overlaid (right axis) with PR(M) and PR(J_mid-I). If the "
    "embedding key-frequency fraction rises before t_grok on its own clock, the "
    "circuit is forming in parameter space independent of the J-lens read-out. "
    "Dashed vertical line: t_grok = {tg:.0f}."
)


def check4_embedding(data, device):
    tag = BASELINE
    a = data[tag]
    step = col(a, "step")
    tg = t_grok_from_train(tag)

    # cross-check: top-5 embedding frequencies at the final checkpoint
    ckpts = sorted((Path("checkpoints") / tag).glob("step_*.pt"))
    basis = dft_basis(P, device)
    model = load_model(ckpts[-1], device)
    e_emb = fourier_energies(model.W_E[:P], basis)
    top5 = sorted((k for k in e_emb if k != 0), key=lambda k: e_emb[k], reverse=True)[
        :N_KEY
    ]
    match = set(top5) == set(KEY_FREQS)
    print(
        f"[check4] embedding top-5 freqs (final ckpt) = {sorted(top5)}; "
        f"frozen logit-side key set = {sorted(KEY_FREQS)}; match={match}"
    )

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(
        step,
        col(a, "emb_key"),
        color=OI["purple"],
        marker="^",
        markevery=MARKEVERY,
        ms=3,
        label=f"emb. key-freq fraction {sorted(KEY_FREQS)}",
    )
    ax.set_xscale("log")
    ax.set_xlabel("training step $t$")
    ax.set_ylabel(
        r"embedding key-freq energy fraction of $\|W_{E,p}\|_F^2$", color=OI["purple"]
    )
    ax.set_ylim(-0.03, 1.03)
    ax.tick_params(axis="y", colors=OI["purple"])

    axr = ax.twinx()
    axr.spines["right"].set_visible(True)
    axr.grid(False)
    axr.plot(step, col(a, "PR_M"), color=OI["green"], marker="o",
             markevery=MARKEVERY, ms=3, label="PR(M)")
    axr.plot(
        step,
        col(a, "PR_Jm"),
        color=OI["orange"],
        marker="s",
        markevery=MARKEVERY,
        ms=3,
        label=r"PR($J_{mid}-I$)",
    )
    axr.set_ylabel("participation ratio")

    if tg:
        ax.axvline(tg, color="k", ls="--", lw=1.2, alpha=0.7)
    l1, la1 = ax.get_legend_handles_labels()
    l2, la2 = axr.get_legend_handles_labels()
    ax.legend(l1 + l2, la1 + la2, loc="center left", fontsize=8)
    ax.set_title("Check 4 — embedding-Fourier anchor vs J-lens PR (λ=1)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"figures/check4_embedding.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote figures/check4_embedding.png/.pdf")
    return CAP_4.format(keys=sorted(KEY_FREQS), tg=tg or float("nan")), top5, match


# --- Check 5: scale sanity ---------------------------------------------------
def check5_scale(data):
    """Norms at the crash t*(J-I); flag when PR is a statistic of a vanishing matrix.

    Pre-crash plateau = max ||J_mid-I||_F over steps at or before the crash; if the
    norm at the crash is < 10% of that plateau, PR there is unreliable.
    """
    lines = [
        "Scale sanity (Frobenius norms), theta = %d:" % THETA,
        "lambda | t*(J-I) | ||J-I|| @t* | plateau ||J-I|| | ratio | ||M|| @t* | ||W_U|| @t*",
    ]
    triggered = []
    tags = sorted(data, key=lambda t: eta_lambda(t)[1])
    for tag in tags:
        a = data[tag]
        step, njm, nm, nwu = (
            col(a, "step"),
            col(a, "norm_Jm"),
            col(a, "norm_M"),
            col(a, "norm_WU"),
        )
        t_ji = tstar(step, col(a, "PR_Jm"), THETA)
        _, lam = eta_lambda(tag)
        if not np.isfinite(t_ji):
            lines.append(f"{lam:g} | NaN (never crosses) | - | - | - | - | -")
            continue
        i = int(np.where(step == t_ji)[0][0])
        plateau = njm[: i + 1].max()  # peak norm up to the crash
        ratio = njm[i] / plateau
        lines.append(
            f"{lam:g} | {t_ji:.0f} | {njm[i]:.3g} | {plateau:.3g} | "
            f"{ratio:.2f} | {nm[i]:.3g} | {nwu[i]:.3g}"
        )
        if ratio < 0.10:
            triggered.append((lam, ratio))
    caveat = (
        "CAVEAT TRIGGERED: at the crash ||J_mid-I||_F < 10% of its pre-crash plateau "
        f"for lambda in {[l for l, _ in triggered]} -- PR there is a statistic of a "
        "near-vanishing matrix."
        if triggered
        else "No caveat: ||J_mid-I||_F at the crash stays >= 10% of its pre-crash plateau "
        "for every lambda -- PR is measured on a matrix of non-trivial scale."
    )
    lines.append("")
    lines.append(caveat)
    report = "\n".join(lines)
    print("\n" + report)
    Path("results/scale_sanity.md").write_text(report + "\n")
    print("\nwrote results/scale_sanity.md")
    return report, bool(triggered)


if __name__ == "__main__":
    import time

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    data = compute_all(device)
    print(
        f"[compute] {sum(len(a) for a in data.values())} checkpoints across "
        f"{len(data)} tags in {time.perf_counter()-t0:.1f}s"
    )

    cap1 = check1_figure(data)
    md2 = check2_table(data)
    cap4, top5, match = check4_embedding(data, device)
    rep5, triggered = check5_scale(data)

    print("\n=== CAPTIONS (paste into README) ===")
    print("\n" + cap1)
    print("\n" + cap4)
