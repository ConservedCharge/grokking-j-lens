"""Control: is PR(M) inherited from the unembedding weight W_U, or does the
J-composition contribute?

Yunis et al. show weight-matrix rank collapses at grokking. W_U is a weight
matrix, so PR(M) with M = W_U @ J_mid could be nothing more than PR(W_U). This
script decomposes the effective rank into its three pieces over training:

    PR(W_U)         parameter-space object: the raw unembedding weight
    PR(J_mid - I)   = PR(W_out @ diag(g_bar) @ W_in), the *pure MLP Jacobian*.
                      This is a FUNCTION-SPACE object: it depends on the data
                      through the gate statistics g_bar (fraction of the p^2 grid
                      firing each neuron). The identity is stripped because it is
                      a trivial full-rank floor that carries no information.
    PR(M)           = PR(W_U @ J_mid), the J-lens observable.

Decision rule (from the probe):
  * If PR(W_U) alone reproduces the PR(M) curve (same shape AND same timing),
    the J-composition adds nothing -> honest README framing is "the J-lens
    recovers known weight-rank dynamics."
  * If the curves separate -- especially in *timing* relative to t_grok -- that
    separation is a genuinely novel sentence, because E[J] depends on the data
    while weight rank does not.

Observation only; interpretation stays in the README.
"""

import csv
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from train import ANSWER_POS
from analyze import load_model, gate_mean, build_J_mid, singular_metrics

TAGS = ["wd0.25", "wd0.5", "wd1", "wd2", "wd4"]
OUT_FIG = Path("figures/control_wu")
okabe = {"PR(W_U)": "#0072B2", "PR(J_mid-I)": "#E69F00", "PR(M)": "#009E73"}
OI_VERM, OI_BLACK, OI_SKY = "#D55E00", "#000000", "#56B4E9"  # slingshot / train / test
# distinct glyph per curve (redundant with color, for CVD / grayscale); PR(M)="o"
# matches figures.py / checks.py. Subsampled so markers stay sparse on the grid.
PR_MARKER = {"PR(W_U)": "^", "PR(J_mid-I)": "s", "PR(M)": "o"}
MARKEVERY = 8


def t_grok_from_train(tag):
    """First step with test_acc > 0.9, read from results/train_<tag>.csv."""
    rows = list(csv.DictReader(open(f"results/train_{tag}.csv")))
    for r in rows:
        if float(r["test_acc"]) > 0.9:
            return int(r["step"])
    return None


def compute_tag(tag, grid_x, device):
    ckpts = sorted((Path("checkpoints") / tag).glob("step_*.pt"))
    rows = []
    for cp in ckpts:
        step = torch.load(cp, map_location="cpu")["step"]
        model = load_model(cp, device)
        g_bar = gate_mean(model, grid_x)
        J = build_J_mid(model, g_bar)  # I + W_out diag(g_bar) W_in
        d = J.shape[0]
        J_mlp = J - torch.eye(d, device=J.device, dtype=J.dtype)  # pure MLP Jacobian
        M = model.W_U @ J  # (vocab, d_model)
        pr_wu, _, _ = singular_metrics(model.W_U)
        pr_jmlp, _, _ = singular_metrics(J_mlp)
        pr_m, _, _ = singular_metrics(M)
        rows.append((step, pr_wu, pr_jmlp, pr_m))
    a = np.array(rows, dtype=float)
    cols = ["step", "PR_WU", "PR_Jmlp", "PR_M"]
    out = Path(f"results/control_wu_{tag}.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        w.writerows(rows)
    # sibling config+seed record: the CSV format stays bare (as analysis_*.csv),
    # the provenance lives here, mirroring results/train_<tag>.json.
    Path(f"results/control_wu_{tag}.json").write_text(
        json.dumps(
            {
                "source_script": "control_wu.py",
                "tag": tag,
                "columns": cols,
                "n_checkpoints": len(rows),
                "PR": "analyze.singular_metrics: (sum sigma^2)^2 / sum sigma^4",
                "J_mid": "I + W_out @ diag(g_bar) @ W_in, g_bar over the full p^2 grid",
                "train_config": json.loads(Path(f"results/train_{tag}.json").read_text()),
            },
            indent=2,
        )
        + "\n"
    )
    return a


def floor_step(step, pr, tol=1.5):
    """First step from which pr stays <= tol * (its final value): stable floor time."""
    floor = pr[-1]
    for i in range(len(pr)):
        if np.all(pr[i:] <= tol * floor):
            return int(step[i])
    return None


def transient_lead(step, pr_m, pr_wu):
    """Largest gap where M is already low-rank while W_U is still high-rank.

    Returns (step, pr_m, pr_wu) at the checkpoint maximizing PR(W_U)-PR(M) among
    pre-floor checkpoints -- evidence the product's rank is set by J, not W_U
    (rank(AB) <= min(rank A, rank B)).
    """
    gap = pr_wu - pr_m
    i = int(np.argmax(gap))
    return int(step[i]), pr_m[i], pr_wu[i]


def load_train(tag):
    """Per-checkpoint step, train loss, test loss from results/train_<tag>.csv."""
    rows = list(csv.DictReader(open(f"results/train_{tag}.csv")))
    step = np.array([int(r["step"]) for r in rows], dtype=float)
    tl = np.array([float(r["train_loss"]) for r in rows])
    te = np.array([float(r["test_loss"]) for r in rows])
    return step, tl, te


def slingshot_steps(step, train_loss, factor=5.0):
    """Checkpoints where train loss > factor x its running (cumulative) minimum.

    Slingshots (Thilak et al. 2022): abrupt train-loss spikes above the
    memorization floor, a signature of AdamW cyclic behaviour. Here the floor is
    ~3e-7 and the flagged spikes reach 1e-2..1e-4 (ratios 6x..4e4), so these are
    genuine excursions, not noise-floor jitter.
    """
    rmin = np.minimum.accumulate(train_loss)
    return step[train_loss > factor * rmin]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    from train import make_data

    _, _, _, _, grid_x, _ = make_data(device=device)

    data = {}
    for tag in TAGS:
        if not (Path("checkpoints") / tag).exists():
            continue
        data[tag] = compute_tag(tag, grid_x, device)

    # --- summary table -------------------------------------------------------
    print(
        f"\n{'tag':8s} {'t_grok':>7s} {'floor_WU':>9s} {'floor_M':>8s} "
        f"{'floor_Jmlp':>11s} | max-gap step / PR(M) vs PR(W_U)"
    )
    for tag, a in data.items():
        step, pr_wu, pr_jmlp, pr_m = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
        tg = t_grok_from_train(tag)
        fw, fm, fj = (
            floor_step(step, pr_wu),
            floor_step(step, pr_m),
            floor_step(step, pr_jmlp),
        )
        gs, gm, gw = transient_lead(step, pr_m, pr_wu)
        print(
            f"{tag:8s} {tg:7d} {fw:9d} {fm:8d} {fj:11d} | "
            f"{gs:6d}  PR(M)={gm:5.1f}  PR(W_U)={gw:5.1f}"
        )

    # --- slingshot flags + do the interregnum PR wiggles sit on them? ---------
    # Interregnum = (initial PR(J-I) crash, t_grok]. Wiggle-up = a checkpoint
    # where PR(M) rebounds above the previous one. We ask what fraction of those
    # rebounds land on a slingshot checkpoint.
    print(
        f"\n{'tag':8s} {'n_sling':>7s} {'interreg wiggles':>16s} "
        f"{'on a slingshot':>15s}"
    )
    sling = {}
    for tag, a in data.items():
        step, pr_m, pr_jmlp = a[:, 0], a[:, 3], a[:, 2]
        tstep, tl, _ = load_train(tag)
        flags = set(int(s) for s in slingshot_steps(tstep, tl))
        sling[tag] = flags
        tg = t_grok_from_train(tag)
        crash = next((int(step[i]) for i in range(len(step)) if pr_jmlp[i] < 15.0), 0)
        win = [i for i in range(1, len(step)) if crash < step[i] <= tg]
        wig = [int(step[i]) for i in win if pr_m[i] > pr_m[i - 1] + 0.5]
        hit = sum(s in flags for s in wig)
        frac = f"{hit}/{len(wig)}" if wig else "0/0"
        print(f"{tag:8s} {len(flags):7d} {len(wig):16d} {frac:>15s}")

    # --- figure: two rows per tag -- PR decomposition (top) + loss (bottom) ---
    # Slingshot checkpoints are marked as ticks on both rows; t_grok dashed.
    ntag = len(data)
    SLING = OI_VERM  # slingshot marker colour
    fig, axes = plt.subplots(
        2,
        ntag,
        figsize=(3.2 * ntag, 6.2),
        sharex="col",
        gridspec_kw={"height_ratios": [3, 2]},
    )
    axes = np.atleast_2d(axes)
    if ntag == 1:
        axes = axes.reshape(2, 1)
    for j, (tag, a) in enumerate(data.items()):
        step, pr_wu, pr_jmlp, pr_m = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
        tg = t_grok_from_train(tag)
        flags = np.array(sorted(sling[tag]), dtype=float)

        axp = axes[0, j]  # PR panel
        for name, pr in [("PR(W_U)", pr_wu), ("PR(J_mid-I)", pr_jmlp), ("PR(M)", pr_m)]:
            axp.plot(step, pr, "-", marker=PR_MARKER[name], markevery=MARKEVERY,
                     ms=3, color=okabe[name], label=name)
        axp.set_xscale("log")
        axp.set_ylim(0, 63)
        axp.axvline(tg, color="k", ls="--", lw=1, alpha=0.7)
        axp.text(tg, 62, " t_grok", va="top", fontsize=7)
        if len(flags):
            axp.vlines(flags, 0, 2.5, color=SLING, lw=1.0, alpha=0.8)
        axp.set_title(tag)
        axp.grid(alpha=0.25)

        axl = axes[1, j]  # loss panel (log-y)
        stp, tl, te = load_train(tag)
        axl.plot(stp, tl, "-", marker="s", markevery=MARKEVERY, ms=3,
                 color=OI_BLACK, lw=1.2, label="train loss")
        axl.plot(stp, te, "-", marker="^", markevery=MARKEVERY, ms=3,
                 color=OI_SKY, lw=1.2, label="test loss")
        axl.set_xscale("log")
        axl.set_yscale("log")
        axl.axvline(tg, color="k", ls="--", lw=1, alpha=0.7)
        if len(flags):
            ylo = axl.get_ylim()[0]
            axl.plot(
                flags,
                np.full_like(flags, ylo),
                "|",
                color=SLING,
                ms=8,
                mew=1.2,
                label="slingshot",
            )
        axl.set_xlabel("step")
        axl.grid(alpha=0.25)

    axes[0, 0].set_ylabel("participation ratio (eff. rank)")
    axes[1, 0].set_ylabel("loss (log)")
    axes[0, -1].legend(fontsize=7, loc="upper right")
    axes[1, -1].legend(fontsize=7, loc="lower left")
    fig.suptitle(
        "Control: PR decomposition of M = W_U @ J_mid across the λ sweep, "
        "with train/test loss and slingshot flags"
    )
    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT_FIG}.{ext}", dpi=300, bbox_inches="tight")
    print(f"\nwrote {OUT_FIG}.png/.pdf and results/control_wu_*.csv")


if __name__ == "__main__":
    main()
