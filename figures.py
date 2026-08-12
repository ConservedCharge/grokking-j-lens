"""results/*.csv -> figures/panel_{A,B,C,D}.{png,pdf}.

Panel A: train/test accuracy (left axis) + PR(M) order parameter (right axis).
Panel B: Fourier energy fractions of M_p (key / other / uniform).
Panel C: the PR(M) order parameter across the weight-decay sweep, plotted vs raw
         step t (left) and vs the rescaled clock t̃ = eta*lambda*t (right) — the
         collapse test. Rendered only when >=2 sweep tags are present.
Panel D: the W_U control — PR(M) decomposed against PR(W_U) and PR(J_mid - I),
         plus the offset-centered PR(C M_p), which is the only one of the four
         whose crossing time may be read as functional (see the centering rule).

Reads results/analysis_<tag>.csv (metrics), results/train_<tag>.csv (accuracy),
results/train_<tag>.json (config: LR=eta, WEIGHT_DECAY=lambda),
results/control_wu_<tag>.csv (PR decomposition) and results/checks_<tag>.csv
(centered PR).

Tag / symbol glossary:
  wd       weight decay λ (AdamW); the sweep variable. Tag "wd1" = λ=1.0
  λ (lam)  weight decay coefficient
  η (eta)  learning rate (LR in the config JSON), 1e-3
  t̃ = ηλt  rescaled training clock (the collapse variable, Panel C)
  M        W_U @ J_mid, the J-lens observable
  PR       participation ratio (effective rank) of M's singular values
  t_grok   first step with test accuracy > 0.9
"""

import json
from glob import glob
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

# --- config -------------------------------------------------------
RESULTS = Path("results")
FIGDIR = Path("figures")
BASELINE = "wd1"  # tag used for the single-run panels A, B, D
GROK_ACC = 0.9  # test-acc threshold defining t_grok
THETA = 15  # PR threshold defining the crossing time t*(X); matches checks.py

# Okabe-Ito colorblind-safe palette
OI = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "verm": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#999999",
}

# Redundant (non-color) channel: a distinct glyph per curve so every figure
# survives colorblind vision and grayscale printing, not just the Okabe-Ito
# palette. Subsampled via MARKEVERY so the glyphs read as sparse landmarks on
# the dense geometric checkpoint grid (integer markevery on a log-uniform grid
# lands them roughly log-evenly). t_grok is reserved to dashed reference lines,
# so it must never leak into the data-curve style.
MARKERS = ["o", "s", "^", "D", "v", "P"]
MARKEVERY = 8
MS = 3
# ------------------------------------------------------------------


def style():
    """One shared style block for every figure in this repo."""
    mpl.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,  # re-enabled per-axis for twinx panels
            "axes.grid": False,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "lines.linewidth": 1.8,
            "figure.autolayout": True,
        }
    )


def load_csv(path: Path) -> dict[str, np.ndarray]:
    """Read a headered CSV into a dict of float arrays (steps stay sortable)."""
    a = np.genfromtxt(path, delimiter=",", names=True)
    # np structured array -> plain dict; single-row files still yield 1-d access
    return {name: np.atleast_1d(a[name]) for name in a.dtype.names}


def config(tag: str) -> dict:
    return json.loads((RESULTS / f"train_{tag}.json").read_text())


def t_grok(train: dict) -> float | None:
    """First step with test_acc > GROK_ACC, else None (never groks in window)."""
    hit = np.where(train["test_acc"] > GROK_ACC)[0]
    return float(train["step"][hit[0]]) if len(hit) else None


def t_star(step: np.ndarray, pr: np.ndarray, theta: float = THETA) -> float | None:
    """First step with PR < theta, else None. Same definition as checks.py:tstar
    (duplicated rather than imported: checks.py pulls in torch, and this module
    stays a pure CSV -> figure script)."""
    hit = np.where(pr < theta)[0]
    return float(step[hit[0]]) if len(hit) else None


def grok_line(ax, tg: float | None, color=OI["black"]):
    """Vertical t_grok marker with a rotated inline label (no title collision)."""
    if tg is None:
        return
    ax.axvline(tg, color=color, ls="--", lw=1.2, alpha=0.7)
    ax.text(
        tg,
        0.75,
        f"$t_{{grok}}$={tg:.0f}",
        rotation=90,
        fontsize=8,
        color=color,
        alpha=0.85,
        va="center",
        ha="right",
        transform=ax.get_xaxis_transform(),
    )


def rug(ax, xs, color=OI["black"], height=0.025, lw=0.5, alpha=0.6):
    """One rug of the shared sampling grid along the bottom spine: x in data
    coords, y in axes coords (get_xaxis_transform). A single rug suffices
    because every curve on the axes rides the same checkpoint grid. Drops
    step 0, which the log x-scale cannot render anyway."""
    xs = np.asarray(xs)
    xs = xs[xs > 0]
    ax.vlines(
        xs,
        0.0,
        height,
        transform=ax.get_xaxis_transform(),
        color=color,
        lw=lw,
        alpha=alpha,
        clip_on=False,
        zorder=1,
    )


def savefig(fig, name: str):
    FIGDIR.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGDIR / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig_name(base: str, tag: str) -> str:
    """Baseline keeps the bare filename the README links to; other tags get a
    suffix, so running the single-run panels across the sweep cannot clobber
    figures/panel_A.png et al."""
    return base if tag == BASELINE else f"{base}_{tag}"


def lam(tag: str) -> float:
    return config(tag)["WEIGHT_DECAY"]


# --- captions (paste verbatim into the README) --------------------
CAP_A = (
    "**Panel A — effective rank as an order parameter.** Participation ratio "
    "PR(M) of the singular values of M = W_U J_mid (right axis, {verm}) against "
    "train/test accuracy (left axis) over training at lambda={lam:g}. PR is "
    "scale-invariant, so its collapse from ~{pr0:.0f} to ~{pr1:.0f} is not an "
    "artifact of weight-decay norm shrinkage: it tracks condensation of the "
    "J-lens map onto a low-dimensional subspace, coincident with generalization "
    "(t_grok = {tg:.0f}, dashed)."
)
CAP_B = (
    "**Panel B — Fourier energy fractions of M_p.** Fraction of ||M_p||_F^2 "
    "carried by the frozen key frequencies {keys} (top-5 at the final lambda=1 "
    "checkpoint), all other non-uniform frequencies, and the uniform (k = 0) "
    "component, over training at lambda={lam:g}. Energy outside the uniform mode "
    "migrates from 'other' into the key set as the model groks; the uniform "
    "(k = 0) fraction bulges transiently mid-training before relaxing. Vertical "
    "dashed line: t_grok = {tg:.0f}."
)
CAP_C = (
    "**Panel C — collapse of the order parameter under the rescaled clock.** "
    "PR(M) across the weight-decay sweep (lambda in {lams}), plotted vs raw step "
    "t (left) and vs the rescaled clock t̃ = eta*lambda*t (right). {verdict}"
)
CAP_D = (
    "**Panel D — the W_U control.** Participation ratio of the three factors of "
    "M = W_U J_mid at lambda={lam:g}: the unembedding weight PR(W_U) (parameter space), "
    "the pure MLP Jacobian PR(J_mid - I) (function space: it depends on the data "
    "through the mean gate g_bar), and the J-lens observable PR(M). Fourth curve: "
    "PR(C M_p), the residue-restricted observable with the softmax offset mode "
    "projected out by C = I_p - (1/p)11^T. Dotted horizontal line: the crossing "
    "threshold theta = {theta:g} defining t*(X); dashed vertical line: t_grok = "
    "{tg:.0f}. Init -> final: PR(W_U) {wu0:.1f} -> {wu1:.1f}, PR(J_mid - I) "
    "{jm0:.1f} -> {jm1:.1f}, PR(M) {m0:.1f} -> {m1:.1f}. Crossing times: "
    "t*(M) = {t_m:.0f}, t*(J_mid - I) = {t_jm:.0f}, t*(C M_p) = {t_cmp:.0f}, "
    "t*(W_U) = {t_wu:.0f}. Observation: all three factors reach a comparable "
    "low-rank endpoint, so the collapse is not absent from W_U; the raw curves "
    "separate in timing by {lead_raw:.1f}x (t*(M) vs t*(W_U)) but that separation "
    "is carried by the offset mode -- once it is projected out the lead is "
    "{lead_cen:.2f}x."
)


def panel_A(tag: str):
    an, tr = load_csv(RESULTS / f"analysis_{tag}.csv"), load_csv(
        RESULTS / f"train_{tag}.csv"
    )
    tg = t_grok(tr)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    # train/test acc are two blue hues (the hardest colorblind pair); distinct
    # markers carry the distinction so it does not rest on hue alone.
    ax.plot(tr["step"], tr["train_acc"], color=OI["blue"], marker="s",
            markevery=MARKEVERY, ms=MS, label="train acc")
    ax.plot(tr["step"], tr["test_acc"], color=OI["sky"], marker="^",
            markevery=MARKEVERY, ms=MS, label="test acc")
    ax.set_xscale("log")
    ax.set_xlabel("training step $t$")
    ax.set_ylabel("accuracy")
    ax.set_ylim(-0.03, 1.03)

    axr = ax.twinx()
    axr.spines["right"].set_visible(True)
    axr.grid(False)
    axr.plot(an["step"], an["PR"], color=OI["verm"], marker="o",
             markevery=MARKEVERY, ms=MS, label="PR(M)")
    axr.set_ylabel("PR(M)  (effective rank)", color=OI["verm"])
    axr.tick_params(axis="y", colors=OI["verm"])

    # single black rug of the shared checkpoint grid (all three curves sample it)
    rug(ax, tr["step"], alpha=0.3)
    grok_line(ax, tg)

    l1, la1 = ax.get_legend_handles_labels()
    l2, la2 = axr.get_legend_handles_labels()
    ax.legend(l1 + l2, la1 + la2, loc="center left")
    ax.set_title(rf"Accuracy vs participation ratio ($\lambda={lam(tag):g}$)")
    savefig(fig, fig_name("panel_A", tag))
    # pr1 = post-grok steady value (final ckpt), not the transient dip near t~1700
    return CAP_A.format(
        verm=OI["verm"], pr0=an["PR"].max(), pr1=an["PR"][-1], tg=tg or float("nan"),
        lam=lam(tag),
    )


def panel_B(tag: str):
    an, tr = load_csv(RESULTS / f"analysis_{tag}.csv"), load_csv(
        RESULTS / f"train_{tag}.csv"
    )
    tg = t_grok(tr)
    keys = json.loads((RESULTS / "key_freqs.json").read_text())["key_freqs"]

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(an["step"], an["e_key"], color=OI["green"], marker="o",
            markevery=MARKEVERY, ms=MS, label=f"key freqs {keys}")
    ax.plot(an["step"], an["e_other"], color=OI["orange"], marker="s",
            markevery=MARKEVERY, ms=MS, label="other freqs")
    ax.plot(an["step"], an["e_uniform"], color=OI["purple"], marker="^",
            markevery=MARKEVERY, ms=MS, label="uniform (k = 0)")
    ax.set_xscale("log")
    ax.set_xlabel("training step $t$")
    ax.set_ylabel(r"energy fraction of $\|M_p\|_F^2$")
    ax.set_ylim(-0.03, 1.03)
    # single black rug of the shared checkpoint grid (all three curves sample it)
    rug(ax, an["step"], alpha=0.3)
    grok_line(ax, tg)
    ax.legend(loc="center left")
    ax.set_title(rf"Fourier energy fractions of $M_p$ ($\lambda={lam(tag):g}$)")
    savefig(fig, fig_name("panel_B", tag))
    # the key set stays frozen at its lambda=1 definition for every tag, so the
    # "final lambda=1 checkpoint" in CAP_B is literal, not this run's lambda.
    return CAP_B.format(keys=keys, tg=tg or float("nan"), lam=lam(tag))


def panel_C(tags: list[str]):
    """PR(M) vs t and vs t̃ = eta*lambda*t across the lambda sweep."""
    fig, (axt, axs) = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    palette = [
        OI["blue"],
        OI["green"],
        OI["orange"],
        OI["verm"],
        OI["purple"],
        OI["sky"],
    ]

    runs = []
    for tag in tags:
        cfg = config(tag)
        an, tr = load_csv(RESULTS / f"analysis_{tag}.csv"), load_csv(
            RESULTS / f"train_{tag}.csv"
        )
        runs.append((cfg["WEIGHT_DECAY"], cfg["LR"], an, tr, tag))
    runs.sort(key=lambda r: r[0])  # ascending lambda for stable colors/legend

    lams = []
    # marker per λ redundantly encodes the sweep variable alongside color
    for (lam, eta, an, tr, tag), c, mk in zip(runs, palette, MARKERS):
        lams.append(lam)
        step = an["step"]
        axt.plot(step, an["PR"], color=c, marker=mk, markevery=MARKEVERY,
                 ms=MS, label=f"λ={lam:g}")
        axs.plot(eta * lam * step, an["PR"], color=c, marker=mk,
                 markevery=MARKEVERY, ms=MS, label=f"λ={lam:g}")
        tg = t_grok(tr)
        if tg:
            axt.axvline(tg, color=c, ls="--", lw=1.0, alpha=0.5)
            axs.axvline(eta * lam * tg, color=c, ls="--", lw=1.0, alpha=0.5)

    for ax, xl in (
        (axt, "raw step $t$"),
        (axs, r"rescaled clock $\tilde{t}=\eta\lambda t$"),
    ):
        ax.set_xscale("log")
        ax.set_xlabel(xl)
    axt.set_ylabel("PR(M)  (effective rank)")
    axt.set_title("vs raw step $t$")
    axs.set_title(r"vs $\tilde{t}=\eta\lambda t$")
    axs.legend(loc="upper right", title="weight decay")
    fig.suptitle("Order-parameter collapse under the rescaled clock")
    savefig(fig, "panel_C")
    tg_all = np.array([eta * lam * t_grok(tr) for lam, eta, _, tr, _ in runs])
    raw = np.array([t_grok(tr) for _, _, _, tr, _ in runs])
    verdict = (
        "Observation: the grokking onset collapses under the rescaled clock — "
        f"t_grok spans {raw.min():.0f}→{raw.max():.0f} steps in raw t "
        f"({raw.max()/raw.min():.1f}x) but only t̃ in {tg_all.min():.1f}–"
        f"{tg_all.max():.1f} (mean {tg_all.mean():.2f}, "
        # sample s.d. (ddof=1), matching the CV quoted in the README's Panel C
        f"{100*tg_all.std(ddof=1)/tg_all.mean():.0f}% spread, sample s.d.) "
        "under t̃ = eta*lambda*t, and "
        "the sharp PR(M) drop to its post-grok value (≈5) aligns across all lambda "
        "near t̃ ≈ 4–5. The early PR(M) shoulder (≈30, at raw t ≈ 30–100) does not "
        "collapse: it fans out in t̃, being set by raw optimization steps rather "
        "than eta*lambda*t. Interpretation: the rescaled clock captures the "
        "condensation timescale of the algorithmic phase transition, not the "
        "initial optimization transient."
    )
    return CAP_C.format(lams=sorted(lams), verdict=verdict)


def panel_D(tag: str):
    """PR decomposition of M = W_U J_mid, plus the offset-centered control."""
    cw = load_csv(RESULTS / f"control_wu_{tag}.csv")
    ck = load_csv(RESULTS / f"checks_{tag}.csv")
    tr = load_csv(RESULTS / f"train_{tag}.csv")
    tg = t_grok(tr)

    # colors follow control_wu.py (W_U blue / J_mid-I orange / M green); the
    # centered control gets the fourth hue and the fourth glyph.
    curves = [
        ("PR($W_U$)", cw["step"], cw["PR_WU"], OI["blue"], "^"),
        ("PR($J_{mid}-I$)", cw["step"], cw["PR_Jmlp"], OI["orange"], "s"),
        ("PR($M$)", cw["step"], cw["PR_M"], OI["green"], "o"),
        ("PR($C M_p$)  (offset removed)", ck["step"], ck["PR_CMp"], OI["purple"], "D"),
    ]

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for label, step, pr, color, mk in curves:
        ax.plot(step, pr, color=color, marker=mk, markevery=MARKEVERY, ms=MS,
                label=label)
    ax.axhline(THETA, color=OI["gray"], ls=":", lw=1.2)
    # x in axes coords, y in data coords: pins the label to the threshold line
    ax.text(0.015, THETA, rf"$\theta={THETA:g}$", color=OI["gray"], fontsize=8,
            va="bottom", ha="left", transform=ax.get_yaxis_transform())
    ax.set_xscale("log")
    ax.set_xlabel("training step $t$")
    ax.set_ylabel("participation ratio (effective rank)")
    ax.set_ylim(0, 63)
    rug(ax, cw["step"], alpha=0.3)
    grok_line(ax, tg)
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title(rf"PR decomposition of $M = W_U J_{{mid}}$ ($\lambda={lam(tag):g}$)")
    savefig(fig, fig_name("panel_D", tag))

    ts = {k: t_star(s, pr) for k, (_, s, pr, _, _) in
          zip(("WU", "Jm", "M", "CMp"), curves)}
    return CAP_D.format(
        theta=THETA, tg=tg or float("nan"), lam=lam(tag),
        wu0=cw["PR_WU"][0], wu1=cw["PR_WU"][-1],
        jm0=cw["PR_Jmlp"][0], jm1=cw["PR_Jmlp"][-1],
        m0=cw["PR_M"][0], m1=cw["PR_M"][-1],
        t_m=ts["M"], t_jm=ts["Jm"], t_cmp=ts["CMp"], t_wu=ts["WU"],
        lead_raw=ts["WU"] / ts["M"], lead_cen=ts["WU"] / ts["CMp"],
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--tag",
        action="append",
        help=f"tag for the single-run panels A/B/D (repeatable); default {BASELINE}",
    )
    ap.add_argument(
        "--all",
        action="store_true",
        help="run panels A/B/D for every tag with a results/analysis_*.csv",
    )
    args = ap.parse_args()

    style()
    tags = sorted(
        p.stem.replace("analysis_", "") for p in RESULTS.glob("analysis_*.csv")
    )
    print(f"tags found: {tags}")

    # Panel C is the sweep panel and always spans every tag; A/B/D are per-run.
    single = tags if args.all else (args.tag or [BASELINE])
    unknown = [t for t in single if t not in tags]
    if unknown:
        raise SystemExit(f"no results/analysis_<tag>.csv for {unknown}; found {tags}")

    for tag in single:
        print("\n" + panel_A(tag))
        print("\n" + panel_B(tag))

        need_D = [f"control_wu_{tag}.csv", f"checks_{tag}.csv"]
        missing_D = [f for f in need_D if not (RESULTS / f).exists()]
        if not missing_D:
            print("\n" + panel_D(tag))
        else:
            print(
                f"\n[panel_D skipped for {tag}: missing {missing_D} — "
                "run control_wu.py / checks.py]"
            )

    if len(tags) >= 2:
        print("\n" + panel_C(tags))
    else:
        print(
            f"\n[panel_C skipped: only {len(tags)} sweep tag(s); need the λ sweep first]"
        )

    print(f"\nwrote figures to {FIGDIR}/")
