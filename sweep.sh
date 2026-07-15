#!/usr/bin/env zsh
# Weight-decay sweep for Panel C (the s = eta*lambda*t collapse test).
#
# For each lambda: train.py (N_STEPS ~ 40k/lambda, capped 250k inside train.py)
# then analyze.py, which LOADS the frozen results/key_freqs.json defined by the
# baseline wd1 run -- we never pass --set-keyfreqs, so the key-frequency set
# stays fixed across every run and panel.
#
# Idempotent/resumable: a lambda whose results/analysis_<tag>.csv already exists
# is skipped, so re-running never clobbers the completed wd1 baseline (and its
# frozen key_freqs.json) or wastes GPU time on finished runs.
#
# Usage:  ./sweep.sh            # all lambdas
#         ./sweep.sh 0.25 0.5   # just these
set -e
cd ${0:A:h}                       # repo root (dir of this script)

# NB: zsh reads ${@:-...} as array-slice arithmetic, not a default -- expand by hand.
if (( $# )); then LAMBDAS=($@); else LAMBDAS=(0.25 0.5 1.0 2.0 4.0); fi

for lam in $LAMBDAS; do
  tag="wd$(printf '%g' $lam)"     # matches train.py default tag f"wd{wd:g}"
  if [[ -f "results/analysis_${tag}.csv" ]]; then
    echo "[sweep] $tag already analyzed -> skip"
    continue
  fi
  echo "[sweep] === lambda=$lam (tag=$tag) ==="
  uv run train.py   --wd $lam
  uv run analyze.py --tag $tag
done

echo "[sweep] done. Re-run figures.py for Panel C:  uv run figures.py"
