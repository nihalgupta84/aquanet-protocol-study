#!/usr/bin/env bash
# Full reproduction pipeline, in dependency order.
#
# Two tiers:
#
#   ANALYSIS ONLY (no GPU, no images, ~1 minute)
#       ./scripts/reproduce.sh analysis
#     Recomputes every statistic, table and figure in the paper from the JSONs in results/.
#     This is the tier a reviewer can run.
#
#   FULL (GPU, and you must obtain the images yourself -- see README "Data availability")
#       ./scripts/reproduce.sh full
#     Retrains all 222 runs. Roughly 40 GPU-hours on a single A100.
#
# Nothing here consults test data for any selection decision.
set -euo pipefail
cd "$(dirname "$0")/.."

SEEDS=(7 21 42 1337 2024)
LR_GRID=(1e-4 3e-4 1e-3)
MULT_GRID=(0.1 1.0)
BASELINES=(resnet50 densenet121 efficientnet_b0 mobilenetv2 convnext_tiny swin_tiny deit_small)
AQUANET_FINALISTS=("flat off off" "flat on on" "hier_tf on off")
MODE="${1:-analysis}"

step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

run_analysis() {
  step "Statistics -> results/final_report.json"
  python aggregate.py --report --stage P --out results

  step "Per-model learning-rate selection (paper appendix table)"
  python select_lr.py --table

  step "Tables -> tables/"
  python scripts/make_tables.py

  step "Figures -> figures/"
  python scripts/make_figures.py

  echo
  echo "Done. Compare tables/*.csv against the paper; they must match to the last decimal."
}

if [[ "$MODE" == "analysis" ]]; then
  run_analysis
  exit 0
fi

if [[ "$MODE" != "full" ]]; then
  echo "usage: $0 [analysis|full]" >&2
  exit 2
fi

if [[ ! -d data/cleaned_water_dataset ]]; then
  echo "data/cleaned_water_dataset is missing. The images are not redistributed with this" >&2
  echo "repository; see the Data availability section of README.md, then rerun." >&2
  exit 1
fi

step "Stage T -- identical six-trial tuning budget for every model, one seed"
# The point of the study: same budget for everyone, selection on validation only.
for m in "${BASELINES[@]}"; do
  for lr in "${LR_GRID[@]}"; do for mult in "${MULT_GRID[@]}"; do
    python train.py --model "$m" --stage T --seed 42 --lr "$lr" --backbone-lr-mult "$mult" \
      --tag "T_${m}_lr${lr}_mult${mult}"
  done; done
done
for cfg in "${AQUANET_FINALISTS[@]}"; do
  read -r head msrb csab <<<"$cfg"
  for lr in "${LR_GRID[@]}"; do for mult in "${MULT_GRID[@]}"; do
    python train.py --model aquanet --head "$head" --msrb "$msrb" --csab "$csab" \
      --stage T --seed 42 --lr "$lr" --backbone-lr-mult "$mult" \
      --tag "T_aquanet-${head}-${msrb}-${csab}_lr${lr}_mult${mult}"
  done; done
done

step "Stage P -- promote each model's validation-selected setting to five seeds"
for m in "${BASELINES[@]}"; do
  read -r lr mult <<<"$(python select_lr.py --get "$m")"
  for s in "${SEEDS[@]}"; do
    python train.py --model "$m" --stage P --seed "$s" --lr "$lr" --backbone-lr-mult "$mult"
  done
done
for cfg in "${AQUANET_FINALISTS[@]}"; do
  read -r head msrb csab <<<"$cfg"
  read -r lr mult <<<"$(python select_lr.py --get "aquanet-${head}-${msrb}-${csab}")"
  for s in "${SEEDS[@]}"; do
    python train.py --model aquanet --head "$head" --msrb "$msrb" --csab "$csab" \
      --stage P --seed "$s" --lr "$lr" --backbone-lr-mult "$mult"
  done
done

step "Stage B -- balanced head x MSRB x CSAB factorial, 18 cells x 3 seeds"
for head in flat hier_naive hier_tf; do
  for msrb in off matched on; do
    for csab in off on; do
      for s in 7 21 42; do
        python train.py --model aquanet --head "$head" --msrb "$msrb" --csab "$csab" \
          --stage B --seed "$s" --lr 3e-4 --backbone-lr-mult 0.1
      done
    done
  done
done

step "Evaluation tasks"
for t in calibration abstention binary corruptions complexity zeroshot gradcam deletion; do
  python evaluate.py --task "$t" --stage P
done
for frac in 25 50 75 100; do
  for s in 7 21 42; do
    python evaluate.py --task adapt --fraction "$frac" --seed "$s" --stage P
  done
done

step "Dataset composition, split manifests and the shortcut probe"
python scripts/dataset_stats.py
python scripts/shortcut_probe.py
python scripts/classical_benchmark.py

run_analysis
