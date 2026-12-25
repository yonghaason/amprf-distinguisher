#!/usr/bin/env bash
# Reproduction wrapper for the experiments of
# "Linear Cryptanalysis of the Reversed Many-to-One Weak PRF".
#
#   bash reproduce.sh quick  [OUT]   smoke test of every script (minutes)
#   bash reproduce.sh paper  [OUT]   Figure 1, Table 3, Section 4.2 (ISD search
#                                    and the A_ap measurement), and Table 2 from
#                                    the packaged per-instance records (hours)
#   bash reproduce.sh large  [OUT]   the 128 end-to-end runs behind Table 2
#                                    (days; see README.md before running)
#
# Requires GNU bash, python3 with numpy/scipy/matplotlib, and g++ (C++17).
set -euo pipefail

PRESET="${1:-quick}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${2:-$ROOT/runs/$PRESET}"
[[ "$OUT" = /* ]] || OUT="$ROOT/$OUT"
SRC="$ROOT/src"
WORKERS="${WORKERS:-1}"

mkdir -p "$OUT/results/large-parameter/raw" "$OUT/figs" "$OUT/logs" "$OUT/isd"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

run_large_instance() {  # lambda seed multiplier
  local lam=$1 seed=$2 c=$3
  python3 "$SRC/full_distinguisher_validate.py" --lam "$lam" --seed "$seed" --multiplier "$c" \
    --out "$OUT/results/large-parameter/raw/full_validate_lambda${lam}_seed${seed}_c${c}.csv" \
    >"$OUT/logs/lambda${lam}_seed${seed}_c${c}.log" 2>&1
}

tables_from_raw() {  # RAW_DIR
  python3 "$SRC/make_largeval_tables.py" --input-dir "$1" \
    --out-status-csv "$OUT/results/large-parameter/largeval_status.csv" \
    --out-summary-csv "$OUT/results/large-parameter/largeval_summary.csv" \
    | tee "$OUT/logs/table2.txt"
}

isd_search() {  # iterations seed
  (cd "$OUT/isd" && cp "$ROOT/deployed-instance/mB_rows.hex" . \
    && g++ -O3 -std=c++17 "$ROOT/deployed-instance/isd.cpp" -o isd \
    && ./isd "$1" "$2" 2>/dev/null | tee "$OUT/logs/isd_seed$2.txt" \
    && mv isd_best.hex "isd_best_seed$2.hex")
}

case "$PRESET" in
  quick)
    log "Figure 1 (reduced): sample scaling at lambda 12, 16"
    python3 "$SRC/pc_experiment_suite.py" scaling --lambdas 12,16 --setups 2 --trials 20 \
      --multipliers 0.5,1,2,4,8,16 --workers "$WORKERS" --out "$OUT/results/scaling.csv" >"$OUT/logs/scaling.log" 2>&1
    python3 "$SRC/pc_experiment_suite.py" exact --out "$OUT/results/exact.csv" >"$OUT/logs/exact.log" 2>&1
    log "Table 3 (reduced): exact output marginal at lambda 4, 6"
    python3 "$SRC/exp_output_marginal.py" --config 4:5,6:2 --out "$OUT/results/output_marginal_exact.csv" >"$OUT/logs/output_marginal.log" 2>&1
    log "Table 2: one end-to-end instance (lambda 30, seed 8, c = 1) and the tables from the packaged records"
    run_large_instance 30 8 1
    tables_from_raw "$ROOT/results/large-parameter/raw"
    log "Supplementary (reduced): transcript consistency at lambda 2, 3"
    python3 "$SRC/exp_transcript_consistency.py" --spec 2:5,3:2 --workers "$WORKERS" \
      --out "$OUT/results/transcript_consistency.csv" >"$OUT/logs/transcript.log" 2>&1
    log "Section 4.2: ISD on the deployed B (seed 22 reaches weight 29 at iteration 12,373)"
    isd_search 20000 22
    log "Section 4.2 (reduced): rank condition and correlation on A_ap"
    python3 "$SRC/deployed_rank_correlation.py" --spec 1:2:200000,2:2:200000,3:2:200000,6:2:2000000 \
      --workers "$WORKERS" --out "$OUT/results/deployed_rank_correlation.csv" >"$OUT/logs/deployed_rank_correlation.log" 2>&1
    python3 "$SRC/pc_suite_analysis.py" --results "$OUT/results" --figures "$OUT/figs" >"$OUT/logs/figures.log" 2>&1
    ;;
  paper)
    log "Figure 1: sample scaling at lambda 12, 16, 20, 24 (16 instances, 100 trials per budget)"
    python3 "$SRC/pc_experiment_suite.py" scaling --lambdas 12,16,20,24 --setups 16 --trials 100 \
      --multipliers 0.5,1,2,4,8,16 --workers "$WORKERS" --out "$OUT/results/scaling.csv" >"$OUT/logs/scaling.log" 2>&1
    python3 "$SRC/pc_experiment_suite.py" exact --out "$OUT/results/exact.csv" >"$OUT/logs/exact.log" 2>&1
    log "Table 3: exact output marginal at lambda 4 to 9"
    python3 "$SRC/exp_output_marginal.py" --out "$OUT/results/output_marginal_exact.csv" >"$OUT/logs/output_marginal.log" 2>&1
    log "Table 2 from the packaged per-instance records"
    tables_from_raw "$ROOT/results/large-parameter/raw"
    log "Supplementary: transcript consistency at lambda 2 to 6"
    python3 "$SRC/exp_transcript_consistency.py" --spec 2:100,3:50,4:20,5:8 --workers "$WORKERS" \
      --out "$OUT/results/transcript_consistency.csv" >"$OUT/logs/transcript.log" 2>&1
    python3 "$SRC/exp_transcript_consistency.py" --spec 6:12 --workers "$WORKERS" \
      --out "$OUT/results/transcript_consistency_lam6.csv" >"$OUT/logs/transcript_lam6.log" 2>&1
    log "Section 4.2: three independent ISD searches on the deployed B"
    for seed in 11 22 33; do isd_search 15000000 "$seed"; done
    log "Section 4.2: rank condition and correlation on A_ap (40 keys, 3e7 samples per key, d = 1..6)"
    python3 "$SRC/deployed_rank_correlation.py" --workers "$WORKERS" \
      --out "$OUT/results/deployed_rank_correlation.csv" >"$OUT/logs/deployed_rank_correlation.log" 2>&1
    python3 "$SRC/pc_suite_analysis.py" --results "$OUT/results" --figures "$OUT/figs" >"$OUT/logs/figures.log" 2>&1
    ;;
  large)
    log "Table 2: 64 instances x {c = 16, c = 1}; the longest instance takes about 49 hours on one core"
    declare -A SEEDS=( [30]="0 1 2 3 4 5 6 7 8 9" [32]="0 1 2 3 4 5 6 7 8 9 10 11 12 13" [34]="0 1 2 3 4 5 6 7 8 9"
                       [36]="0 1 2 3 4 5 6 7 8 9" [38]="0 1 2 3 4 5 6 7 8 9" [40]="1 2 3 4 5 6 7 8 9 10" )
    for lam in 30 32 34 36 38 40; do
      for seed in ${SEEDS[$lam]}; do
        for c in 16 1; do
          log "lambda=$lam seed=$seed c=$c"
          run_large_instance "$lam" "$seed" "$c"
        done
      done
    done
    tables_from_raw "$OUT/results/large-parameter/raw"
    ;;
  *)
    echo "unknown preset: $PRESET (expected quick, paper, or large)" >&2
    exit 2
    ;;
esac

log "completed preset '$PRESET'; outputs in $OUT"
