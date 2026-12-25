# Linear Cryptanalysis of the Reversed Many-to-One Weak PRF

Code and records for the experiments reported in the paper: Figure 1 and
Table 2 (Section 4.1), the implementation-deployed variant (Section 4.2), the
exact output-distribution comparison (Table 3), and the exhaustive consistency
experiment of the supplementary material.

## Requirements

- Python 3.10 or later
- C++17 compiler

Install the Python packages:

```sh
pip install -r requirements.txt
```

## Experiments and how to reproduce them

Every experiment is deterministic for a given seed; the default seeds
reproduce the packaged records.

### Figure 1: success probability versus budget

```sh
python3 src/pc_experiment_suite.py scaling --lambdas 12,16,20,24 --setups 16 \
    --trials 100 --multipliers 0.5,1,2,4,8,16 --out results/scaling.csv
python3 src/pc_experiment_suite.py exact --out results/exact.csv
python3 src/pc_suite_analysis.py --results results --figures figs
```

The last command writes `figs/fig_sample_scaling.pdf`.

### Table 2: single runs at large lambda

One record per instance and budget, for lambda in {30, 32, 34, 36, 38, 40},
seeds 0-9 (0-13 at lambda 32, 1-10 at lambda 40), and c in {16, 1}:

```sh
python3 src/full_distinguisher_validate.py --lam 36 --seed 3 --multiplier 16 \
    --out results/large-parameter/raw/full_validate_lambda36_seed3_c16.csv
```

A record at the largest parameters (lambda 40, d = 10, c = 16) processes
2 * 16 * 9^10 samples and takes several hours on one core. The table is
regenerated from the records by

```sh
python3 src/make_largeval_tables.py \
    --out-status-csv results/large-parameter/largeval_status.csv \
    --out-summary-csv results/large-parameter/largeval_summary.csv
```

### Table 3: exact output-distribution comparison

```sh
python3 src/exp_output_marginal.py --out results/output_marginal_exact.csv
```

### Section 4.2: the implementation-deployed variant

Low-weight codeword search in the deployed matrix B (seeds 11, 22, 33 in
the paper; all return weight 29):

```sh
cd deployed-instance && g++ -O3 -std=c++17 isd.cpp -o isd && ./isd 15000000 11
```

Rank condition and parity correlation on the deployed code A_ap, 40 keys and
3e7 samples per key for d = 1, ..., 6:

```sh
python3 src/deployed_rank_correlation.py --workers 40 \
    --out results/deployed_rank_correlation.csv
```

See `deployed-instance/README.md` for the matrix files.

### Supplementary: exhaustive consistency experiment

```sh
python3 src/exp_transcript_consistency.py --spec 2:100,3:50,4:20,5:8 \
    --out results/transcript_consistency.csv
python3 src/exp_transcript_consistency.py --spec 6:12 \
    --out results/transcript_consistency_lam6.csv
```
