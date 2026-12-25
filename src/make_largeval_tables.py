#!/usr/bin/env python3
"""Regenerate the large-parameter tables (Table 2) from the per-instance CSVs.

Inputs are the one-row CSVs written by ``full_distinguisher_validate.py``, one
per (lambda, seed, multiplier).  The budget constant c is read from the
``multiplier`` column when present; older files without that column encode it
in the file name (``*_c1.csv`` -> c = 1, otherwise c = 16, the default of the
driver at the time).  If a file contains several rows (a rerun appended to the
same file), the last row is the completed run and is the one used.

Outputs:
  - a status CSV with one line per (lambda, seed, multiplier);
  - a summary CSV aggregated per (lambda, multiplier);
  - the rows of Table 2 printed to stdout for comparison with the manuscript.
"""

from __future__ import annotations

import argparse
import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = ROOT / "results" / "large-parameter" / "raw"
NAME_PATTERN = re.compile(r"full_validate_lambda(\d+)_seed(\d+)(?:_c(\d+))?\.csv$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--out-status-csv", type=Path, required=True)
    parser.add_argument("--out-summary-csv", type=Path, required=True)
    return parser.parse_args()


def load_rows(input_dir: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in sorted(input_dir.glob("full_validate_lambda*_seed*.csv")):
        match = NAME_PATTERN.match(path.name)
        if not match:
            continue
        with path.open(newline="") as handle:
            records = list(csv.DictReader(handle))
        if not records:
            continue
        last = records[-1]
        if last.get("multiplier"):
            multiplier = int(float(last["multiplier"]))
        else:
            multiplier = int(match.group(3)) if match.group(3) else 16
        rows.append({
            "lambda": int(last["lambda"]),
            "seed": int(last["seed"]),
            "multiplier": multiplier,
            "status": "completed",
            "rows_present": len(records),
            "observed_d": int(last["d"]),
            "real_accept_rate": float(last["real_accept_rate"]),
            "rand_reject_rate": float(last["rand_reject_rate"]),
            "total_accuracy": float(last["total_accuracy"]),
            "total_time_h": float(last["total_time_sec"]) / 3600.0,
            "source_file": path.name,
        })
    rows.sort(key=lambda item: (item["lambda"], item["multiplier"], item["seed"]))
    return rows


def write_status_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "lambda", "seed", "multiplier", "status", "rows_present",
        "observed_d", "total_accuracy", "total_time_h", "source_file",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[int, int], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["lambda"]), int(row["multiplier"]))].append(row)
    summary: list[dict[str, object]] = []
    for (lam, multiplier), items in sorted(grouped.items()):
        d_values = sorted({int(item["observed_d"]) for item in items})
        real_acc = [float(item["real_accept_rate"]) for item in items]
        rand_rej = [float(item["rand_reject_rate"]) for item in items]
        accuracies = [float(item["total_accuracy"]) for item in items]
        runtimes = sorted(float(item["total_time_h"]) for item in items)
        summary.append({
            "lambda": lam,
            "multiplier": multiplier,
            "seeds_completed": len(items),
            "observed_d": "{" + ",".join(str(d) for d in d_values) + "}",
            "mean_real_accept_rate": f"{sum(real_acc) / len(real_acc):.4f}",
            "mean_rand_reject_rate": f"{sum(rand_rej) / len(rand_rej):.4f}",
            "mean_total_accuracy": f"{sum(accuracies) / len(accuracies):.4f}",
            "runtime_min_h": f"{runtimes[0]:.2f}",
            "runtime_median_h": f"{statistics.median(runtimes):.2f}",
            "runtime_max_h": f"{runtimes[-1]:.2f}",
        })
    return summary


def write_summary_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "lambda", "multiplier", "seeds_completed", "observed_d",
        "mean_real_accept_rate", "mean_rand_reject_rate", "mean_total_accuracy",
        "runtime_min_h", "runtime_median_h", "runtime_max_h",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_table2(rows: list[dict[str, object]]) -> None:
    """Print Table 2: per lambda, the observed weights and the accepted-real and
    rejected-ideal counts at c = 16 and at c = 1 (one trial per instance)."""
    by_lambda: dict[int, dict[int, list[dict[str, object]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_lambda[int(row["lambda"])][int(row["multiplier"])].append(row)
    print("lambda  d            c=16 real acc.  c=16 ideal rej.  c=1 real acc.  c=1 ideal rej.")
    for lam in sorted(by_lambda):
        d_values = sorted({int(r["observed_d"]) for items in by_lambda[lam].values() for r in items})
        cells = []
        for multiplier in (16, 1):
            items = by_lambda[lam].get(multiplier, [])
            real = int(round(sum(float(r["real_accept_rate"]) for r in items)))
            ideal = int(round(sum(float(r["rand_reject_rate"]) for r in items)))
            cells.append(f"{real}/{len(items)}")
            cells.append(f"{ideal}/{len(items)}")
        d_text = "{" + ",".join(str(d) for d in d_values) + "}"
        print(f"{lam:>6}  {d_text:<12} {cells[0]:>14}  {cells[1]:>15}  {cells[2]:>13}  {cells[3]:>14}")
    for multiplier in (16, 1):
        items = [r for lam in by_lambda for r in by_lambda[lam].get(multiplier, [])]
        correct = int(round(sum(float(r["real_accept_rate"]) + float(r["rand_reject_rate"]) for r in items)))
        print(f"c={multiplier}: {correct} of {2 * len(items)} decisions correct over {len(items)} instances")


def main() -> None:
    args = parse_args()
    rows = load_rows(args.input_dir)
    if not rows:
        raise SystemExit(f"no per-instance CSV files found under {args.input_dir}")
    write_status_csv(args.out_status_csv, rows)
    write_summary_csv(args.out_summary_csv, summarize(rows))
    print_table2(rows)
    print(f"wrote {args.out_status_csv}")
    print(f"wrote {args.out_summary_csv}")


if __name__ == "__main__":
    main()
