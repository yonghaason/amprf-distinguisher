#!/usr/bin/env python3
"""Aggregate PC experiment CSVs and generate manuscript-facing figures."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def number(row: dict[str, str], key: str, default: float = float("nan")) -> float:
    try:
        return float(row.get(key, ""))
    except (TypeError, ValueError):
        return default


def wilson(successes: float, trials: float, z: float = 1.959963984540054) -> tuple[float, float]:
    if trials <= 0:
        return float("nan"), float("nan")
    p = successes / trials
    denominator = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denominator
    radius = z * math.sqrt(p * (1.0 - p) / trials + z * z / (4.0 * trials * trials)) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def log2_xscale(axis: plt.Axes) -> None:
    """Set a base-2 log scale across old and new Matplotlib versions."""
    try:
        axis.set_xscale("log", base=2)
    except (TypeError, ValueError):
        axis.set_xscale("log", basex=2)


def correlation_figure(rows: list[dict[str, str]], path: Path) -> None:
    groups: dict[tuple[str, str, int], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[(row["variant"], row["key_mode"], int(row["modulus"]))].append(row)
    fig, ax = plt.subplots(figsize=(6.7, 4.1))
    markers = ["o", "s", "^", "D", "v", "P"]
    for marker, (key, items) in zip(markers, sorted(groups.items())):
        variant, key_mode, modulus = key
        items.sort(key=lambda item: number(item, "d"))
        x = np.array([number(item, "d") for item in items])
        y = np.array([max(number(item, "phase_aligned_mean",
                                 number(item, "magnitude_of_mean")), 1e-16)
                      for item in items])
        ci_low = np.array([number(item, "phase_aligned_ci_low", value)
                           for item, value in zip(items, y)])
        ci_high = np.array([number(item, "phase_aligned_ci_high", value)
                            for item, value in zip(items, y)])
        predicted = np.array([number(item, "predicted_magnitude") for item in items])
        if variant == "standard":
            label = "balanced-bit benchmark"
        elif key_mode == "binary":
            label = fr"$p={modulus}$, binary key"
        else:
            label = fr"$p={modulus}$, $\mathbb{{Z}}_{{{modulus}}}$ key"
        lower = np.minimum(y - ci_low, np.maximum(y - 1e-16, 0.0))
        upper = np.maximum(ci_high - y, 0.0)
        line = ax.errorbar(
            x, y, yerr=[lower, upper], marker=marker, linewidth=1.2,
            capsize=2, label=label,
        )[0]
        ax.semilogy(x, predicted, linestyle="--", color=line.get_color(), alpha=0.65)
    ax.axhline(1.0 / math.sqrt(16.0 * 1_000_000.0), color="gray",
               linestyle=":", linewidth=1.0, label="null standard error")
    ax.set_xlabel("selected support size $d$")
    ax.set_ylabel("phase-aligned character coefficient")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    save(fig, path)


def exact_by_multiplier(rows: list[dict[str, str]]) -> dict[float, float]:
    groups: dict[float, list[float]] = defaultdict(list)
    for row in rows:
        groups[number(row, "multiplier")].append(number(row, "advantage"))
    return {key: float(np.nanmedian(values)) for key, values in groups.items()}


def scaling_figure(
    rows: list[dict[str, str]], exact_rows: list[dict[str, str]], path: Path
) -> None:
    complete = [row for row in rows if row.get("status") == "complete"]
    by_lambda: dict[int, dict[float, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    pooled: dict[float, list[dict[str, str]]] = defaultdict(list)
    by_instance: dict[tuple[int, int], dict[float, dict[str, str]]] = defaultdict(dict)
    for row in complete:
        lam = int(float(row["lambda"]))
        multiplier = number(row, "multiplier")
        by_lambda[lam][multiplier].append(row)
        pooled[multiplier].append(row)
        by_instance[(lam, int(float(row["setup"])))][multiplier] = row
    fig, ax = plt.subplots(figsize=(6.7, 4.1))
    for lam, groups in sorted(by_lambda.items()):
        x, y = [], []
        for multiplier, items in sorted(groups.items()):
            x.append(multiplier)
            y.append(float(2.0 * np.mean([number(item, "accuracy") for item in items]) - 1.0))
        ax.plot(x, y, marker="o", linewidth=1.0, alpha=0.75, label=fr"$\lambda={lam}$")
    pooled_x, pooled_y = [], []
    for multiplier, items in sorted(pooled.items()):
        pooled_x.append(multiplier)
        pooled_y.append(float(np.mean([number(item, "accuracy") for item in items])))
    multipliers = sorted(pooled)
    # Dashed curve: exact binomial success probability of the threshold test.
    # The value depends on d only through corrections below 0.002 for the
    # weights used here, so a single representative weight (d = 5) is plotted.
    exact_lookup = {
        (int(number(row, "d")), number(row, "multiplier")):
        number(row, "advantage") for row in exact_rows
    }
    exact = {m: exact_lookup[(5, m)] for m in multipliers if (5, m) in exact_lookup}
    if not exact:
        exact = exact_by_multiplier(exact_rows)
    if exact:
        x = sorted(exact)
        ax.plot(x, [exact[value] for value in x], "k--", linewidth=1.5, label="binomial prediction")
    log2_xscale(ax)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel(r"normalized samples $M/9^d$")
    ax.set_ylabel("advantage")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    fig.tight_layout()
    save(fig, path)


def rank_figure(rows: list[dict[str, str]], path: Path) -> None:
    stress = [row for row in rows if row.get("scenario") == "stress"]
    stress.sort(key=lambda row: number(row, "fixed_columns") - number(row, "rows_d"))
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    if stress:
        x = np.array([number(row, "fixed_columns") - number(row, "rows_d") for row in stress])
        empirical = np.array([max(number(row, "failure_rate"), 0.5 / number(row, "trials")) for row in stress])
        exact = np.array([max(number(row, "mean_exact_failure"), 1e-16) for row in stress])
        bound = np.array([max(number(row, "mean_union_bound"), 1e-16) for row in stress])
        ax.semilogy(x, empirical, "o-", label="empirical (zero shown as $0.5/N$)")
        ax.semilogy(x, exact, "s--", label="exact random-matrix probability")
        ax.semilogy(x, bound, "^:", label="paper's union bound")
    ax.set_xlabel(r"support surplus $s-d$")
    ax.set_ylabel("rank-deficiency probability")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, path)


def preprocess_figure(rows: list[dict[str, str]], path: Path) -> None:
    groups: dict[int, dict[int, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[int(float(row["lambda"]))][int(float(row["checkpoint"]))].append(row)
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    for lam, checkpoints in sorted(groups.items()):
        x, median, low, high, completion = [], [], [], [], []
        for checkpoint, items in sorted(checkpoints.items()):
            values = [number(item, "best_d") for item in items]
            values = [value for value in values if math.isfinite(value)]
            x.append(checkpoint)
            median.append(float(np.median(values)) if values else float("nan"))
            low.append(float(np.quantile(values, 0.25)) if values else float("nan"))
            high.append(float(np.quantile(values, 0.75)) if values else float("nan"))
            completion.append(np.mean([1.0 - number(item, "censored", 1.0) for item in items]))
        line = left.plot(x, median, marker="o", label=fr"$\lambda={lam}$")[0]
        left.fill_between(x, low, high, color=line.get_color(), alpha=0.15)
        right.plot(x, completion, marker="o", label=fr"$\lambda={lam}$")
    log2_xscale(left)
    left.set_xlabel("ISD information sets examined")
    left.set_ylabel("codeword weight $d$ (median, IQR)")
    log2_xscale(right)
    right.set_ylim(-0.02, 1.02)
    right.set_xlabel("ISD information sets examined")
    right.set_ylabel("fraction reaching checkpoint")
    for axis in (left, right):
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=8)
    fig.tight_layout()
    save(fig, path)


def output_marginal_figure(rows: list[dict[str, str]], path: Path) -> None:
    groups: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[int(float(row["lambda"]))].append(row)
    lambdas = sorted(groups)
    ratio_median, ratio_low, ratio_high = [], [], []
    max_median, max_low, max_high = [], [], []
    for lam in lambdas:
        chi = np.array([number(row, "chi2_ratio") for row in groups[lam]])
        maximum = np.array([number(row, "max_fourier_ratio") for row in groups[lam]])
        ratio_median.append(float(np.median(chi)))
        ratio_low.append(float(np.quantile(chi, 0.25)))
        ratio_high.append(float(np.quantile(chi, 0.75)))
        max_median.append(float(np.median(maximum)))
        max_low.append(float(np.quantile(maximum, 0.25)))
        max_high.append(float(np.quantile(maximum, 0.75)))
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.7))
    left.plot(lambdas, ratio_median, "o-")
    left.fill_between(lambdas, ratio_low, ratio_high, alpha=0.2)
    left.axhline(1.0, color="black", linestyle="--", linewidth=1)
    left.set_xlabel(r"$\lambda$")
    left.set_ylabel(r"$\chi^2_{\rm out}/\chi^2_{\rm ind}$ (median, IQR)")
    right.plot(lambdas, max_median, "s-")
    right.fill_between(lambdas, max_low, max_high, alpha=0.2)
    right.axhline(1.0, color="black", linestyle="--", linewidth=1)
    right.set_xlabel(r"$\lambda$")
    right.set_ylabel("maximum Fourier-bias ratio (median, IQR)")
    for axis in (left, right):
        axis.grid(True, alpha=0.25)
    fig.tight_layout()
    save(fig, path)


def key_recovery_figure(
    stage2: list[dict[str, str]], end_to_end: list[dict[str, str]], path: Path
) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.7))
    if stage2:
        stage2.sort(key=lambda row: number(row, "lambda"))
        x = [number(row, "lambda") for row in stage2]
        left.plot(x, [number(row, "avg_active_size") for row in stage2], "o-", label="observed")
        left.plot(x, [number(row, "predicted_active") for row in stage2], "k--", label=r"$0.561\lambda$")
        right.plot(x, [number(row, "unique_rate") for row in stage2], "s-", label="Stage 2 unique match")
    if end_to_end:
        end_to_end.sort(key=lambda row: number(row, "lambda"))
        x = [number(row, "lambda") for row in end_to_end]
        right.plot(x, [number(row, "stage1_rate") for row in end_to_end], "^-", label="Stage 1 exact $J_0$")
        right.plot(x, [number(row, "full_rate") for row in end_to_end], "o-", label="full key recovery")
    left.set_xlabel(r"$\lambda$")
    left.set_ylabel("mean active-set size")
    left.legend(fontsize=8)
    right.set_xlabel(r"$\lambda$")
    right.set_ylabel("empirical success probability")
    right.set_ylim(0.75, 1.01)
    right.legend(fontsize=8)
    for axis in (left, right):
        axis.grid(True, alpha=0.25)
    fig.tight_layout()
    save(fig, path)


def injectivity_phase_figure(rows: list[dict[str, str]], path: Path) -> None:
    m_values = sorted({number(row, "m_over_s") for row in rows})
    t_values = sorted({number(row, "t_over_s") for row in rows})
    lookup = {
        (number(row, "m_over_s"), number(row, "t_over_s")): number(row, "noninjective_rate")
        for row in rows
    }
    matrix = np.array([
        [lookup.get((m_value, t_value), float("nan")) for t_value in t_values]
        for m_value in m_values
    ])
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    image = ax.imshow(matrix, origin="lower", aspect="auto", vmin=0.0, vmax=1.0, cmap="viridis_r")
    for i, m_value in enumerate(m_values):
        for j, t_value in enumerate(t_values):
            value = matrix[i, j]
            if math.isfinite(value):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if value > 0.55 else "black")
    ax.set_xticks(range(len(t_values)))
    ax.set_xticklabels([f"{value:g}" for value in t_values])
    ax.set_yticks(range(len(m_values)))
    ax.set_yticklabels([f"{value:g}" for value in m_values])
    ax.set_xlabel(r"output ratio $t/s$")
    ax.set_ylabel(r"intermediate ratio $m/s$")
    ax.set_title("non-injectivity rate of the restricted evaluation map")
    fig.colorbar(image, ax=ax, label="non-injective fraction")
    fig.tight_layout()
    save(fig, path)


def write_rank_summary(rows: list[dict[str, str]], path: Path) -> None:
    aprr = [row for row in rows if row.get("scenario") == "aprr"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        fields = [
            "lambda", "key_mode", "rows_d", "trials", "failures",
            "failure_rate", "wilson_high_95", "mean_exact_failure",
            "mean_union_bound", "mean_support", "min_support",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in sorted(aprr, key=lambda item: (number(item, "lambda"), item["key_mode"])):
            writer.writerow({field: row.get(field, "") for field in fields})
    print(f"wrote {path}")


def write_transcript_summary(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "lambda", "n", "total_keys", "trials", "queries",
        "median_real_candidates", "real_unique", "real_unique_rate",
        "ideal_empty", "ideal_empty_rate", "union_any_bound",
        "median_enumeration_seconds",
    ]
    summary = []
    for lam in sorted({int(number(row, "lambda")) for row in rows}):
        selected = [row for row in rows if int(number(row, "lambda")) == lam]
        maximum_q = max(int(number(row, "queries")) for row in selected)
        real = [
            int(number(row, "consistent_keys")) for row in selected
            if row["world"] == "real" and int(number(row, "queries")) == maximum_q
        ]
        ideal = [
            int(number(row, "consistent_keys")) for row in selected
            if row["world"] == "ideal" and int(number(row, "queries")) == maximum_q
        ]
        base = [
            row for row in selected
            if row["world"] == "real" and int(number(row, "queries")) == 0
        ]
        if not real or len(real) != len(ideal) or len(real) != len(base):
            raise RuntimeError(f"incomplete transcript results for lambda={lam}")
        real_unique = sum(value == 1 for value in real)
        ideal_empty = sum(value == 0 for value in ideal)
        q_row = next(
            row for row in selected
            if row["world"] == "ideal" and int(number(row, "queries")) == maximum_q
        )
        summary.append({
            "lambda": lam,
            "n": int(number(base[0], "n")),
            "total_keys": int(number(base[0], "total_keys")),
            "trials": len(real),
            "queries": maximum_q,
            "median_real_candidates": float(np.median(real)),
            "real_unique": real_unique,
            "real_unique_rate": real_unique / len(real),
            "ideal_empty": ideal_empty,
            "ideal_empty_rate": ideal_empty / len(ideal),
            "union_any_bound": number(q_row, "union_any_bound"),
            "median_enumeration_seconds": float(np.median([
                number(row, "elapsed_seconds") for row in base
            ])),
        })
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    args = parser.parse_args()
    correlation_path = args.results / "correlation_v3.csv"
    correlation = read_rows(correlation_path)
    scaling = read_rows(args.results / "scaling.csv")
    exact = read_rows(args.results / "exact.csv")
    rank = read_rows(args.results / "rank.csv")
    preprocess = read_rows(args.results / "preprocess.csv")
    output_marginal = read_rows(args.results / "output_marginal_exact.csv")
    stage2 = read_rows(args.results / "stage2.csv")
    end_to_end = read_rows(args.results / "end_to_end.csv")
    injectivity_phase_path = args.results / "injectivity_phase_v2.csv"
    if not injectivity_phase_path.exists():
        injectivity_phase_path = args.results / "injectivity_phase.csv"
    injectivity_phase = read_rows(injectivity_phase_path)
    transcript = read_rows(args.results / "transcript_consistency.csv")
    transcript_lam6 = read_rows(args.results / "transcript_consistency_lam6.csv")
    if transcript_lam6:
        transcript = [row for row in transcript if int(number(row, "lambda")) != 6]
        transcript.extend(transcript_lam6)
    if correlation:
        correlation_figure(correlation, args.figures / "fig_correlation_sweep.pdf")
    if scaling:
        scaling_figure(scaling, exact, args.figures / "fig_sample_scaling.pdf")
    if rank:
        rank_figure(rank, args.figures / "fig_rank_condition.pdf")
        write_rank_summary(rank, args.results / "rank_aprr_summary.csv")
    if preprocess:
        preprocess_figure(preprocess, args.figures / "fig_preprocess_tradeoff.pdf")
    if output_marginal:
        output_marginal_figure(output_marginal, args.figures / "fig_output_marginal.pdf")
    if stage2 or end_to_end:
        key_recovery_figure(stage2, end_to_end, args.figures / "fig_key_recovery.pdf")
    if injectivity_phase:
        injectivity_phase_figure(injectivity_phase, args.figures / "fig_injectivity_phase.pdf")
    if transcript:
        write_transcript_summary(transcript, args.results / "transcript_consistency_summary.csv")


if __name__ == "__main__":
    main()
