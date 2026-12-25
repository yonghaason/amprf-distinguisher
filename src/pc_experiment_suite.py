#!/usr/bin/env python3
"""PC-facing experiment suite for the alternating-moduli wPRF paper.

The suite produces CSV files plus JSON manifests for five experiments:

* ``rank``: finite-parameter validation of the rank condition;
* ``correlation``: projected-correlation scaling for Reversed and Standard;
* ``scaling``: distinguisher accuracy as a function of M / 9**d;
* ``preprocess``: ISD budget versus the best codeword weight found;
* ``exact``: exact binomial error probabilities for the signed test.

Every random experiment is keyed by an explicit integer seed.  Numerical
workers should be launched with BLAS thread counts set to one when several
processes are used.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import platform
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import experiments as exp
import full_distinguisher_validate as fdv


LOG2_3 = math.log2(3.0)


def parse_ints(text: str) -> list[int]:
    return [int(item.strip()) for item in text.split(",") if item.strip()]


def parse_floats(text: str) -> list[float]:
    return [float(item.strip()) for item in text.split(",") if item.strip()]


def entropy2(x: float) -> float:
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return -x * math.log2(x) - (1.0 - x) * math.log2(1.0 - x)


def gv_delta(rate: float = 0.5) -> float:
    target = 1.0 - rate
    low, high = 0.0, 0.5
    for _ in range(100):
        middle = (low + high) / 2.0
        if entropy2(middle) < target:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def rank_mod(matrix: np.ndarray, modulus: int) -> int:
    work = np.asarray(matrix, dtype=np.int64).copy() % modulus
    rows, columns = work.shape
    rank = 0
    for column in range(columns):
        pivots = np.flatnonzero(work[rank:, column])
        if len(pivots) == 0:
            continue
        pivot = rank + int(pivots[0])
        if pivot != rank:
            work[[rank, pivot]] = work[[pivot, rank]]
        inverse = pow(int(work[rank, column]), modulus - 2, modulus)
        work[rank] = (inverse * work[rank]) % modulus
        active = np.flatnonzero(work[:, column])
        for row in active:
            row = int(row)
            if row != rank:
                work[row] = (work[row] - work[row, column] * work[rank]) % modulus
        rank += 1
        if rank == rows:
            break
    return rank


def exact_rank_failure(modulus: int, rows: int, columns: int) -> float:
    if columns < rows:
        return 1.0
    log_full = 0.0
    for index in range(rows):
        log_full += math.log1p(-(modulus ** (index - columns)))
    return -math.expm1(log_full)


def wilson_interval(successes: int, trials: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if trials == 0:
        return float("nan"), float("nan")
    proportion = successes / trials
    denominator = 1.0 + z * z / trials
    center = (proportion + z * z / (2.0 * trials)) / denominator
    radius = z * math.sqrt(
        proportion * (1.0 - proportion) / trials + z * z / (4.0 * trials * trials)
    ) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def file_sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise RuntimeError("experiment produced no rows")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_manifest(path: Path, args: argparse.Namespace, started: float, rows: int) -> None:
    script = Path(__file__).resolve()
    manuscript = script.parent.parent / "main.tex"
    data = {
        "command": sys.argv,
        "arguments": vars(args),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version,
        "numpy": np.__version__,
        "started_unix": started,
        "finished_unix": time.time(),
        "elapsed_seconds": time.time() - started,
        "rows": rows,
        "file_sha256": file_sha256(path),
        "script": script.name,
        "script_sha256": file_sha256(script),
        "manuscript_sha256": file_sha256(manuscript),
        "environment_threads": {
            name: os.environ.get(name)
            for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        },
    }
    manifest = path.with_suffix(path.suffix + ".manifest.json")
    with manifest.open("w") as handle:
        json.dump(data, handle, indent=2, sort_keys=True, default=str)


def parallel_map(function, jobs: list[tuple], workers: int) -> list:
    if workers <= 1:
        return [function(job) for job in jobs]
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(function, job): job for job in jobs}
        for future in as_completed(futures):
            results.append(future.result())
    return results


# ---------------------------------------------------------------------------
# Rank-condition experiment


def rank_job(job: tuple) -> dict[str, object]:
    scenario, lam, key_mode, modulus, rows, columns, trials, seed = job
    rng = np.random.default_rng(seed)
    failures = 0
    exact_sum = 0.0
    bound_sum = 0.0
    support_sum = 0.0
    support_min = 10**9
    for _ in range(trials):
        if scenario == "aprr":
            if key_mode == "binary":
                n = 4 * lam
                support = int(rng.binomial(n, 0.5))
            else:
                n = math.ceil(4.0 * lam / math.log2(modulus))
                support = int(rng.binomial(n, 1.0 - 1.0 / modulus))
        else:
            support = columns
        support_sum += support
        support_min = min(support_min, support)
        if support < rows:
            deficient = True
        else:
            matrix = rng.integers(0, modulus, size=(rows, support), dtype=np.int16)
            deficient = rank_mod(matrix, modulus) < rows
        failures += int(deficient)
        exact_sum += exact_rank_failure(modulus, rows, support)
        if support < rows:
            bound = 1.0
        else:
            log_bound = math.log(rows) + (rows - support) * math.log(modulus)
            bound = min(1.0, math.exp(log_bound)) if log_bound > -745 else 0.0
        bound_sum += bound
    low, high = wilson_interval(failures, trials)
    return {
        "scenario": scenario,
        "lambda": lam,
        "key_mode": key_mode,
        "modulus": modulus,
        "rows_d": rows,
        "fixed_columns": columns if scenario != "aprr" else "",
        "trials": trials,
        "failures": failures,
        "failure_rate": failures / trials,
        "wilson_low_95": low,
        "wilson_high_95": high,
        "mean_support": support_sum / trials,
        "min_support": support_min,
        "mean_exact_failure": exact_sum / trials,
        "mean_union_bound": bound_sum / trials,
        "seed": seed,
    }


def run_rank(args: argparse.Namespace) -> list[dict[str, object]]:
    delta = gv_delta(0.5)
    jobs = []
    modes = [item.strip() for item in args.key_modes.split(",") if item.strip()]
    for lam in parse_ints(args.lambdas):
        d = max(1, int(round(2.0 * delta * lam)))
        for mode_index, mode in enumerate(modes):
            jobs.append((
                "aprr", lam, mode, args.modulus, d, 0, args.trials,
                args.seed + 1_000_003 * lam + 10_007 * mode_index,
            ))
    if args.stress_d > 0:
        for gap in parse_ints(args.stress_gaps):
            jobs.append((
                "stress", 0, "fixed", args.modulus, args.stress_d,
                args.stress_d + gap, args.stress_trials,
                args.seed + 90_000_001 + gap,
            ))
    return parallel_map(rank_job, jobs, args.workers)


# ---------------------------------------------------------------------------
# Correlation experiment


def sample_full_rank_selected(
    rng: np.random.Generator,
    modulus: int,
    rows: int,
    n: int,
    key: np.ndarray,
) -> tuple[np.ndarray, int]:
    support = np.flatnonzero(key)
    for attempts in range(1, 1001):
        selected = rng.integers(0, modulus, size=(rows, n), dtype=np.int16)
        if len(support) >= rows and rank_mod(selected[:, support], modulus) == rows:
            return selected, attempts
    raise RuntimeError("could not sample a selected matrix satisfying the rank condition")


def reversed_correlation(
    rng: np.random.Generator,
    modulus: int,
    rows: int,
    n: int,
    key_mode: str,
    samples: int,
    batch_size: int,
) -> tuple[float, int]:
    if key_mode == "binary":
        key = rng.integers(0, 2, size=n, dtype=np.int16)
    else:
        key = rng.integers(0, modulus, size=n, dtype=np.int16)
    selected, attempts = sample_full_rank_selected(rng, modulus, rows, n, key)
    effective_t = ((selected * key[None, :]) % modulus).T
    signed_sum = 0
    completed = 0
    while completed < samples:
        current = min(batch_size, samples - completed)
        inputs = rng.integers(0, modulus, size=(current, n), dtype=np.int16)
        middle = (inputs @ effective_t) % modulus
        bits = (middle & 1).sum(axis=1) & 1
        signed_sum += current - 2 * int(bits.sum())
        completed += current
    return signed_sum / samples, attempts


def standard_correlation(
    rng: np.random.Generator,
    rows: int,
    n: int,
    samples: int,
    batch_size: int,
) -> tuple[complex, int]:
    key = rng.integers(0, 2, size=n, dtype=np.int16)
    selected, attempts = sample_full_rank_selected(rng, 2, rows, n, key)
    effective_t = ((selected * key[None, :]) & 1).T
    omega = np.exp(2j * np.pi / 3.0)
    character_sum = 0.0j
    completed = 0
    while completed < samples:
        current = min(batch_size, samples - completed)
        inputs = rng.integers(0, 2, size=(current, n), dtype=np.int16)
        middle = (inputs @ effective_t) & 1
        outputs = middle.sum(axis=1) % 3
        character_sum += np.power(omega, outputs).sum()
        completed += current
    return character_sum / samples, attempts


def correlation_job(job: tuple) -> dict[str, object]:
    variant, modulus, d, key_mode, lam, samples, setups, batch_size, seed = job
    values = []
    attempts = 0
    started = time.time()
    for setup in range(setups):
        rng = np.random.default_rng(seed + setup * 1_000_003)
        if variant == "standard":
            value, count = standard_correlation(rng, d, 4 * lam, samples, batch_size)
            predicted = 2.0 ** (-d)
        else:
            if key_mode == "binary":
                n = 4 * lam
            else:
                n = math.ceil(4.0 * lam / math.log2(modulus))
            value, count = reversed_correlation(
                rng, modulus, d, n, key_mode, samples, batch_size
            )
            predicted = modulus ** (-d)
        values.append(value)
        attempts += count
    array = np.asarray(values, dtype=np.complex128)
    mean = complex(array.mean())
    # Align the known phase before averaging. Reversed coefficients are
    # positive real; the balanced-bit benchmark has phase d*pi/3.
    if variant == "standard":
        aligned = array * np.exp(-1j * np.pi * d / 3.0)
    else:
        aligned = array
    aligned_real = aligned.real
    aligned_mean = float(aligned_real.mean())
    bootstrap_rng = np.random.default_rng(seed + 97_000_003)
    bootstrap = bootstrap_rng.choice(
        aligned_real, size=(10_000, setups), replace=True
    ).mean(axis=1)
    ci_low, ci_high = np.quantile(bootstrap, [0.025, 0.975])
    magnitudes = np.abs(array)
    standard_error = float(magnitudes.std(ddof=1) / math.sqrt(setups)) if setups > 1 else 0.0
    return {
        "variant": variant,
        "modulus": modulus,
        "key_mode": key_mode,
        "lambda": lam,
        "d": d,
        "samples_per_setup": samples,
        "setups": setups,
        "predicted_magnitude": predicted,
        "mean_real": mean.real,
        "mean_imag": mean.imag,
        "magnitude_of_mean": abs(mean),
        "mean_setup_magnitude": float(magnitudes.mean()),
        "setup_magnitude_se": standard_error,
        "phase_aligned_mean": aligned_mean,
        "phase_aligned_ci_low": float(ci_low),
        "phase_aligned_ci_high": float(ci_high),
        "bootstrap_resamples": 10_000,
        "mean_rank_sampling_attempts": attempts / setups,
        "elapsed_seconds": time.time() - started,
        "seed": seed,
    }


def run_correlation(args: argparse.Namespace) -> list[dict[str, object]]:
    jobs = []
    base_seed = args.seed
    index = 0
    for modulus in parse_ints(args.moduli):
        modes = ["ternary"] + (["binary"] if modulus == 3 else [])
        for mode in modes:
            for d in parse_ints(args.ds):
                predicted = modulus ** (-d)
                noise_floor = args.min_snr / math.sqrt(args.samples * args.setups)
                if predicted < noise_floor:
                    continue
                jobs.append((
                    "reversed", modulus, d, mode, args.lam, args.samples,
                    args.setups, args.batch_size, base_seed + index * 1_000_003,
                ))
                index += 1
    if args.include_standard:
        for d in parse_ints(args.ds):
            predicted = 2.0 ** (-d)
            noise_floor = args.min_snr / math.sqrt(args.samples * args.setups)
            if predicted < noise_floor:
                continue
            jobs.append((
                "standard", 3, d, "binary", args.lam, args.samples,
                args.setups, args.batch_size, base_seed + index * 1_000_003,
            ))
            index += 1
    return parallel_map(correlation_job, jobs, args.workers)


# ---------------------------------------------------------------------------
# Distinguisher scaling experiment


def projected_statistic(
    rng: np.random.Generator,
    effective_t: np.ndarray,
    sample_count: int,
    batch_size: int,
    real: bool,
) -> float:
    signed_sum = 0
    completed = 0
    while completed < sample_count:
        current = min(batch_size, sample_count - completed)
        if real:
            inputs = rng.integers(
                0, 3, size=(current, effective_t.shape[0]), dtype=np.int16
            )
            middle = (inputs @ effective_t) % 3
            bits = (middle == 1).sum(axis=1) & 1
        else:
            bits = rng.integers(0, 2, size=current, dtype=np.int8)
        signed_sum += current - 2 * int(bits.sum())
        completed += current
    return signed_sum / sample_count


def scaling_job(job: tuple) -> list[dict[str, object]]:
    (
        lam, setup_index, seed, multipliers, trials, batch_size, max_samples,
        isd_time, isd_iterations, isd_p,
    ) = job
    rng = np.random.default_rng(seed)
    n = math.ceil(4.0 * lam / LOG2_3)
    m = 2 * lam
    t = lam
    matrix_a = rng.integers(0, 3, size=(m, n), dtype=np.int16)
    matrix_b = rng.integers(0, 2, size=(t, m), dtype=np.uint8)
    key = rng.integers(0, 3, size=n, dtype=np.int16)
    test, d, preprocessing = fdv.isd_search_low_weight(
        matrix_b, isd_time, isd_iterations, isd_p, seed + 700_001
    )
    if test is None:
        return [{
            "lambda": lam,
            "setup": setup_index,
            "seed": seed,
            "status": "isd_failed",
            "preprocess_iterations": preprocessing["iters"],
            "preprocess_seconds": preprocessing["elapsed_sec"],
        }]
    parity = (test.astype(np.int16) @ matrix_b.astype(np.int16)) & 1
    support_rows = np.flatnonzero(parity)
    selected = matrix_a[support_rows]
    key_support = np.flatnonzero(key)
    selected_rank = rank_mod(selected[:, key_support], 3)
    effective_t = ((selected * key[None, :]) % 3).T
    epsilon = 3.0 ** (-d)
    threshold = epsilon / 2.0
    rows = []
    for multiplier in multipliers:
        sample_count = int(math.ceil(multiplier * (9 ** d)))
        common = {
            "lambda": lam,
            "setup": setup_index,
            "seed": seed,
            "d": d,
            "multiplier": multiplier,
            "M": sample_count,
            "M_over_9d": sample_count / (9 ** d),
            "epsilon": epsilon,
            "threshold": threshold,
            "rank": selected_rank,
            "rank_ok": int(selected_rank == d),
            "preprocess_iterations": preprocessing["iters"],
            "preprocess_seconds": preprocessing["elapsed_sec"],
            "isd_p": isd_p,
        }
        if sample_count > max_samples:
            common.update({"status": "sample_cap", "trials": 0})
            rows.append(common)
            continue
        real_values = []
        ideal_values = []
        started = time.time()
        for trial in range(trials):
            trial_rng = np.random.default_rng(seed + 10_000_019 * (trial + 1) + int(multiplier * 1000))
            real_values.append(projected_statistic(
                trial_rng, effective_t, sample_count, batch_size, True
            ))
            ideal_values.append(projected_statistic(
                trial_rng, effective_t, sample_count, batch_size, False
            ))
        real_accept = sum(value >= threshold for value in real_values)
        ideal_reject = sum(value < threshold for value in ideal_values)
        common.update({
            "status": "complete",
            "trials": trials,
            "real_mean": float(np.mean(real_values)),
            "real_std": float(np.std(real_values)),
            "ideal_mean": float(np.mean(ideal_values)),
            "ideal_std": float(np.std(ideal_values)),
            "real_accept_rate": real_accept / trials,
            "ideal_reject_rate": ideal_reject / trials,
            "accuracy": (real_accept + ideal_reject) / (2.0 * trials),
            "online_seconds": time.time() - started,
        })
        rows.append(common)
    return rows


def run_scaling(args: argparse.Namespace) -> list[dict[str, object]]:
    multipliers = parse_floats(args.multipliers)
    jobs = []
    for lam in parse_ints(args.lambdas):
        default_p = args.isd_p if args.isd_p is not None else (5 if lam <= 32 else 4)
        for setup in range(args.setups):
            seed = args.seed + lam * 1_000_003 + setup * 10_007
            jobs.append((
                lam, setup, seed, multipliers, args.trials, args.batch_size,
                args.max_samples, args.isd_time, args.isd_iterations, default_p,
            ))
    nested = parallel_map(scaling_job, jobs, args.workers)
    return [row for group in nested for row in group]


# ---------------------------------------------------------------------------
# ISD preprocessing trace


def popcount(value: int) -> int:
    method = getattr(value, "bit_count", None)
    return method() if method is not None else bin(value).count("1")


def isd_trace(
    matrix_b: np.ndarray,
    checkpoints: list[int],
    p: int,
    seed: int,
    time_limit: float,
) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    dimension, length = matrix_b.shape
    combinations = {
        weight: list(itertools.combinations(range(dimension), weight))
        for weight in range(1, p + 1)
    }
    best_weight = length + 1
    rows = []
    checkpoint_set = set(checkpoints)
    maximum = max(checkpoints)
    started = time.time()
    completed = 0
    for iteration in range(1, maximum + 1):
        if time.time() - started >= time_limit:
            break
        information_set = rng.choice(length, size=dimension, replace=False)
        information = information_set.tolist()
        lookup = set(information)
        permutation = information + [i for i in range(length) if i not in lookup]
        permuted = matrix_b[:, permutation]
        inverse = fdv.invert_f2(permuted[:, :dimension])
        if inverse is not None:
            systematic = (inverse @ permuted) % 2
            packed = [fdv.pack_row(row) for row in systematic]
            for combination_weight in range(1, p + 1):
                for indices in combinations[combination_weight]:
                    codeword = 0
                    for index in indices:
                        codeword ^= packed[index]
                    weight = popcount(codeword)
                    if 0 < weight < best_weight:
                        best_weight = weight
        completed = iteration
        if iteration in checkpoint_set:
            rows.append({
                "checkpoint": iteration,
                "iterations_completed": completed,
                "best_d": best_weight if best_weight <= length else "",
                "elapsed_seconds": time.time() - started,
                "censored": 0,
            })
    elapsed = time.time() - started
    existing = {int(row["checkpoint"]) for row in rows}
    for checkpoint in checkpoints:
        if checkpoint not in existing:
            rows.append({
                "checkpoint": checkpoint,
                "iterations_completed": completed,
                "best_d": best_weight if best_weight <= length else "",
                "elapsed_seconds": elapsed,
                "censored": 1,
            })
    return sorted(rows, key=lambda row: int(row["checkpoint"]))


def preprocess_job(job: tuple) -> list[dict[str, object]]:
    lam, setup, seed, checkpoints, p, time_limit = job
    rng = np.random.default_rng(seed)
    matrix_b = rng.integers(0, 2, size=(lam, 2 * lam), dtype=np.uint8)
    rows = isd_trace(matrix_b, checkpoints, p, seed + 500_009, time_limit)
    for row in rows:
        row.update({"lambda": lam, "setup": setup, "seed": seed, "isd_p": p})
        if row["best_d"] != "":
            d = int(row["best_d"])
            row["online_log2_M16"] = 4.0 + 2.0 * d * LOG2_3
    return rows


def run_preprocess(args: argparse.Namespace) -> list[dict[str, object]]:
    checkpoints = sorted(set(parse_ints(args.checkpoints)))
    jobs = []
    for lam in parse_ints(args.lambdas):
        p = args.isd_p if args.isd_p is not None else (5 if lam <= 32 else 4)
        for setup in range(args.setups):
            seed = args.seed + lam * 1_000_003 + setup * 10_007
            jobs.append((lam, setup, seed, checkpoints, p, args.time_limit))
    nested = parallel_map(preprocess_job, jobs, args.workers)
    return [row for group in nested for row in group]


# ---------------------------------------------------------------------------
# Exact signed-test errors


def run_exact(args: argparse.Namespace) -> list[dict[str, object]]:
    from scipy.stats import binom, norm

    rows = []
    for d in parse_ints(args.ds):
        epsilon = 3.0 ** (-d)
        real_probability = (1.0 + epsilon) / 2.0
        for multiplier in parse_floats(args.multipliers):
            sample_count = int(math.ceil(multiplier * (9 ** d)))
            boundary = sample_count * (1.0 + epsilon / 2.0) / 2.0
            minimum_positive = int(math.ceil(boundary - 1e-12))
            if sample_count <= args.exact_max_n:
                method = "exact_binomial"
                false_positive = float(binom.sf(
                    minimum_positive - 1, sample_count, 0.5
                ))
                false_negative = float(binom.cdf(
                    minimum_positive - 1, sample_count, real_probability
                ))
            else:
                # Continuity-corrected Gaussian approximation.  This avoids
                # the 32-bit-n limitation in the legacy SciPy version.
                method = "gaussian_continuity"
                cutoff = minimum_positive - 0.5
                ideal_mean = sample_count / 2.0
                ideal_sd = math.sqrt(sample_count / 4.0)
                real_mean = sample_count * real_probability
                real_sd = math.sqrt(
                    sample_count * real_probability * (1.0 - real_probability)
                )
                false_positive = float(norm.sf((cutoff - ideal_mean) / ideal_sd))
                false_negative = float(norm.cdf((cutoff - real_mean) / real_sd))
            rows.append({
                "d": d,
                "epsilon": epsilon,
                "multiplier": multiplier,
                "M": sample_count,
                "threshold_positive_count": minimum_positive,
                "method": method,
                "false_positive": false_positive,
                "false_negative": false_negative,
                "advantage": 1.0 - false_positive - false_negative,
                "balanced_accuracy": 1.0 - (false_positive + false_negative) / 2.0,
            })
    return rows


def add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260711)
    parser.add_argument("--workers", type=int, default=1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="experiment", required=True)

    rank = subparsers.add_parser("rank")
    add_common(rank)
    rank.add_argument("--lambdas", default="16,32,64,128,256")
    rank.add_argument("--key-modes", default="ternary,binary")
    rank.add_argument("--modulus", type=int, default=3)
    rank.add_argument("--trials", type=int, default=5000)
    rank.add_argument("--stress-d", type=int, default=16)
    rank.add_argument("--stress-gaps", default="0,1,2,3,4,6,8,12")
    rank.add_argument("--stress-trials", type=int, default=5000)

    correlation = subparsers.add_parser("correlation")
    add_common(correlation)
    correlation.add_argument("--lam", type=int, default=32)
    correlation.add_argument("--moduli", default="3,5,7")
    correlation.add_argument("--ds", default="1,2,3,4,5,6")
    correlation.add_argument("--samples", type=int, default=200000)
    correlation.add_argument("--setups", type=int, default=8)
    correlation.add_argument("--batch-size", type=int, default=8192)
    correlation.add_argument("--min-snr", type=float, default=2.0)
    correlation.add_argument("--include-standard", action="store_true")

    scaling = subparsers.add_parser("scaling")
    add_common(scaling)
    scaling.add_argument("--lambdas", default="12,16,20,24,28")
    scaling.add_argument("--setups", type=int, default=10)
    scaling.add_argument("--trials", type=int, default=10)
    scaling.add_argument("--multipliers", default="0.5,1,2,4,8,16")
    scaling.add_argument("--batch-size", type=int, default=32768)
    scaling.add_argument("--max-samples", type=int, default=20000000)
    scaling.add_argument("--isd-time", type=float, default=300.0)
    scaling.add_argument("--isd-iterations", type=int, default=400)
    scaling.add_argument("--isd-p", type=int)

    preprocess = subparsers.add_parser("preprocess")
    add_common(preprocess)
    preprocess.add_argument("--lambdas", default="30,32,36,40,42")
    preprocess.add_argument("--setups", type=int, default=20)
    preprocess.add_argument("--checkpoints", default="25,50,100,200,400")
    preprocess.add_argument("--time-limit", type=float, default=1200.0)
    preprocess.add_argument("--isd-p", type=int)

    exact = subparsers.add_parser("exact")
    add_common(exact)
    exact.add_argument("--ds", default="1,2,3,4,5,6,7,8,9,10,11,12")
    exact.add_argument("--multipliers", default="0.5,1,2,4,8,16")
    exact.add_argument("--exact-max-n", type=int, default=100000000)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    started = time.time()
    if args.experiment == "rank":
        rows = run_rank(args)
    elif args.experiment == "correlation":
        rows = run_correlation(args)
    elif args.experiment == "scaling":
        rows = run_scaling(args)
    elif args.experiment == "preprocess":
        rows = run_preprocess(args)
    elif args.experiment == "exact":
        rows = run_exact(args)
    else:
        raise AssertionError(args.experiment)
    rows.sort(key=lambda row: tuple(str(value) for value in row.values()))
    write_rows(args.out, rows)
    write_manifest(args.out, args, started, len(rows))
    print(f"wrote {len(rows)} rows to {args.out}", flush=True)


if __name__ == "__main__":
    main()
