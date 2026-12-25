#!/usr/bin/env python3
"""Generate one large-parameter distinguisher-validation CSV row (Table 2).

This is the driver behind ``results/large-parameter/raw/*.csv``.
It uses the signed correlation statistic from Algorithm 1 and the threshold
``16 * 9**d``.  The CSV column ``p`` is the maximum information-set weight
enumerated by the bounded ISD preprocessing routine; it is not a field modulus.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import time
from pathlib import Path

import numpy as np

import experiments as exp


def popcount(value: int) -> int:
    """Return the Hamming weight on Python versions before ``int.bit_count``."""
    method = getattr(value, "bit_count", None)
    return method() if method is not None else bin(value).count("1")


def invert_f2(matrix: np.ndarray) -> np.ndarray | None:
    work = matrix.copy().astype(np.uint8)
    size = work.shape[0]
    inverse = np.eye(size, dtype=np.uint8)
    for column in range(size):
        pivots = np.flatnonzero(work[column:, column])
        if len(pivots) == 0:
            return None
        pivot = column + int(pivots[0])
        if pivot != column:
            work[[column, pivot]] = work[[pivot, column]]
            inverse[[column, pivot]] = inverse[[pivot, column]]
        for row in range(size):
            if row != column and work[row, column]:
                work[row] ^= work[column]
                inverse[row] ^= inverse[column]
    return inverse


def pack_row(row: np.ndarray) -> int:
    packed = 0
    for index, bit in enumerate(row):
        if bit:
            packed |= 1 << index
    return packed


def isd_search_low_weight(
    B: np.ndarray,
    time_limit: float,
    max_iter: int,
    p: int,
    seed: int,
) -> tuple[np.ndarray | None, int, dict[str, float | int]]:
    """Bounded ISD search used by the archived large-validation runs."""
    rng = np.random.default_rng(seed)
    dimension, length = B.shape
    combinations = {
        weight: list(itertools.combinations(range(dimension), weight))
        for weight in range(1, p + 1)
    }
    best_weight = length + 1
    best_test: np.ndarray | None = None
    started = time.time()
    iterations = 0

    while iterations < max_iter and time.time() - started < time_limit:
        iterations += 1
        information_set = rng.choice(length, size=dimension, replace=False)
        information = information_set.tolist()
        information_lookup = set(information)
        permutation = information + [
            index for index in range(length) if index not in information_lookup
        ]
        permuted = B[:, permutation]
        inverse = invert_f2(permuted[:, :dimension])
        if inverse is None:
            continue
        systematic = (inverse @ permuted) % 2
        rows = [pack_row(row) for row in systematic]

        for weight in range(1, p + 1):
            for indices in combinations[weight]:
                codeword = 0
                for index in indices:
                    codeword ^= rows[index]
                candidate_weight = popcount(codeword)
                if 0 < candidate_weight < best_weight:
                    selector = np.zeros(dimension, dtype=np.uint8)
                    selector[list(indices)] = 1
                    best_test = ((selector @ inverse) % 2).astype(np.uint8)
                    best_weight = candidate_weight

    return best_test, best_weight, {
        "iters": iterations,
        "elapsed_sec": time.time() - started,
    }


def prepare_projection(
    A: np.ndarray, B: np.ndarray, key: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    parity = (test.astype(np.int16) @ B.astype(np.int16)) % 2
    effective_matrix = (
        A.astype(np.int16) * key.astype(np.int16)[None, :]
    ) % 3
    return effective_matrix.T, parity.astype(np.int16)


def signed_statistic(
    effective_matrix_t: np.ndarray,
    parity: np.ndarray,
    test: np.ndarray,
    sample_count: int,
    rng: np.random.Generator,
    real: bool,
    batch_size: int,
) -> tuple[float, float]:
    """Sample the signed parity statistic of Algorithm 1.

    Only the d intermediate coordinates selected by ``parity`` are formed, and
    the ternary matmul runs in float32 so that it reaches BLAS.  Every partial
    sum is a non-negative integer of size at most 4n < 2**24 and is therefore
    represented exactly.
    """
    correlation_sum = 0
    completed = 0
    started = time.time()
    last_report = started
    if real:
        cols = np.flatnonzero(parity)
        proj = np.ascontiguousarray(effective_matrix_t[:, cols].astype(np.float32))
        width = effective_matrix_t.shape[0]
    else:
        mask_cols = np.flatnonzero(test)
        width = len(test)
    while completed < sample_count:
        current = min(batch_size, sample_count - completed)
        if real:
            inputs = rng.integers(0, 3, size=(current, width), dtype=np.int8)
            middle = np.rint(inputs.astype(np.float32) @ proj).astype(np.int32)
            middle %= 3
            bits = (middle == 1).sum(axis=1) & 1
        else:
            outputs = rng.integers(0, 2, size=(current, width), dtype=np.int8)
            bits = outputs[:, mask_cols].sum(axis=1) & 1
        correlation_sum += current - 2 * int(bits.sum())
        completed += current
        now = time.time()
        if now - last_report >= 900.0:
            frac = completed / sample_count
            rate = completed / max(now - started, 1e-9)
            eta_h = (sample_count - completed) / max(rate, 1e-9) / 3600.0
            print(
                f"[progress] {'real' if real else 'ideal'} "
                f"{completed}/{sample_count} ({100*frac:.2f}%) "
                f"{rate/1e6:.2f} M/s eta={eta_h:.2f}h "
                f"partial_corr={correlation_sum/completed:+.6e}",
                flush=True,
            )
            last_report = now
    return correlation_sum / sample_count, time.time() - started


def append_row(path: Path, header: list[str], row: list[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if not exists:
            writer.writerow(header)
        writer.writerow(row)


def run(args: argparse.Namespace) -> None:
    lam = args.lam
    rng = np.random.default_rng(args.seed + lam)
    n = math.ceil(4.0 * lam / math.log2(3.0))
    m = 2 * lam
    t = lam
    A = rng.integers(0, 3, size=(m, n), dtype=np.uint8)
    B = rng.integers(0, 2, size=(t, m), dtype=np.uint8)
    key = exp.sample_reversed_key(n, rng).astype(np.uint8)

    p = args.p if args.p is not None else (5 if lam <= 32 else 4)
    test, d, preprocessing = isd_search_low_weight(
        B,
        time_limit=args.time_limit,
        max_iter=args.max_iter,
        p=p,
        seed=args.seed + 1000 + lam,
    )
    if test is None:
        raise RuntimeError("bounded ISD search did not find a nonzero codeword")

    epsilon = 3.0 ** (-d)
    threshold = epsilon / 2.0
    sample_count = math.ceil(args.multiplier * 3.0 ** (2 * d))
    effective_matrix_t, parity = prepare_projection(A, B, key, test)

    real_statistics: list[float] = []
    random_statistics: list[float] = []
    real_time = 0.0
    random_time = 0.0
    for trial in range(args.trials):
        statistic, elapsed = signed_statistic(
            effective_matrix_t, parity, test, sample_count, rng,
            real=True, batch_size=args.batch_size,
        )
        real_statistics.append(statistic)
        real_time += elapsed
        statistic, elapsed = signed_statistic(
            effective_matrix_t, parity, test, sample_count, rng,
            real=False, batch_size=args.batch_size,
        )
        random_statistics.append(statistic)
        random_time += elapsed
        print(f"trial {trial + 1}/{args.trials} complete", flush=True)

    real_accept = sum(value >= threshold for value in real_statistics)
    random_reject = sum(value < threshold for value in random_statistics)
    header = [
        "lambda", "mode", "trials", "n", "m", "t", "d",
        "eps_pred", "threshold", "M_th", "log2_M_th",
        "preprocess_iters", "preprocess_time_sec",
        "real_mean", "real_std", "rand_mean", "rand_std",
        "real_accept_rate", "rand_reject_rate", "total_accuracy",
        "real_time_sec", "rand_time_sec", "total_time_sec", "p", "seed",
        "multiplier",
    ]
    row = [
        lam, "heuristic", args.trials, n, m, t, d,
        f"{epsilon:.6e}", f"{threshold:.6e}", sample_count,
        f"{math.log2(sample_count):.3f}", preprocessing["iters"],
        f"{float(preprocessing['elapsed_sec']):.1f}",
        f"{float(np.mean(real_statistics)):.6e}",
        f"{float(np.std(real_statistics)):.6e}",
        f"{float(np.mean(random_statistics)):.6e}",
        f"{float(np.std(random_statistics)):.6e}",
        f"{real_accept / args.trials:.4f}",
        f"{random_reject / args.trials:.4f}",
        f"{(real_accept + random_reject) / (2 * args.trials):.4f}",
        f"{real_time:.1f}", f"{random_time:.1f}",
        f"{real_time + random_time:.1f}", p, args.seed,
        f"{args.multiplier:g}",
    ]
    append_row(args.out, header, row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lam", type=int, required=True)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--time-limit", type=float, default=1200)
    parser.add_argument("--max-iter", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=65_536)
    parser.add_argument("--p", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--multiplier", type=float, default=float(exp.DISTINGUISHER_M_FACTOR),
                        help="budget constant c in M = c * 9^d (default 16)")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
