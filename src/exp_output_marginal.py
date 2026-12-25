#!/usr/bin/env python3
"""Exact output-marginal experiment for Reversed Many-to-One.

For small parameters, enumerate every value of the active ternary input and
compare two distributions on the binary output:

  1. the actual output marginal of the wPRF for a fixed random A, B, and key;
  2. the auxiliary model B w with independent Bernoulli(1/3) coordinates.

The experiment reports total variation, chi-square divergence from uniform,
and the largest nontrivial Fourier coefficient.  Keys have the typical support
size round(2n/3); their support and nonzero values are sampled uniformly.

The defaults are sized to finish on a workstation while still reaching the
first parameters at which some codeword supports exceed the key support.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import socket
import sys
import time
from pathlib import Path

import numpy as np


DEFAULT_CONFIG = "4:100,6:50,7:20,8:10,9:5"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fwht(values: np.ndarray) -> np.ndarray:
    """Return the unnormalized Walsh--Hadamard transform."""
    out = np.asarray(values, dtype=np.float64).copy()
    width = 1
    while width < len(out):
        for start in range(0, len(out), 2 * width):
            left = out[start:start + width].copy()
            right = out[start + width:start + 2 * width].copy()
            out[start:start + width] = left + right
            out[start + width:start + 2 * width] = left - right
        width *= 2
    return out


def binary_rows(count: int, width: int) -> np.ndarray:
    values = np.arange(count, dtype=np.uint64)[:, None]
    shifts = np.arange(width, dtype=np.uint64)[None, :]
    return ((values >> shifts) & 1).astype(np.int16)


def auxiliary_distribution(B: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (probabilities, Fourier coefficients, codeword weights)."""
    t = B.shape[0]
    tests = binary_rows(2 ** t, t)
    codewords = (tests @ B.astype(np.int16)) % 2
    weights = codewords.sum(axis=1).astype(np.int16)
    fourier = np.power(3.0, -weights.astype(np.float64))
    probabilities = fwht(fourier) / (2 ** t)
    return probabilities, fourier, weights


def exact_actual_distribution(
    A: np.ndarray,
    B: np.ndarray,
    key: np.ndarray,
    batch_size: int,
) -> tuple[np.ndarray, int, float]:
    """Enumerate the actual output distribution for one fixed instance."""
    support = np.flatnonzero(key)
    active_matrix = (
        A[:, support].astype(np.int16) * key[support][None, :].astype(np.int16)
    ) % 3
    support_size = len(support)
    state_count = 3 ** support_size
    output_count = 2 ** B.shape[0]
    histogram = np.zeros(output_count, dtype=np.int64)
    powers_of_two = 1 << np.arange(B.shape[0], dtype=np.int64)

    started = time.time()
    for start in range(0, state_count, batch_size):
        stop = min(start + batch_size, state_count)
        quotient = np.arange(start, stop, dtype=np.int64)
        ternary = np.empty((stop - start, support_size), dtype=np.int16)
        for column in range(support_size):
            ternary[:, column] = quotient % 3
            quotient //= 3

        middle = (ternary @ active_matrix.T) % 3
        internal = (middle == 1).astype(np.int16)
        output = (internal @ B.astype(np.int16).T) % 2
        indices = output.astype(np.int64) @ powers_of_two
        histogram += np.bincount(indices, minlength=output_count)

    probabilities = histogram.astype(np.float64) / state_count
    return probabilities, state_count, time.time() - started


def metrics(probabilities: np.ndarray) -> tuple[float, float, np.ndarray]:
    uniform_mass = 1.0 / len(probabilities)
    fourier = fwht(probabilities)
    chi_square = float(np.sum(fourier[1:] ** 2))
    total_variation = 0.5 * float(np.sum(np.abs(probabilities - uniform_mass)))
    return chi_square, total_variation, fourier


def run_instance(lam: int, seed: int, batch_size: int) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    n = math.ceil(4.0 * lam / math.log2(3.0))
    m = 2 * lam
    t = lam
    support_size = round(2 * n / 3)

    A = rng.integers(0, 3, size=(m, n), dtype=np.int16)
    B = rng.integers(0, 2, size=(t, m), dtype=np.int16)
    support = rng.choice(n, size=support_size, replace=False)
    key = np.zeros(n, dtype=np.int16)
    key[support] = rng.integers(1, 3, size=support_size, dtype=np.int16)

    actual, state_count, elapsed = exact_actual_distribution(
        A, B, key, batch_size=batch_size
    )
    auxiliary, auxiliary_fourier, weights = auxiliary_distribution(B)
    actual_chi, actual_tv, actual_fourier = metrics(actual)
    auxiliary_chi, auxiliary_tv, _ = metrics(auxiliary)

    tolerance = 1e-11
    changed_characters = int(
        np.count_nonzero(np.abs(actual_fourier[1:] - auxiliary_fourier[1:]) > tolerance)
    )
    max_actual = float(np.max(np.abs(actual_fourier[1:])))
    max_auxiliary = float(np.max(auxiliary_fourier[1:]))

    return {
        "lambda": lam,
        "seed": seed,
        "n": n,
        "m": m,
        "t": t,
        "support_size": support_size,
        "states_enumerated": state_count,
        "d_min": int(np.min(weights[1:])),
        "d_max": int(np.max(weights[1:])),
        "chi2_actual": actual_chi,
        "chi2_auxiliary": auxiliary_chi,
        "chi2_ratio": actual_chi / auxiliary_chi,
        "tv_actual": actual_tv,
        "tv_auxiliary": auxiliary_tv,
        "max_fourier_actual": max_actual,
        "max_fourier_auxiliary": max_auxiliary,
        "max_fourier_ratio": max_actual / max_auxiliary,
        "changed_characters": changed_characters,
        "elapsed_sec": elapsed,
    }


def parse_config(specification: str) -> list[tuple[int, int]]:
    result: list[tuple[int, int]] = []
    for item in specification.split(","):
        lam_text, trials_text = item.split(":", maxsplit=1)
        result.append((int(lam_text), int(trials_text)))
    return result


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict[str, object]]) -> None:
    print("lambda  trials  states/instance  mean chi2 ratio  max chi2 ratio  "
          "max-bias preserved")
    for lam in sorted({int(row["lambda"]) for row in rows}):
        selected = [row for row in rows if int(row["lambda"]) == lam]
        ratios = [float(row["chi2_ratio"]) for row in selected]
        preserved = sum(
            abs(float(row["max_fourier_ratio"]) - 1.0) <= 1e-10
            for row in selected
        )
        print(
            f"{lam:6d}  {len(selected):6d}  "
            f"{int(selected[0]['states_enumerated']):15,d}  "
            f"{np.mean(ratios):15.6f}  {max(ratios):14.6f}  "
            f"{preserved:3d}/{len(selected):<3d}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG,
                        help="comma-separated lambda:trials pairs")
    parser.add_argument("--batch-size", type=int, default=100_000)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "output_marginal_exact.csv",
    )
    args = parser.parse_args()
    started = time.time()

    rows: list[dict[str, object]] = []
    for lam, trials in parse_config(args.config):
        for trial in range(trials):
            seed = 1_000_003 * lam + trial
            row = run_instance(lam, seed, args.batch_size)
            rows.append(row)
            print(
                f"lambda={lam}, trial={trial + 1}/{trials}, "
                f"chi2 ratio={float(row['chi2_ratio']):.6f}",
                flush=True,
            )

    write_csv(args.out, rows)
    script = Path(__file__).resolve()
    manifest = {
        "command": sys.argv,
        "arguments": vars(args),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version,
        "numpy": np.__version__,
        "started_unix": started,
        "finished_unix": time.time(),
        "elapsed_seconds": time.time() - started,
        "rows": len(rows),
        "file_sha256": file_sha256(args.out),
        "script": script.name,
        "script_sha256": file_sha256(script),
        "environment_threads": {
            name: os.environ.get(name)
            for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        },
    }
    args.out.with_suffix(args.out.suffix + ".manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    print_summary(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
