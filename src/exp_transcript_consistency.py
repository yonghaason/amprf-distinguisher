#!/usr/bin/env python3
"""Exhaustive key-consistency counts for full weak-PRF transcripts.

For small Reversed Many-to-One parameters, enumerate all ternary keys and
count how many remain consistent after each of q input-output pairs.  The
same public setup and inputs are tested with a real transcript and with
independent uniform outputs.  This is a finite-parameter check of the
information-theoretic consistency test, not an efficient attack.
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
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_spec(value: str) -> list[tuple[int, int]]:
    result = []
    for item in value.split(","):
        lam_text, trials_text = item.split(":", 1)
        lam, trials = int(lam_text), int(trials_text)
        if lam < 1 or trials < 1:
            raise ValueError("lambda and trial counts must be positive")
        result.append((lam, trials))
    return result


def keys_from_interval(start: int, count: int, n: int) -> np.ndarray:
    values = np.arange(start, start + count, dtype=np.int64)
    keys = np.empty((count, n), dtype=np.int8)
    for column in range(n):
        keys[:, column] = values % 3
        values //= 3
    return keys


def evaluate(keys: np.ndarray, x: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    effective = (keys * x[None, :]) % 3
    middle = (effective.astype(np.int16) @ A.T.astype(np.int16)) % 3
    reduced = (middle == 1).astype(np.int16)
    return (reduced @ B.T.astype(np.int16)) & 1


def evaluate_one(key: np.ndarray, x: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return evaluate(key[None, :], x, A, B)[0].astype(np.int8)


def trial_job(job: tuple[int, int, int, int, int]) -> list[dict[str, object]]:
    lam, trial, queries, batch_size, seed = job
    rng = np.random.default_rng(seed)
    n = math.ceil(4.0 * lam / math.log2(3.0))
    m, t = 2 * lam, lam
    A = rng.integers(0, 3, size=(m, n), dtype=np.int8)
    B = rng.integers(0, 2, size=(t, m), dtype=np.int8)
    true_key = rng.integers(0, 3, size=n, dtype=np.int8)
    inputs = rng.integers(0, 3, size=(queries, n), dtype=np.int8)
    real_outputs = np.stack([evaluate_one(true_key, x, A, B) for x in inputs])
    ideal_outputs = rng.integers(0, 2, size=(queries, t), dtype=np.int8)

    total_keys = 3**n
    real_counts = [total_keys] + [0] * queries
    ideal_counts = [total_keys] + [0] * queries
    started = time.time()

    for start in range(0, total_keys, batch_size):
        count = min(batch_size, total_keys - start)
        keys = keys_from_interval(start, count, n)
        active_real = np.ones(count, dtype=bool)
        active_ideal = np.ones(count, dtype=bool)
        for query in range(queries):
            active_union = active_real | active_ideal
            if not active_union.any():
                break
            indices = np.flatnonzero(active_union)
            outputs = evaluate(keys[indices], inputs[query], A, B)
            real_match = np.all(outputs == real_outputs[query], axis=1)
            ideal_match = np.all(outputs == ideal_outputs[query], axis=1)
            updated_real = np.zeros(count, dtype=bool)
            updated_ideal = np.zeros(count, dtype=bool)
            updated_real[indices] = active_real[indices] & real_match
            updated_ideal[indices] = active_ideal[indices] & ideal_match
            active_real, active_ideal = updated_real, updated_ideal
            real_counts[query + 1] += int(active_real.sum())
            ideal_counts[query + 1] += int(active_ideal.sum())

    elapsed = time.time() - started
    if real_counts[-1] < 1:
        raise AssertionError("the sampled real key was lost from the consistency set")

    rows: list[dict[str, object]] = []
    for query in range(queries + 1):
        union_mean = total_keys / (2.0 ** (query * t))
        for world, candidates in (("real", real_counts[query]), ("ideal", ideal_counts[query])):
            rows.append({
                "lambda": lam,
                "trial": trial,
                "seed": seed,
                "n": n,
                "m": m,
                "t": t,
                "queries": query,
                "world": world,
                "consistent_keys": candidates,
                "log2_consistent_keys": math.log2(candidates) if candidates else float("-inf"),
                "union_mean": union_mean,
                "union_any_bound": min(1.0, union_mean),
                "total_keys": total_keys,
                "elapsed_seconds": elapsed,
            })
    return rows


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", default="2:100,3:50,4:20,5:8")
    parser.add_argument("--queries", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=65536)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260711)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.queries < 1 or args.batch_size < 1 or args.workers < 1:
        parser.error("queries, batch size, and workers must be positive")

    started = time.time()
    jobs = []
    for lam, trials in parse_spec(args.spec):
        for trial in range(trials):
            jobs.append((
                lam, trial, args.queries, args.batch_size,
                args.seed + 1_000_003 * lam + 10_007 * trial,
            ))
    rows: list[dict[str, object]] = []
    if args.workers == 1:
        for job in jobs:
            rows.extend(trial_job(job))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(trial_job, job) for job in jobs]
            for completed, future in enumerate(as_completed(futures), start=1):
                rows.extend(future.result())
                print(f"completed {completed}/{len(futures)} trials", flush=True)
    rows.sort(key=lambda row: (int(row["lambda"]), int(row["trial"]), str(row["world"]), int(row["queries"])))
    write_rows(args.out, rows)

    script = Path(__file__).resolve()
    manuscript = script.parent.parent / "main.tex"
    if not manuscript.exists():
        manuscript = script.parent.parent / "paper" / "main.tex"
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
        "file_sha256": sha256(args.out),
        "script": script.name,
        "script_sha256": sha256(script),
        "manuscript_sha256": sha256(manuscript),
        "environment_threads": {
            name: os.environ.get(name)
            for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        },
    }
    with args.out.with_suffix(args.out.suffix + ".manifest.json").open("w") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True, default=str)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
