#!/usr/bin/env python3
"""Rank condition and parity correlation on the implementation-deployed instance.

This is the experiment of Section 4.2.  The deployed AltModPrf instance uses a
binary key k in {0,1}^512, an input x = G s expanded from a uniform 128-bit
seed s by the public systematic matrix G, and the fixed ternary code A_ap.
The intermediate vector is w = phi(A_ap (k . x) mod 3) with phi(1) = 1 and
phi(0) = phi(2) = 0.

For each weight d and each sampled key the script selects d intermediate
coordinates J uniformly at random and

  (i)  computes the rank over F_3 of the rows J of A_ap restricted to the
       support of k (the rank condition of Proposition reduction is rank = d);
  (ii) estimates the correlation E[(-1)^{sum_{j in J} w_j}] from N uniform
       seeds and compares it with the predicted value 3^{-d}.

All arithmetic is on bit-packed integers, so the statistic is exact up to the
sampling error 1/sqrt(N).  The matrices are read from ``deployed-instance/``:
``Ghat_cols.hex`` (column i of G as 512 bits, byte-wise, least significant bit
first) and ``A_ternary.txt`` (line j is column j of A_ap as 256 trits).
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

KEY_BITS = 512
SEED_BITS = 128
MID = 256
WORDS = KEY_BITS // 64
DEFAULT_SPEC = ",".join(f"{d}:40:30000000" for d in range(1, 7))
DEFAULT_MATRICES = Path(__file__).resolve().parent.parent / "deployed-instance"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pack_bits(bits: np.ndarray) -> np.ndarray:
    """Pack a 0/1 vector of length 512 into 8 little-endian uint64 words."""
    assert bits.shape == (KEY_BITS,)
    return np.packbits(bits.astype(np.uint8), bitorder="little").view(np.uint64)


def load_g_columns(path: Path) -> np.ndarray:
    """Return G as a (128, 512) 0/1 array; row i is column i of G."""
    columns = []
    for line in path.read_text().split():
        raw = np.frombuffer(bytes.fromhex(line), dtype=np.uint8)
        assert raw.size == KEY_BITS // 8, path
        columns.append(np.unpackbits(raw, bitorder="little"))
    g = np.array(columns, dtype=np.uint8)
    assert g.shape == (SEED_BITS, KEY_BITS), g.shape
    # G = [I_128 | G']^T: the first 128 bits of column i form the unit vector e_i.
    assert np.array_equal(g[:, :SEED_BITS], np.eye(SEED_BITS, dtype=np.uint8)), "G is not systematic"
    return g


def load_a(path: Path) -> np.ndarray:
    """Return A_ap as a (256, 512) array over {0,1,2}."""
    lines = path.read_text().split()
    assert len(lines) == KEY_BITS and all(len(line) == MID for line in lines), path
    columns = np.array([[int(ch) for ch in line] for line in lines], dtype=np.int8)
    return np.ascontiguousarray(columns.T)


def expansion_table(g: np.ndarray) -> np.ndarray:
    """table[b, v] = XOR of the columns 8b+j of G over the bits j set in v."""
    packed = np.array([pack_bits(g[i]) for i in range(SEED_BITS)])  # (128, 8)
    table = np.zeros((SEED_BITS // 8, 256, WORDS), dtype=np.uint64)
    for byte in range(SEED_BITS // 8):
        for value in range(256):
            acc = np.zeros(WORDS, dtype=np.uint64)
            for bit in range(8):
                if value >> bit & 1:
                    acc ^= packed[8 * byte + bit]
            table[byte, value] = acc
    return table


def rank_mod3(matrix: np.ndarray) -> int:
    work = (matrix.astype(np.int64) % 3).copy()
    rows, cols = work.shape
    rank = 0
    for col in range(cols):
        if rank == rows:
            break
        pivots = np.flatnonzero(work[rank:, col])
        if pivots.size == 0:
            continue
        pivot = rank + int(pivots[0])
        if pivot != rank:
            work[[rank, pivot]] = work[[pivot, rank]]
        inverse = 1 if work[rank, col] == 1 else 2  # inverses mod 3
        work[rank] = (work[rank] * inverse) % 3
        others = np.flatnonzero(work[:, col])
        for row in others:
            if row != rank:
                work[row] = (work[row] - work[row, col] * work[rank]) % 3
        rank += 1
    return rank


def trial(job: tuple) -> dict[str, object]:
    d, key_index, samples, batch_size, seed, matrices = job
    g = load_g_columns(matrices / "Ghat_cols.hex")
    a = load_a(matrices / "A_ternary.txt")
    table = expansion_table(g)
    rng = np.random.default_rng(seed)

    key = rng.integers(0, 2, size=KEY_BITS, dtype=np.uint8)
    coords = np.sort(rng.choice(MID, size=d, replace=False))
    support = np.flatnonzero(key)
    rank = rank_mod3(a[coords][:, support])

    key_packed = pack_bits(key)
    ones = np.array([pack_bits((a[j] == 1).astype(np.uint8)) for j in coords])  # (d, 8)
    twos = np.array([pack_bits((a[j] == 2).astype(np.uint8)) for j in coords])

    started = time.time()
    correlation_sum = 0
    w_count = 0
    done = 0
    while done < samples:
        current = min(batch_size, samples - done)
        seed_bytes = rng.integers(0, 256, size=(current, SEED_BITS // 8), dtype=np.uint8)
        x = table[0, seed_bytes[:, 0]].copy()
        for byte in range(1, SEED_BITS // 8):
            x ^= table[byte, seed_bytes[:, byte]]
        z = x & key_packed
        parity = np.zeros(current, dtype=np.uint8)
        for j in range(d):
            count = np.bitwise_count(z & ones[j]).sum(axis=1, dtype=np.int32)
            count += 2 * np.bitwise_count(z & twos[j]).sum(axis=1, dtype=np.int32)
            w = ((count % 3) == 1).astype(np.uint8)
            w_count += int(w.sum())
            parity ^= w
        correlation_sum += current - 2 * int(parity.sum())
        done += current
    elapsed = time.time() - started

    correlation = correlation_sum / samples
    predicted = 3.0 ** (-d)
    return {
        "d": d,
        "key_index": key_index,
        "seed": seed,
        "support_size": int(support.size),
        "coords": ";".join(str(int(c)) for c in coords),
        "rank": rank,
        "rank_ok": int(rank == d),
        "samples": samples,
        "correlation": correlation,
        "predicted": predicted,
        "ratio": correlation / predicted,
        "std_error": 1.0 / math.sqrt(samples),
        "mean_w": w_count / (samples * d),
        "elapsed_seconds": elapsed,
    }


def parse_spec(spec: str) -> list[tuple[int, int, int]]:
    result = []
    for item in spec.split(","):
        d, keys, samples = (int(v) for v in item.split(":"))
        assert 1 <= d <= MID and keys >= 1 and samples >= 1, item
        result.append((d, keys, samples))
    return result


def print_summary(rows: list[dict[str, object]]) -> None:
    print(f"{'d':>2} {'keys':>4} {'rank=d':>6} {'|S_k| mean':>10} {'samples/key':>11} "
          f"{'corr/3^-d':>9} {'+-':>7} {'min':>6} {'max':>6} {'Pr[w=1]':>8}")
    for d in sorted({int(r["d"]) for r in rows}):
        items = [r for r in rows if int(r["d"]) == d]
        pooled = float(np.mean([r["correlation"] for r in items]))
        predicted = 3.0 ** (-d)
        se = math.sqrt(sum(1.0 / int(r["samples"]) for r in items)) / len(items) / predicted
        ratios = [float(r["ratio"]) for r in items]
        print(f"{d:>2} {len(items):>4} {sum(int(r['rank_ok']) for r in items):>6} "
              f"{np.mean([r['support_size'] for r in items]):>10.1f} "
              f"{int(items[0]['samples']):>11d} {pooled / predicted:>9.4f} {se:>7.4f} "
              f"{min(ratios):>6.3f} {max(ratios):>6.3f} {np.mean([r['mean_w'] for r in items]):>8.5f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", default=DEFAULT_SPEC, help="comma-separated d:keys:samples triples")
    parser.add_argument("--batch-size", type=int, default=262144)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260711)
    parser.add_argument("--matrices", type=Path, default=DEFAULT_MATRICES)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    started = time.time()
    jobs = [
        (d, key_index, samples, args.batch_size, args.seed + 1_000_003 * d + 10_007 * key_index, args.matrices)
        for d, keys, samples in parse_spec(args.spec)
        for key_index in range(keys)
    ]
    rows: list[dict[str, object]] = []
    if args.workers == 1:
        for index, job in enumerate(jobs, start=1):
            rows.append(trial(job))
            print(f"completed {index}/{len(jobs)} (d={job[0]}, key {job[1]})", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(trial, job) for job in jobs]
            for index, future in enumerate(as_completed(futures), start=1):
                rows.append(future.result())
                print(f"completed {index}/{len(jobs)}", flush=True)
    rows.sort(key=lambda r: (int(r["d"]), int(r["key_index"])))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    script = Path(__file__).resolve()
    manifest = {
        "command": sys.argv,
        "arguments": {k: str(v) for k, v in vars(args).items()},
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
        "matrices_sha256": {
            name: file_sha256(args.matrices / name) for name in ("Ghat_cols.hex", "A_ternary.txt")
        },
    }
    args.out.with_suffix(args.out.suffix + ".manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print_summary(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
