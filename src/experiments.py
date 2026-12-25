#!/usr/bin/env python3
"""Shared sampling and linear-algebra routines for the paper experiments.

``pc_experiment_suite.py`` and ``full_distinguisher_validate.py`` import this
module.  It can also run the small-parameter diagnostic routines directly.

Usage:
  python experiments.py                 # run all table-oriented experiments
  python experiments.py internal        # Figure: intermediate-vector mean
  python experiments.py bias            # Table/Figure: bias verification
  python experiments.py distinguisher   # Table/Figure: small-lambda distinguisher
  python experiments.py dmin            # Table/Figure: minimum distance scaling
  python experiments.py collision       # Table/Figure: standard-variant collisions
  python experiments.py figures         # regenerate figure PDFs into ../figs/
"""

import math
import sys
from pathlib import Path

import numpy as np


LOG2_3 = math.log2(3.0)


def reversed_input_length(lam):
    """Return the prescribed ceil(4 lambda / log_2(3)) input length."""
    return int(math.ceil(4.0 * lam / LOG2_3))


###############################################################################
# Helpers
###############################################################################

def sample_binary_matrix(rows, cols, rng):
    """Sample a uniform random binary matrix over F_2."""
    return rng.integers(0, 2, size=(rows, cols), dtype=np.int8)


def sample_ternary_vector(n, rng):
    """Sample a uniform random vector over Z_3."""
    return rng.integers(0, 3, size=n, dtype=np.int8)


def sample_reversed_key(n, rng):
    """Sample a uniform key from Z_3^n, including the all-zero key."""
    return sample_ternary_vector(n, rng)


def sample_binary_vector(n, rng):
    """Sample a uniform random vector over F_2."""
    return rng.integers(0, 2, size=n, dtype=np.int8)


def pointwise_mod(k, x, q):
    """Pointwise product k ⊙ x mod q."""
    return (k * x) % q


def mat_vec_mod(M, v, q):
    """Matrix-vector product M·v mod q."""
    return M.dot(v.astype(np.int64)) % q


def phi(z):
    """Map φ: Z_3 → F_2, φ(0) = φ(2) = 0, φ(1) = 1."""
    return (z == 1).astype(np.int8)


ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT.parent / "figs"
DISTINGUISHER_M_FACTOR = 16.0


def get_plt():
    """Import matplotlib only when figure generation is requested."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "matplotlib is required to generate figures; install it or run a "
            "table-only experiment command."
        ) from exc
    return plt


def save_plot(fig, name):
    """Save a matplotlib figure into figs/ with stable styling."""
    plt = get_plt()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {path}")


###############################################################################
# APRR Reversed Many-to-One: F(k, x) = B ·_2 φ(A ·_3 (k ⊙_3 x))
# A ∈ Z_3^{m×n}, B ∈ F_2^{t×m}, k,x ∈ Z_3^n, output ∈ F_2^t
# Parameters: n ≈ 2.52λ, m = 2λ, t = λ
###############################################################################

def reversed_mto(A, B, k, x):
    """
    Evaluate the Reversed Many-to-One wPRF.
    A: m×n matrix over Z_3, B: t×m matrix over F_2, k: n-vector over Z_3,
    x: n-vector over Z_3.
    Returns t-vector over F_2.
    """
    z = mat_vec_mod(A, pointwise_mod(k, x, 3), 3)  # m-vector over Z_3
    w = phi(z)                                       # m-vector over F_2
    return mat_vec_mod(B, w, 2)                      # t-vector over F_2


###############################################################################
# APRR Standard Many-to-One: F_k(x) = B ·_3 (A ·_2 (k ⊙_2 x))
# A ∈ F_2^{m×n}, B ∈ Z_3^{t×m}, k,x ∈ F_2^n, output ∈ Z_3^t
# Parameters: n = 4λ, m = 2λ, t = ⌈λ/log₂3⌉
###############################################################################

def standard_mto(A, B, k, x):
    """
    Evaluate the Standard Many-to-One wPRF.
    A: m×n matrix over F_2, B: t×m matrix over Z_3, k: n-vector over F_2,
    x: n-vector over F_2.
    Returns t-vector over Z_3.
    """
    s = mat_vec_mod(A, pointwise_mod(k, x, 2), 2)  # m-vector over F_2
    return mat_vec_mod(B, s, 3)                      # t-vector over Z_3


###############################################################################
# Experiment 1: Intermediate-vector distribution
###############################################################################

def experiment_internal_state(lambdas=(6, 8, 10, 12), num_queries=5000, seed=42):
    """
    For fixed random A and key k, generate queries and measure:
    - E[Pr[w_j = 1]] (should be ≈ 1/3)
    - Coordinate std
    - SE
    - Average |correlation| between coordinates
    """
    print("=" * 70)
    print("Experiment 1: Intermediate-vector distribution")
    print("=" * 70)
    rng = np.random.default_rng(seed)

    print(f"{'λ':>3s} {'m':>4s} {'E[Pr[w=1]]':>12s} {'Coord std':>10s} "
          f"{'SE':>8s} {'Avg|corr|':>10s}")
    print("-" * 55)
    rows = []

    for lam in lambdas:
        n = reversed_input_length(lam)
        m = 2 * lam
        t = lam

        A = rng.integers(0, 3, size=(m, n), dtype=np.int8)
        k = sample_reversed_key(n, rng)

        # Collect intermediate vectors w = φ(A ·_3 (k ⊙_3 x)), w ∈ F_2^m
        W = np.zeros((num_queries, m), dtype=np.int8)
        for i in range(num_queries):
            x = sample_ternary_vector(n, rng)
            s = mat_vec_mod(A, pointwise_mod(k, x, 3), 3)
            W[i] = phi(s)

        # Per-coordinate probability of being 1
        coord_means = W.mean(axis=0)  # shape (t,)
        overall_mean = coord_means.mean()
        coord_std = coord_means.std()
        se = 1.0 / np.sqrt(num_queries) * np.sqrt(overall_mean * (1 - overall_mean))

        # Pairwise correlations
        if m > 1:
            corr_matrix = np.corrcoef(W.T)
            # Extract upper triangle (excluding diagonal)
            mask = np.triu(np.ones((m, m), dtype=bool), k=1)
            avg_abs_corr = np.abs(corr_matrix[mask]).mean()
        else:
            avg_abs_corr = 0.0

        print(f"{lam:3d} {m:4d} {overall_mean:12.3f} {coord_std:10.3f} "
              f"{se:8.3f} {avg_abs_corr:10.3f}")
        rows.append({
            "lambda": lam,
            "m": m,
            "mean": float(overall_mean),
            "coord_std": float(coord_std),
            "se": float(se),
            "avg_abs_corr": float(avg_abs_corr),
        })

    print()
    return rows


###############################################################################
# Experiment 2: Bias verification
###############################################################################

def hamming_weight(v):
    return int(np.sum(v != 0))


def minimum_weight_codeword(B):
    """
    Find minimum-weight nonzero codeword of row(B) by exhaustive search.
    B: t×m matrix over F_2. row(B) = {u·B : u ∈ F_2^t}, a [m, t] code.
    Returns (d_min, best_u) where best_u ∈ F_2^t.
    """
    t, m = B.shape
    best_d = m + 1
    best_u = None

    # Enumerate all nonzero u ∈ F_2^t
    for num in range(1, 2**t):
        u = np.array([(num >> i) & 1 for i in range(t)], dtype=np.int8)
        v = u.dot(B.astype(np.int64)) % 2
        d = int(np.sum(v))
        if d > 0 and d < best_d:
            best_d = d
            best_u = u.copy()

    return best_d, best_u


def minimum_weight_codeword_heuristic(B, rng, num_random=50000):
    """
    Heuristic low-weight search in row(B) for larger λ.
    Returns (best_d, best_u).
    """
    t, m = B.shape
    best_d = m + 1
    best_u = None
    B64 = B.astype(np.int64)

    # Single rows.
    for i in range(t):
        u = np.zeros(t, dtype=np.int8)
        u[i] = 1
        d = int(np.sum(B64[i] % 2))
        if 0 < d < best_d:
            best_d = d
            best_u = u

    # Weight-2 combinations.
    for i in range(t):
        for j in range(i + 1, t):
            u = np.zeros(t, dtype=np.int8)
            u[i] = 1
            u[j] = 1
            v = (B64[i] + B64[j]) % 2
            d = int(np.sum(v))
            if 0 < d < best_d:
                best_d = d
                best_u = u

    # Random higher-weight combinations.
    for _ in range(num_random):
        wt = int(rng.integers(1, min(8, t) + 1))
        idx = rng.choice(t, size=wt, replace=False)
        u = np.zeros(t, dtype=np.int8)
        u[idx] = 1
        v = u.astype(np.int64).dot(B64) % 2
        d = int(np.sum(v))
        if 0 < d < best_d:
            best_d = d
            best_u = u.copy()

    if best_u is None:
        raise RuntimeError("Heuristic search failed to find a nonzero codeword.")
    return best_d, best_u


def experiment_bias_verification(configs=None, seed=42):
    """
    For small λ, find optimal u by exhaustive search, measure empirical
    correlation, compare to predicted 3^{-d}.

    The paper table is based on frozen representative instances. Running
    this function with the default seed reproduces the same measurement
    protocol, but not necessarily the exact printed rows.
    """
    if configs is None:
        # (lambda, num_queries)
        configs = [
            (4, 6480),
            (6, 58320),
            (7, 6480),
            (8, 6480),
            (11, 58320),
        ]

    print("=" * 70)
    print("Experiment 2: Bias verification")
    print("=" * 70)

    rng = np.random.default_rng(seed)

    print(f"{'λ':>3s} {'d':>3s} {'ε_pred':>14s} {'|ε_emp|':>14s} "
          f"{'Ratio':>7s} {'M':>8s} {'SE':>8s}")
    print("-" * 65)
    rows = []

    for lam, M in configs:
        n = reversed_input_length(lam)
        m = 2 * lam
        t = lam

        A = rng.integers(0, 3, size=(m, n), dtype=np.int8)
        B = rng.integers(0, 2, size=(t, m), dtype=np.int8)
        k = sample_reversed_key(n, rng)

        # Find minimum-weight codeword
        d_min, best_u = minimum_weight_codeword(B)

        # Predicted bias
        eps_pred = 3.0 ** (-d_min)

        # Measure empirical correlation: E[(-1)^{<u,y>}] where y = F(k,x) ∈ F_2^t
        # Note: <u, y> = <u, Bw> = <uB, w>, correlation = (1/3)^{wt(uB)} = 3^{-d}
        correlation_sum = 0.0
        for _ in range(M):
            x = sample_ternary_vector(n, rng)
            y = reversed_mto(A, B, k, x)
            bit = int(best_u.dot(y.astype(np.int64)) % 2)
            correlation_sum += (-1) ** bit

        eps_emp = abs(correlation_sum / M)
        ratio = eps_emp / eps_pred if eps_pred > 0 else float('inf')
        se = 1.0 / np.sqrt(M)

        print(f"{lam:3d} {d_min:3d} {eps_pred:14.2e} {eps_emp:14.2e} "
              f"{ratio:7.2f} {M:8,d} {se:8.3f}")
        rows.append({
            "lambda": lam,
            "d_min": d_min,
            "eps_pred": float(eps_pred),
            "eps_emp": float(eps_emp),
            "ratio": float(ratio),
            "M": int(M),
            "se": float(se),
        })

    print()
    return rows


###############################################################################
# Experiment 3: End-to-end distinguisher
###############################################################################

def distinguisher_trial(A, B, k, best_u, M, rng, is_real):
    """
    Run one trial of Algorithm 1.
    If is_real: generate y = F(k, x) ∈ F_2^t.
    Else: generate y uniformly random in F_2^t.
    Returns the signed correlation statistic.

    The predicted bias is E[(-1)^<u,y>] = 3^{-d} > 0, so the
    threshold test should be applied to the signed statistic rather than
    its absolute value. Using abs(.) would inflate the random baseline.
    """
    t = B.shape[0]  # B is t×m
    correlation_sum = 0.0
    for _ in range(M):
        if is_real:
            x = sample_ternary_vector(A.shape[1], rng)
            y = reversed_mto(A, B, k, x)
        else:
            y = sample_binary_vector(t, rng)

        bit = int(best_u.dot(y.astype(np.int64)) % 2)
        correlation_sum += (-1) ** bit

    stat = correlation_sum / M
    return stat


def experiment_distinguisher(lam=7, num_trials=200, seed=42):
    """
    Run the small-lambda distinguisher experiment for various M/M_th ratios.

    As in `tab:dist`, the statistic is the signed correlation and
    `M_th = 16 * 9^d`. Exact table rows require a frozen λ=7 instance
    with the manuscript's chosen `d_min`; a fresh run only matches the
    procedure, not the exact row values.
    """
    print("=" * 70)
    print(f"Experiment 3: End-to-end distinguisher (λ = {lam})")
    print("=" * 70)

    rng = np.random.default_rng(seed)

    n = reversed_input_length(lam)
    m = 2 * lam
    t = lam

    A = rng.integers(0, 3, size=(m, n), dtype=np.int8)
    B = rng.integers(0, 2, size=(t, m), dtype=np.int8)
    k = sample_reversed_key(n, rng)

    d_min, best_u = minimum_weight_codeword(B)
    eps_pred = 3.0 ** (-d_min)
    # Match the paper's test: M = 16 * 9^d gives Hoeffding error e^{-2}.
    M_th = int(np.ceil(DISTINGUISHER_M_FACTOR * (3.0 ** (2 * d_min))))
    threshold = eps_pred / 2.0

    print(f"d_min = {d_min}, ε_pred = {eps_pred:.4e}, M_th = {M_th:,d}")
    print()

    ratios = [0.05, 0.10, 0.25, 0.50, 1.00, 2.00]
    print(f"{'M/M_th':>8s} {'M':>8s} {'wPRF acc':>10s} {'Rand acc':>10s} {'Total':>8s}")
    print("-" * 50)
    rows = []

    for ratio in ratios:
        M = max(1, int(M_th * ratio))
        correct_real = 0
        correct_rand = 0

        for trial in range(num_trials):
            # Real (wPRF) trial
            stat = distinguisher_trial(A, B, k, best_u, M, rng, is_real=True)
            if stat > threshold:
                correct_real += 1

            # Random trial
            stat = distinguisher_trial(A, B, k, best_u, M, rng, is_real=False)
            if stat <= threshold:
                correct_rand += 1

        acc_real = correct_real / num_trials
        acc_rand = correct_rand / num_trials
        acc_total = (correct_real + correct_rand) / (2 * num_trials)

        print(f"{ratio:8.2f} {M:8,d} {acc_real:10.3f} {acc_rand:10.3f} {acc_total:8.3f}")
        rows.append({
            "ratio": float(ratio),
            "M": int(M),
            "acc_real": float(acc_real),
            "acc_rand": float(acc_rand),
            "acc_total": float(acc_total),
        })

    print()
    return {
        "lambda": lam,
        "d_min": d_min,
        "eps_pred": float(eps_pred),
        "M_th": int(M_th),
        "threshold": float(threshold),
        "rows": rows,
    }


###############################################################################
# Experiment 4: Minimum-distance scaling
###############################################################################

def minimum_distance_bruteforce(G):
    """
    Compute minimum distance of the code generated by rows of G (over F_2).
    G: k×n generator matrix of a [n, k] code.
    For k <= 20: enumerate all 2^k - 1 nonzero linear combinations.
    For k > 20: enumerate combinations of up to max_wt rows (heuristic).
    """
    k, n = G.shape
    best_d = n + 1

    if k <= 22:
        for num in range(1, 2**k):
            coeffs = np.array([(num >> i) & 1 for i in range(k)], dtype=np.int64)
            cw = coeffs.dot(G.astype(np.int64)) % 2
            d = int(np.sum(cw))
            if 0 < d < best_d:
                best_d = d
    else:
        # Heuristic: enumerate low-weight combinations of rows
        G64 = G.astype(np.int64)
        # Weight 1: individual rows
        for i in range(k):
            d = int(np.sum(G64[i] % 2))
            if 0 < d < best_d:
                best_d = d
        # Weight 2: pairs
        for i in range(k):
            for j in range(i + 1, k):
                cw = (G64[i] + G64[j]) % 2
                d = int(np.sum(cw))
                if 0 < d < best_d:
                    best_d = d
        # Weight 3: triples (if feasible)
        if k <= 500:
            for i in range(k):
                for j in range(i + 1, k):
                    for l in range(j + 1, k):
                        cw = (G64[i] + G64[j] + G64[l]) % 2
                        d = int(np.sum(cw))
                        if 0 < d < best_d:
                            best_d = d
        # Random sampling for higher weights
        rng_local = np.random.default_rng(0)
        for _ in range(100000):
            wt = rng_local.integers(2, min(8, k) + 1)
            idx = rng_local.choice(k, size=wt, replace=False)
            cw = G64[idx].sum(axis=0) % 2
            d = int(np.sum(cw))
            if 0 < d < best_d:
                best_d = d

    return best_d


def experiment_dmin_scaling(lambdas=None, num_codes=100, seed=42):
    """
    Compute d_min of random [2λ, λ] codes, average over num_codes samples.
    """
    if lambdas is None:
        lambdas = [4, 6, 8, 10, 12, 14, 16, 18, 21]

    print("=" * 70)
    print("Experiment 4: Minimum distance scaling")
    print("=" * 70)

    rng = np.random.default_rng(seed)

    # GV bound: H_2(delta_GV) = 1/2.
    delta_gv = 0.11002786443835955
    alpha_rm = 4.0 * delta_gv * np.log2(3.0)

    print(f"{'λ':>3s} {'N':>4s} {'d_min':>7s} {'σ(d)':>6s} {'d/N':>6s} "
          f"{'δ_GV':>6s} {'log2 M':>8s} {'alpha*λ':>8s}")
    print("-" * 55)
    rows = []

    for lam in lambdas:
        N = 2 * lam
        K = lam

        # Skip if enumeration is too large (2^K > ~2^22)
        if K > 22:
            print(f"{lam:3d} {N:4d}   (skipped: enumeration too large)")
            continue

        dmins = []
        for _ in range(num_codes):
            G = rng.integers(0, 2, size=(K, N), dtype=np.int8)
            d = minimum_distance_bruteforce(G)
            dmins.append(d)

        avg_d = np.mean(dmins)
        std_d = np.std(dmins)
        d_over_N = avg_d / N
        log2_M = avg_d * np.log2(3) * 2  # M ≈ 3^{2d} → log2 M ≈ 2d log2(3)
        target = alpha_rm * lam

        print(f"{lam:3d} {N:4d} {avg_d:7.1f} {std_d:6.1f} {d_over_N:6.3f} "
              f"{delta_gv:6.3f} {log2_M:8.1f} {target:8.1f}")
        rows.append({
            "lambda": lam,
            "N": N,
            "avg_d": float(avg_d),
            "std_d": float(std_d),
            "d_over_N": float(d_over_N),
            "delta_gv": float(delta_gv),
            "log2_M": float(log2_M),
            "target": float(target),
        })

    print()
    return rows


###############################################################################
# Experiment 5: Standard-variant collision rates (legacy diagnostic)
###############################################################################

def experiment_collision(lam=5, num_queries=1024, num_keys=50, seed=42):
    """
    Measure output collisions for the Standard Many-to-One variant.
    For pairs (x, x') with x ⊕ x' of odd weight w, the structural component
    has probability 2^{-w}; accidental output collisions can raise the
    observed rate.
    """
    print("=" * 70)
    print(f"Experiment 5: Standard variant collision rates (λ = {lam})")
    print("=" * 70)

    rng = np.random.default_rng(seed)

    # Standard variant parameters: n = 4λ, m = 2λ, t = ⌈λ/log₂3⌉
    n = 4 * lam
    m = 2 * lam
    t = int(np.ceil(lam / np.log2(3)))

    # This legacy diagnostic reports weights 3, 5, 7, and 9. The companion
    # sweep below uses weights 3, 5, and 7 across lambda.
    weights_to_check = [3, 5, 7, 9]

    # Accumulate across keys
    total_pairs = {w: 0 for w in weights_to_check}
    structural_count = {w: 0 for w in weights_to_check}

    for key_idx in range(num_keys):
        # Standard: A ∈ F_2^{m×n}, B ∈ Z_3^{t×m}, k ∈ F_2^n
        A_std = rng.integers(0, 2, size=(m, n), dtype=np.int8)
        B_std = rng.integers(0, 3, size=(t, m), dtype=np.int8)
        k = rng.integers(0, 2, size=n, dtype=np.int8)

        # Generate queries
        xs = []
        ys = []
        for _ in range(num_queries):
            x = sample_binary_vector(n, rng)
            y = standard_mto(A_std, B_std, k, x)
            xs.append(x)
            ys.append(y)

        xs = np.array(xs)
        ys = np.array(ys)

        # Check pairs by Hamming weight of difference
        for i in range(len(xs)):
            for j in range(i + 1, len(xs)):
                diff = (xs[i] ^ xs[j])
                w = int(diff.sum())
                if w in weights_to_check:
                    total_pairs[w] += 1
                    if np.array_equal(ys[i], ys[j]):
                        structural_count[w] += 1

    print(f"{'Weight':>8s} {'Total pairs':>12s} {'Structural':>12s} "
          f"{'P_sig (emp)':>12s} {'P_sig (pred)':>13s} {'Ratio':>7s}")
    print("-" * 70)
    rows = []

    for w in weights_to_check:
        tp = total_pairs[w]
        sc = structural_count[w]
        p_emp = sc / tp if tp > 0 else 0
        p_pred = 2.0 ** (-w)  # predicted structural collision rate
        ratio = p_emp / p_pred if p_pred > 0 else float('inf')

        print(f"{w:8d} {tp:12,d} {sc:12,d} {p_emp:12.3f} {p_pred:13.3f} {ratio:7.2f}")
        rows.append({
            "weight": int(w),
            "total_pairs": int(tp),
            "structural": int(sc),
            "p_emp": float(p_emp),
            "p_pred": float(p_pred),
            "ratio": float(ratio),
        })

    print()
    return {
        "lambda": lam,
        "num_queries": num_queries,
        "num_keys": num_keys,
        "rows": rows,
    }


def sampled_collision_rate(A, B, k, n, weight, num_pairs, rng):
    """Estimate collision probability for random pairs at fixed Hamming weight."""
    collisions = 0
    for _ in range(num_pairs):
        x = sample_binary_vector(n, rng)
        flip = np.zeros(n, dtype=np.int8)
        idx = rng.choice(n, size=weight, replace=False)
        flip[idx] = 1
        xp = x ^ flip
        y = standard_mto(A, B, k, x)
        yp = standard_mto(A, B, k, xp)
        if np.array_equal(y, yp):
            collisions += 1
    return collisions / num_pairs


def experiment_collision_across_lambda(lambdas=None, weights=(3, 5, 7),
                                       num_keys=20, num_pairs=256, seed=42):
    """
    Estimate collision rates across λ by sampling random fixed-weight pairs.
    This legacy diagnostic tracks only weights 3, 5, and 7.
    """
    if lambdas is None:
        lambdas = [5, 8, 12, 16, 24, 32, 48, 64, 96, 128]

    rng = np.random.default_rng(seed)
    results = {w: [] for w in weights}

    for lam in lambdas:
        n = 4 * lam
        m = 2 * lam
        t = int(np.ceil(lam / np.log2(3)))
        for w in weights:
            rates = []
            for _ in range(num_keys):
                A = rng.integers(0, 2, size=(m, n), dtype=np.int8)
                B = rng.integers(0, 3, size=(t, m), dtype=np.int8)
                k = rng.integers(0, 2, size=n, dtype=np.int8)
                rates.append(sampled_collision_rate(A, B, k, n, w, num_pairs, rng))
            results[w].append((lam, float(np.mean(rates))))
    return results


def make_internal_figure(seed=42):
    plt = get_plt()
    data = experiment_internal_state(
        lambdas=(6, 8, 10, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256),
        num_queries=2000,
        seed=seed,
    )
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    xs = [r["lambda"] for r in data]
    ys = [r["mean"] for r in data]
    ax.plot(xs, ys, marker="o", label="Empirical mean")
    ax.axhline(1 / 3, color="black", linestyle="--", label="Prediction $1/3$")
    ax.set_xlabel(r"$\lambda$")
    ax.set_ylabel(r"$\Pr[w{=}1]$")
    ax.set_ylim(0.25, 0.40)
    ax.set_title("Mean of the Intermediate Vector")
    ax.legend()
    save_plot(fig, "fig_internal.pdf")


def make_bias_figure(seed=42, m_cap=100000):
    plt = get_plt()
    rng = np.random.default_rng(seed)
    small_lams = [6, 8, 10, 12, 14, 16, 18, 20, 22]
    large_lams = [32, 48]

    small = []
    for lam in small_lams:
        n = reversed_input_length(lam)
        m = 2 * lam
        t = lam
        A = rng.integers(0, 3, size=(m, n), dtype=np.int8)
        B = rng.integers(0, 2, size=(t, m), dtype=np.int8)
        k = sample_reversed_key(n, rng)
        d_min, best_u = minimum_weight_codeword(B)
        eps_pred = 3.0 ** (-d_min)
        M = min(m_cap, max(10000, int(np.ceil(4 * 9 ** d_min))))
        corr = 0.0
        for _ in range(M):
            x = sample_ternary_vector(n, rng)
            y = reversed_mto(A, B, k, x)
            bit = int(best_u.dot(y.astype(np.int64)) % 2)
            corr += (-1) ** bit
        small.append((lam, eps_pred, abs(corr / M)))

    large = []
    for lam in large_lams:
        n = reversed_input_length(lam)
        m = 2 * lam
        t = lam
        A = rng.integers(0, 3, size=(m, n), dtype=np.int8)
        B = rng.integers(0, 2, size=(t, m), dtype=np.int8)
        k = sample_reversed_key(n, rng)
        d_min, best_u = minimum_weight_codeword_heuristic(B, rng)
        eps_pred = 3.0 ** (-d_min)
        corr = 0.0
        for _ in range(m_cap):
            x = sample_ternary_vector(n, rng)
            y = reversed_mto(A, B, k, x)
            bit = int(best_u.dot(y.astype(np.int64)) % 2)
            corr += (-1) ** bit
        large.append((lam, eps_pred, abs(corr / m_cap)))

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7), sharey=True)
    ax = axes[0]
    ax.plot([x for x, _, _ in small], [y for _, y, _ in small], marker="o", label="pred")
    ax.plot([x for x, _, _ in small], [z for _, _, z in small], marker="s", label="emp")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\lambda$")
    ax.set_ylabel("bias")
    ax.set_title(r"Small $\lambda$ (exact $d_{\min}$)")
    ax.legend()

    ax = axes[1]
    ax.plot([x for x, _, _ in large], [y for _, y, _ in large], marker="o", label=r"pred (heuristic $d$)")
    ax.plot([x for x, _, _ in large], [z for _, _, z in large], marker="s", label="emp (M cap)")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\lambda$")
    ax.set_title(r"Large $\lambda$ (heuristic $d$)")
    ax.legend()
    save_plot(fig, "fig_bias_twopanel.pdf")


def make_bias_single_figure(seed=42):
    """Generate the manuscript single-panel bias figure from actual experiment data."""
    plt = get_plt()
    data = experiment_bias_verification(seed=seed)
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    xs = [r["lambda"] for r in data]
    pred = [r["eps_pred"] for r in data]
    emp = [r["eps_emp"] for r in data]
    ax.plot(xs, pred, marker="o", label="pred")
    ax.plot(xs, emp, marker="s", label="emp")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\lambda$")
    ax.set_ylabel("bias")
    ax.set_title("Bias Verification")
    ax.legend()
    save_plot(fig, "fig_bias_single.pdf")


def make_distinguisher_figure(seed=42, num_trials=40, m_cap=5000):
    plt = get_plt()
    rng = np.random.default_rng(seed)
    small_lams = [6, 8, 10, 12, 16, 18, 20, 22]
    large_lams = [32, 48]
    ratios = [0.1, 0.25, 0.5, 1.0]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7), sharey=True)

    for lam in small_lams:
        n = reversed_input_length(lam)
        m = 2 * lam
        t = lam
        A = rng.integers(0, 3, size=(m, n), dtype=np.int8)
        B = rng.integers(0, 2, size=(t, m), dtype=np.int8)
        k = sample_reversed_key(n, rng)
        d_min, best_u = minimum_weight_codeword(B)
        eps_pred = 3.0 ** (-d_min)
        M_th = int(np.ceil(DISTINGUISHER_M_FACTOR * (3.0 ** (2 * d_min))))
        threshold = eps_pred / 2.0
        ys = []
        for ratio in ratios:
            M = max(1, int(M_th * ratio))
            correct = 0
            for _ in range(num_trials):
                stat = distinguisher_trial(A, B, k, best_u, M, rng, is_real=True)
                correct += int(stat > threshold)
                stat = distinguisher_trial(A, B, k, best_u, M, rng, is_real=False)
                correct += int(stat <= threshold)
            ys.append(correct / (2 * num_trials))
        axes[0].plot(ratios, ys, marker="o", label=fr"$\lambda={lam}$")

    axes[0].set_xlabel(r"$M/M_{\mathrm{th}}$ (requested)")
    axes[0].set_ylabel("total accuracy")
    axes[0].set_title(r"Small $\lambda$ (exact $d_{\min}$)")
    axes[0].legend(ncol=2, fontsize=8)

    for lam in large_lams:
        n = reversed_input_length(lam)
        m = 2 * lam
        t = lam
        A = rng.integers(0, 3, size=(m, n), dtype=np.int8)
        B = rng.integers(0, 2, size=(t, m), dtype=np.int8)
        k = sample_reversed_key(n, rng)
        d_min, best_u = minimum_weight_codeword_heuristic(B, rng)
        eps_pred = 3.0 ** (-d_min)
        M_th = int(np.ceil(DISTINGUISHER_M_FACTOR * (3.0 ** (2 * d_min))))
        M = min(m_cap, M_th)
        threshold = eps_pred / 2.0
        correct = 0
        for _ in range(num_trials):
            stat = distinguisher_trial(A, B, k, best_u, M, rng, is_real=True)
            correct += int(stat > threshold)
            stat = distinguisher_trial(A, B, k, best_u, M, rng, is_real=False)
            correct += int(stat <= threshold)
        axes[1].scatter([M / M_th], [correct / (2 * num_trials)], label=fr"$\lambda={lam}$", s=60)

    axes[1].set_xscale("log")
    axes[1].set_xlabel(r"$M/M_{\mathrm{th}}$ (actual)")
    axes[1].set_title(r"Large $\lambda$ (heuristic $d$)")
    axes[1].legend()
    save_plot(fig, "fig_distinguisher_twopanel.pdf")


def make_distinguisher_single_figure(seed=42, lam=7, num_trials=200):
    """Generate the manuscript single-panel distinguisher figure from actual experiment data."""
    plt = get_plt()
    result = experiment_distinguisher(lam=lam, num_trials=num_trials, seed=seed)
    rows = result["rows"]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    xs = [r["ratio"] for r in rows]
    ys = [r["acc_total"] for r in rows]
    ax.plot(xs, ys, marker="o")
    ax.set_xlabel(r"$M/M_{\mathrm{th}}$")
    ax.set_ylabel("total accuracy")
    ax.set_ylim(0.65, 1.01)
    ax.set_title(r"End-to-End Distinguisher ($\lambda=7$)")
    save_plot(fig, "fig_distinguisher_single.pdf")


def make_dmin_figure(seed=42):
    plt = get_plt()
    data = experiment_dmin_scaling(seed=seed)
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    xs = [r["lambda"] for r in data]
    ys = [r["d_over_N"] for r in data]
    yerr = [r["std_d"] / r["N"] for r in data]
    ax.errorbar(xs, ys, yerr=yerr, fmt="o", label=r"empirical $d_{\min}/N$")
    ax.axhline(0.110, color="gray", linestyle="--", label=r"GV delta $(R=1/2)$")
    ax.set_xlabel("lambda")
    ax.set_ylabel(r"$d_{\min}/N$")
    ax.set_title("Minimum Distance Scaling (Exp 4)")
    ax.legend()
    save_plot(fig, "fig_dmin.pdf")


def make_collision_figure(seed=42):
    plt = get_plt()
    data = experiment_collision_across_lambda(seed=seed)
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    colors = {3: "tab:blue", 5: "tab:orange", 7: "tab:green"}
    for w, series in data.items():
        xs = [x for x, _ in series]
        ys = [y for _, y in series]
        ax.plot(xs, ys, marker="o", color=colors[w], label=fr"$w={w}$ (emp)")
        ax.axhline(2.0 ** (-w), color=colors[w], linestyle="--", alpha=0.35)
    ax.set_yscale("log")
    ax.set_xlabel("lambda")
    ax.set_ylabel("collision rate")
    ax.set_title("Structural Collision Rates (Exp 5)")
    ax.legend()
    save_plot(fig, "fig_collision.pdf")


###############################################################################
# Main
###############################################################################

def main():
    if len(sys.argv) > 1:
        exp = sys.argv[1].lower()
    else:
        exp = "all"

    if exp in ("all", "internal"):
        experiment_internal_state()
    if exp in ("all", "bias"):
        experiment_bias_verification()
    if exp in ("all", "distinguisher"):
        experiment_distinguisher()
    if exp in ("all", "dmin"):
        experiment_dmin_scaling()
    if exp in ("all", "collision"):
        experiment_collision()
    if exp in ("all-figures", "figures"):
        make_internal_figure()
        make_bias_figure()
        make_bias_single_figure()
        make_distinguisher_figure()
        make_distinguisher_single_figure()
        make_dmin_figure()
        make_collision_figure()


if __name__ == "__main__":
    main()
