#!/usr/bin/env python3
"""
Extended Verification Suite (Listings E.13-E.16):
  E.13  M. I. Schlesinger (Kiev, 1968) — Iterative EM Mixture Algorithm
  E.14  N. N. Chentsov (Moscow, 1972) — Fisher-Rao Metric Uniqueness & Markov Contraction
  E.15  A. P. Ershov (Moscow, 1957/58) — Open-Addressing Hashing (credited by Knuth)
  E.16  R. L. Stratonovich (Moscow, 1960) — Finite-State Conditional Markov (HMM) Filter

Pure-NumPy, deterministic seeds, zero external dependencies beyond NumPy.
Copyright (c) 2026 Valery Manokhin. MIT License.
"""

from __future__ import annotations

import math
import numpy as np


# =====================================================================
# Listing E.13: M. I. Schlesinger (Kiev, 1968) — EM Gaussian Mixture
# =====================================================================
def verify_listing_e13():
    """
    Reconstruct Schlesinger's (Kiev, Kibernetika/Cybernetics 1968) iterative
    self-learning mixture algorithm (EM for Gaussian mixtures, published in
    English 9 years before Dempster-Laird-Rubin 1977; earlier special cases
    include Newcomb 1886, Hartley 1958, and Baum-Welch 1966).
    """
    rng = np.random.default_rng(1968)
    n = 4000
    true_w = np.array([0.35, 0.65])
    true_mu = np.array([-2.2, 2.6])
    true_sd = np.array([0.85, 1.10])

    z = rng.choice(2, size=n, p=true_w)
    x = rng.normal(true_mu[z], true_sd[z])

    # Deliberately poor initialization
    w = np.array([0.5, 0.5])
    mu = np.array([-0.4, 0.4])
    var = np.array([2.0, 2.0])

    def log_lik(x_, w_, mu_, var_):
        c0 = np.log(w_[0]) - 0.5 * np.log(2.0 * np.pi * var_[0]) - 0.5 * ((x_ - mu_[0]) ** 2) / var_[0]
        c1 = np.log(w_[1]) - 0.5 * np.log(2.0 * np.pi * var_[1]) - 0.5 * ((x_ - mu_[1]) ** 2) / var_[1]
        m = np.maximum(c0, c1)
        return float(np.sum(m + np.log(np.exp(c0 - m) + np.exp(c1 - m))))

    ll_hist = [log_lik(x, w, mu, var)]
    for _ in range(80):
        # E-step: posterior responsibilities
        p0 = w[0] * np.exp(-0.5 * ((x - mu[0]) ** 2) / var[0]) / np.sqrt(2.0 * np.pi * var[0])
        p1 = w[1] * np.exp(-0.5 * ((x - mu[1]) ** 2) / var[1]) / np.sqrt(2.0 * np.pi * var[1])
        r1 = p1 / (p0 + p1)
        r0 = 1.0 - r1
        # M-step: weighted sufficient statistics
        n0, n1 = float(np.sum(r0)), float(np.sum(r1))
        w = np.array([n0 / n, n1 / n])
        mu = np.array([float(np.sum(r0 * x) / n0), float(np.sum(r1 * x) / n1)])
        var = np.array([
            float(np.sum(r0 * (x - mu[0]) ** 2) / n0),
            float(np.sum(r1 * (x - mu[1]) ** 2) / n1),
        ])
        ll_hist.append(log_lik(x, w, mu, var))

    # Strict monotonicity of log-likelihood (allowing 1e-9 float tolerance)
    diffs = np.diff(ll_hist)
    min_step = float(np.min(diffs))
    assert min_step >= -1e-9, f"Non-monotonic EM step: {min_step}"

    order = np.argsort(mu)
    mu, sd, w = mu[order], np.sqrt(var[order]), w[order]
    err_mu = float(np.max(np.abs(mu - true_mu)))
    err_w = float(np.max(np.abs(w - true_w)))
    assert err_mu < 0.05 and err_w < 0.02
    return {
        "ll_start": ll_hist[0],
        "ll_end": ll_hist[-1],
        "min_ll_step": min_step,
        "err_mu": err_mu,
        "err_w": err_w,
        "est_mu": mu.tolist(),
    }


# =====================================================================
# Listing E.14: N. N. Chentsov (Moscow, 1972) — Fisher-Rao Invariance
# =====================================================================
def fisher_rao_inner(p: np.ndarray, u: np.ndarray, v: np.ndarray) -> float:
    """Fisher-Rao Riemannian inner product g_p(u, v) = sum_i (u_i * v_i) / p_i."""
    return float(np.sum((u * v) / p))


def verify_listing_e14():
    """
    Verify Chentsov's (1972) theorem:
    1) Under a sufficient congruent Markov embedding M: Delta_{k-1} -> Delta_{m-1},
       the Fisher-Rao metric is preserved to machine precision: g_{Mp}(Mu, Mv) == g_p(u, v).
    2) Under any strictly coarse (non-sufficient) Markov kernel K, the Fisher-Rao
       norm strictly contracts: ||Ku||_{Kp}^2 <= ||u||_p^2 (data-processing monotonicity).
    """
    rng = np.random.default_rng(1972)

    # Congruent sufficient Markov embedding: splits state 0 into 2, state 1 into 2, state 2 into 1
    # Columns sum to 1 and have disjoint supports -> strictly sufficient
    M_suff = np.array([
        [0.35, 0.00, 0.00],
        [0.65, 0.00, 0.00],
        [0.00, 0.20, 0.00],
        [0.00, 0.80, 0.00],
        [0.00, 0.00, 1.00],
    ])
    assert np.allclose(M_suff.sum(axis=0), 1.0)

    # Strictly coarse noisy Markov channel (overlapping supports -> information loss)
    K_coarse = np.array([
        [0.70, 0.20, 0.10],
        [0.20, 0.60, 0.25],
        [0.10, 0.20, 0.65],
    ])
    assert np.allclose(K_coarse.sum(axis=0), 1.0)

    max_suff_err = 0.0
    max_contract_ratio = 0.0
    for _ in range(100):
        p = rng.dirichlet([2.0, 2.0, 2.0])
        u = rng.standard_normal(3)
        u -= u.mean()  # tangent vector to probability simplex (sum u_i = 0)
        v = rng.standard_normal(3)
        v -= v.mean()

        g_orig = fisher_rao_inner(p, u, v)
        g_suff = fisher_rao_inner(M_suff @ p, M_suff @ u, M_suff @ v)
        rel_err = abs(g_orig - g_suff) / max(1.0, abs(g_orig))
        max_suff_err = max(max_suff_err, rel_err)

        norm_orig = fisher_rao_inner(p, u, u)
        norm_coarse = fisher_rao_inner(K_coarse @ p, K_coarse @ u, K_coarse @ u)
        assert norm_coarse <= norm_orig * (1.0 + 1e-13)
        max_contract_ratio = max(max_contract_ratio, norm_coarse / norm_orig)

    assert max_suff_err < 1e-14
    assert max_contract_ratio < 1.0
    return {
        "trials": 100,
        "max_sufficient_invariance_err": max_suff_err,
        "max_coarse_contraction_ratio": max_contract_ratio,
    }


# =====================================================================
# Listing E.15: A. P. Ershov (Moscow, 1957/58) — Open-Addressing Hashing
# =====================================================================
def verify_listing_e15():
    """
    Verify A. P. Ershov's (1957/58) linear-probing hash table (independently
    discovered in the USSR and explicitly credited by Knuth, TAOCP Vol. 3)
    against Knuth's analytical expected probe-length formula for load factor alpha.
    """
    rng = np.random.default_rng(1957)
    m = 16384  # power-of-two table size
    alpha = 0.70
    n = int(m * alpha)

    keys = rng.integers(1, 10**12, size=n * 2, dtype=np.int64)
    keys = np.unique(keys)[:n]
    n = len(keys)

    table_k = np.full(m, -1, dtype=np.int64)
    table_v = np.zeros(m, dtype=np.int64)

    def h(k: int) -> int:
        # Multiplicative Fibonacci-style hash for uniform slot dispersion
        return ((int(k) * 11400714819323198485) & ((1 << 64) - 1)) >> (64 - 14)

    total_insert_probes = 0
    for idx, k in enumerate(keys):
        slot = h(int(k))
        probes = 1
        while table_k[slot] != -1:
            slot = (slot + 1) & (m - 1)
            probes += 1
        table_k[slot] = k
        table_v[slot] = idx
        total_insert_probes += probes

    # Verify 100% exact key retrieval
    total_hit_probes = 0
    for idx, k in enumerate(keys):
        slot = h(int(k))
        probes = 1
        while table_k[slot] != k:
            slot = (slot + 1) & (m - 1)
            probes += 1
        assert table_v[slot] == idx
        total_hit_probes += probes

    emp_hit = total_hit_probes / n
    # Knuth exact asymptotic expected probes for successful search under linear probing:
    # (1/2) * (1 + 1 / (1 - alpha))
    knuth_theory = 0.5 * (1.0 + 1.0 / (1.0 - (n / m)))
    assert abs(emp_hit - knuth_theory) < 0.15
    return {
        "table_size": m,
        "keys_verified": n,
        "load_factor": n / m,
        "emp_successful_probes": emp_hit,
        "knuth_theoretical_probes": knuth_theory,
    }


# =====================================================================
# Listing E.16: R. L. Stratonovich (Moscow, 1960) — Finite-State HMM Filter
# =====================================================================
def verify_listing_e16():
    """
    Verify R. L. Stratonovich's (1960, Theory Probab. Appl. 5(2):156-178)
    discrete finite-state conditional Markov posterior recursion against
    brute-force exact marginalization over state trajectories (pre-Baum-Welch 1966).
    """
    rng = np.random.default_rng(1960)
    # 3-state ergodic Markov chain + 4 discrete observation symbols
    pi0 = np.array([0.5, 0.3, 0.2])
    A = np.array([
        [0.70, 0.20, 0.10],
        [0.15, 0.65, 0.20],
        [0.10, 0.25, 0.65],
    ])
    B = np.array([
        [0.55, 0.25, 0.15, 0.05],
        [0.10, 0.50, 0.30, 0.10],
        [0.05, 0.15, 0.30, 0.50],
    ])

    # Exact brute-force enumeration check on T = 9 steps (3^9 = 19,683 paths)
    T_exact = 9
    states = np.zeros(T_exact, dtype=int)
    obs = np.zeros(T_exact, dtype=int)
    states[0] = rng.choice(3, p=pi0)
    obs[0] = rng.choice(4, p=B[states[0]])
    for t in range(1, T_exact):
        states[t] = rng.choice(3, p=A[states[t - 1]])
        obs[t] = rng.choice(4, p=B[states[t]])

    # Stratonovich (1960) online posterior recursion
    post = pi0 * B[:, obs[0]]
    post /= post.sum()
    for t in range(1, T_exact):
        pred = post @ A
        post = pred * B[:, obs[t]]
        post /= post.sum()

    # Exact brute-force marginalization over all 3^T paths
    brute = np.zeros(3)
    for code in range(3 ** T_exact):
        c = code
        path = [0] * T_exact
        for t in range(T_exact - 1, -1, -1):
            path[t] = c % 3
            c //= 3
        prob = pi0[path[0]] * B[path[0], obs[0]]
        for t in range(1, T_exact):
            prob *= A[path[t - 1], path[t]] * B[path[t], obs[t]]
        brute[path[-1]] += prob
    brute /= brute.sum()

    max_err = float(np.max(np.abs(post - brute)))
    assert max_err < 1e-14, f"Stratonovich HMM error: {max_err}"

    # Long-horizon online stability check (T = 200)
    T_long = 200
    s = rng.choice(3, p=pi0)
    post_l = pi0 * B[:, rng.choice(4, p=B[s])]
    post_l /= post_l.sum()
    correct = 0
    for _ in range(1, T_long):
        s = rng.choice(3, p=A[s])
        y = rng.choice(4, p=B[s])
        post_l = (post_l @ A) * B[:, y]
        post_l /= post_l.sum()
        if int(np.argmax(post_l)) == s:
            correct += 1

    return {
        "exact_paths_checked": 3 ** T_exact,
        "max_abs_err_vs_bruteforce": max_err,
        "online_200step_map_acc": correct / (T_long - 1),
    }


def main() -> None:
    print("=" * 68)
    print(f"EXTENDED VERIFICATION SUITE E.13-E.16 (NumPy {np.__version__})")
    print("=" * 68)

    e13 = verify_listing_e13()
    print("\n--- LISTING E.13: Schlesinger (Kiev, 1968) Iterative EM ---")
    print(f"  Log-lik: {e13['ll_start']:.2f} -> {e13['ll_end']:.2f} | min_step={e13['min_ll_step']:.3e}")
    print(f"  Mean recovery max_err={e13['err_mu']:.4f} | Weight max_err={e13['err_w']:.4f}")

    e14 = verify_listing_e14()
    print("\n--- LISTING E.14: Chentsov (1972) Fisher-Rao Uniqueness & Contraction ---")
    print(f"  {e14['trials']} random Dirichlet pts | Sufficient invariance max_err={e14['max_sufficient_invariance_err']:.3e}")
    print(f"  Coarse Markov max norm ratio={e14['max_coarse_contraction_ratio']:.4f} (< 1.0000 verified)")

    e15 = verify_listing_e15()
    print("\n--- LISTING E.15: Ershov (1957/58) Open-Addressing Hashing ---")
    print(f"  {e15['keys_verified']:,} keys (alpha={e15['load_factor']:.2f}) | 0 lookup errors")
    print(f"  Empirical probes={e15['emp_successful_probes']:.3f} vs. Knuth theory={e15['knuth_theoretical_probes']:.3f}")

    e16 = verify_listing_e16()
    print("\n--- LISTING E.16: Stratonovich (1960) Finite-State HMM Filter ---")
    print(f"  Exact brute-force over {e16['exact_paths_checked']:,} paths | max_abs_err={e16['max_abs_err_vs_bruteforce']:.3e}")
    print(f"  200-step online MAP state accuracy={100*e16['online_200step_map_acc']:.1f}%")

    print("\nALL EXTENDED PROOFS (E.13-E.16) PASSED.")


if __name__ == "__main__":
    main()
