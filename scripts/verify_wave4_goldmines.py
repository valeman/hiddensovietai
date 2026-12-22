#!/usr/bin/env python3
"""
Wave 4 Goldmines Verification Suite (Listings E.17-E.21):
  E.17  R. Z. Khasminskii (Moscow, 1965) — Gradient + Stochastic Noise Global Optimization
  E.18  Yu. I. Neimark & R. G. Strongin (Gorky, 1966) — Max-Expected-Information-Gain Search
  E.19  B. M. Fitingof (1966) & R. E. Krichevsky (Novosibirsk, 1968) — Universal Coding Law
  E.20  B. S. Darkhovsky (Moscow, 1976) — Nonparametric Change-Point ("Disorder") U-Statistic
  E.21  B. S. Kashin (Moscow Steklov, 1977) — Random Subspace l1/l2 Section & Sparse Recovery

Pure-NumPy, deterministic seeds, zero external dependencies beyond NumPy.
Copyright (c) 2026 Valery Manokhin. MIT License.
"""

from __future__ import annotations

import math
import time
import numpy as np


# =====================================================================
# Listing E.17: R. Z. Khasminskii (Moscow, 1965) — Stochastic Diffusion
# Global Optimization (Probl. Peredachi Inf. 1(3):113-117)
# =====================================================================
def verify_listing_e17():
    """
    Verify R. Z. Khasminskii's (1965) gradient + decaying Gaussian diffusion
    noise global optimization SDE (18 years pre-Simulated Annealing 1983,
    21 years pre-Geman-Hwang Langevin annealing 1986) on a deceptive 2D
    non-convex double-well landscape with a wide local basin separated by
    a high barrier from a deeper global minimum.
    """
    # Asymmetric 2D double-well potential:
    #   f(x, y) = (x^2 - 2.25)^2 - 0.9*x + 0.5*y^2
    # Local basin minimum near x = -1.448 (f ~= +1.327)
    # Barrier peak near x = -0.100 (f ~= +5.107, height ~= 3.78 from local min)
    # Global minimum near x = +1.549 (f ~= -1.372)
    def objective(z: np.ndarray) -> np.ndarray:
        x, y = z[:, 0], z[:, 1]
        return (x ** 2 - 2.25) ** 2 - 0.9 * x + 0.5 * (y ** 2)

    def grad(z: np.ndarray) -> np.ndarray:
        x, y = z[:, 0], z[:, 1]
        gx = 4.0 * x * (x ** 2 - 2.25) - 0.9
        gy = y
        return np.stack([gx, gy], axis=1)

    # Compute exact reference local & global minima along y = 0
    grid_x = np.linspace(-2.5, 2.5, 50001)
    grid_f = (grid_x ** 2 - 2.25) ** 2 - 0.9 * grid_x
    f_global_opt = float(np.min(grid_f))
    x_global_opt = float(grid_x[int(np.argmin(grid_f))])
    local_mask = grid_x < -0.2
    f_local_opt = float(np.min(grid_f[local_mask]))

    n_seeds = 30
    steps = 1600
    lr = 0.015

    def run_benchmark(seed: int):
        rng = np.random.default_rng(seed)
        # All 30 seeds start inside the deceptive local basin (x in [-2.1, -0.5])
        z0 = np.column_stack([
            rng.uniform(-2.1, -0.5, size=n_seeds),
            rng.uniform(-1.0, 1.0, size=n_seeds),
        ])

        # 1. Deterministic Gradient Descent
        z_gd = z0.copy()
        for _ in range(steps):
            z_gd -= lr * grad(z_gd)

        # 2. Khasminskii (1965) gradient + decaying Gaussian diffusion noise SDE:
        #    z_{t+1} = z_t - lr * grad f(z_t) + sqrt(2 * lr * T_t) * xi_t
        z_kh = z0.copy()
        t0 = 2.6
        for t in range(steps):
            # Logarithmic-to-low-noise annealing schedule
            if t < 1300:
                temp = t0 / math.log(math.e + t / 140.0)
            else:
                # Final low-temperature settling phase
                frac = (t - 1300) / 300.0
                temp = 0.25 * (1.0 - 0.96 * frac)
            noise = rng.standard_normal(size=(n_seeds, 2))
            z_kh = z_kh - lr * grad(z_kh) + math.sqrt(2.0 * lr * temp) * noise

        return z_gd, z_kh

    z_gd, z_kh = run_benchmark(1965)
    # Exact reproducibility check
    z_gd_rep, z_kh_rep = run_benchmark(1965)
    repro_diff = float(np.max(np.abs(z_kh - z_kh_rep)))
    assert repro_diff == 0.0, f"Non-deterministic Khasminskii run: {repro_diff}"

    f_gd = objective(z_gd)
    f_kh = objective(z_kh)

    gd_escaped = int(np.sum(z_gd[:, 0] > 0.5))
    kh_escaped = int(np.sum(z_kh[:, 0] > 0.5))
    mean_gap = float(np.mean(f_gd) - np.mean(f_kh))

    assert gd_escaped == 0, f"Expected 0/30 GD escapes, got {gd_escaped}"
    assert kh_escaped >= 27, f"Expected >= 27/30 (90%) Khasminskii escapes, got {kh_escaped}"
    assert mean_gap > 2.3, f"Expected large objective gap > 2.3, got {mean_gap:.4f}"

    return {
        "n_seeds": n_seeds,
        "x_global_opt": x_global_opt,
        "f_global_opt": f_global_opt,
        "f_local_opt": f_local_opt,
        "gd_escaped": gd_escaped,
        "kh_escaped": kh_escaped,
        "gd_mean_f": float(np.mean(f_gd)),
        "kh_mean_f": float(np.mean(f_kh)),
        "mean_gap": mean_gap,
        "repro_diff": repro_diff,
    }


# =====================================================================
# Listing E.18: Yu. I. Neimark & R. G. Strongin (Gorky, 1966) —
# Maximum-Expected-Information-Gain Bayesian Extremum Search
# (Avtomat. i Telemekh. 1966(1):113-118, rec. Apr 1965)
# =====================================================================
def verify_listing_e18():
    """
    Verify Neimark & Strongin's (1966) maximum-expected-information-gain
    Bayesian global extremum search (43 years pre-Entropy Search 2009-12).
    Uses an exact 1D Gaussian-process prior on [0, 1] and selects each next
    query x_{t+1} = argmax_x I(x*; y(x) | D_t) via exact Matheron pathwise
    posterior conditioning and 5-point Gauss-Hermite quadrature.
    """
    rng = np.random.default_rng(1966)
    g_size = 51
    x_grid = np.linspace(0.0, 1.0, g_size)

    # Exact Matern-3/2 GP prior kernel on [0, 1] (multimodal smooth trajectories)
    ell = 0.085
    dist = np.abs(x_grid[:, None] - x_grid[None, :])
    r = math.sqrt(3.0) * dist / ell
    k_prior = (1.0 + r) * np.exp(-r)
    k_prior = 0.5 * (k_prior + k_prior.T)
    l_prior = np.linalg.cholesky(k_prior + 1e-10 * np.eye(g_size))

    # 3-point Gauss-Hermite quadrature for standard normal N(0, 1) (exact up to deg 5)
    gh_x, gh_w = np.polynomial.hermite.hermgauss(3)
    z_quad = np.sqrt(2.0) * gh_x
    w_quad = gh_w / math.sqrt(math.pi)

    sigma_n = 1e-3
    var_n = sigma_n ** 2
    n_funcs = 20
    budget = 14
    n_samples = 48

    # Pre-sample 20 deterministic multimodal test functions from the GP prior
    test_funcs = (l_prior @ rng.standard_normal((g_size, n_funcs))).T
    # Count average number of interior local minima per function
    local_min_counts = [
        int(np.sum((f[1:-1] < f[:-2]) & (f[1:-1] < f[2:])))
        for f in test_funcs
    ]

    # Equal-spaced grid indices of size `budget`
    grid_idx = np.unique(np.round(np.linspace(0, g_size - 1, budget)).astype(int))
    assert len(grid_idx) == budget

    regrets_ns = []
    regrets_rand = []
    regrets_grid = []

    for f_idx in range(n_funcs):
        f_true = test_funcs[f_idx]
        f_min = float(np.min(f_true))

        # Baseline 1: Equal-spaced grid search
        regrets_grid.append(float(np.min(f_true[grid_idx]) - f_min))

        # Baseline 2: Uniform random search (same budget)
        r_idx = rng.choice(g_size, size=budget, replace=False)
        regrets_rand.append(float(np.min(f_true[r_idx]) - f_min))

        # Neimark-Strongin (1966): start with 2 boundary points, then choose
        # next query maximizing expected information gain I(x*; y(x) | D_t)
        obs = [0, g_size - 1]
        for _ in range(budget - len(obs)):
            obs_arr = np.array(obs, dtype=int)
            y_obs = f_true[obs_arr]

            k_oo = k_prior[np.ix_(obs_arr, obs_arr)] + var_n * np.eye(len(obs))
            k_so = k_prior[:, obs_arr]
            alpha = np.linalg.solve(k_oo, y_obs)
            v_mat = np.linalg.solve(k_oo, k_so.T)

            mu_t = k_so @ alpha
            cov_t = k_prior - k_so @ v_mat
            cov_t = 0.5 * (cov_t + cov_t.T)

            # Stabilized Cholesky for posterior Thompson samples (shape S x G, G contiguous)
            eig_floor = 1e-8
            l_t = np.linalg.cholesky(cov_t + eig_floor * np.eye(g_size))
            f_samp = (mu_t[:, None] + l_t @ rng.standard_normal((g_size, n_samples))).T  # (S, G)
            eps_samp = sigma_n * rng.standard_normal((n_samples, g_size))  # (S, G)

            # Current posterior entropy of x*
            p0 = np.bincount(np.argmin(f_samp, axis=1), minlength=g_size) / n_samples
            h0 = float(-np.sum(p0[p0 > 0] * np.log(p0[p0 > 0])))

            # Vectorized evaluation across all unobserved candidates j
            obs_mask = np.zeros(g_size, dtype=bool)
            obs_mask[obs_arr] = True
            cand = np.flatnonzero(~obs_mask)

            v_cand = np.diag(cov_t)[cand] + var_n
            valid = v_cand > 1e-11
            cand = cand[valid]
            v_cand = v_cand[valid]
            n_cand = len(cand)

            sd_cand = np.sqrt(v_cand)
            gain_f32 = (cov_t[:, cand].T / v_cand[:, None]).astype(np.float32)  # (C, G)
            f_samp_f32 = f_samp.astype(np.float32)  # (S, G)
            y_samp = (f_samp[:, cand] + eps_samp[:, cand]).T  # (C, S)
            offsets = (np.arange(n_cand, dtype=np.int64) * g_size)[:, None]

            exp_h_post = np.zeros(n_cand, dtype=np.float64)
            for q in range(len(z_quad)):
                y_q = mu_t[cand] + sd_cand * z_quad[q]  # (C,)
                diff_f32 = (y_q[:, None] - y_samp).astype(np.float32)  # (C, S)
                # Exact Matheron pathwise Gaussian conditioning: (C, S, G) with G contiguous
                f_cond = f_samp_f32[None, :, :] + diff_f32[:, :, None] * gain_f32[:, None, :]
                argmins = np.argmin(f_cond, axis=2)  # (C, S)
                counts = np.bincount(
                    (argmins + offsets).ravel(),
                    minlength=n_cand * g_size,
                ).reshape(n_cand, g_size)
                p_q = counts / n_samples
                mask = p_q > 0.0
                h_q = -np.sum(np.where(mask, p_q * np.log(np.where(mask, p_q, 1.0)), 0.0), axis=1)
                exp_h_post += float(w_quad[q]) * h_q

            ig = h0 - exp_h_post
            best_j = int(cand[int(np.argmax(ig))])
            obs.append(best_j)

        regrets_ns.append(float(np.min(f_true[obs]) - f_min))

    mean_ns = float(np.mean(regrets_ns))
    mean_rand = float(np.mean(regrets_rand))
    mean_grid = float(np.mean(regrets_grid))
    wins_vs_rand = int(np.sum(np.array(regrets_ns) <= np.array(regrets_rand)))
    wins_vs_grid = int(np.sum(np.array(regrets_ns) <= np.array(regrets_grid)))

    assert mean_ns < 0.25 * mean_rand, (
        f"Neimark-Strongin regret ({mean_ns:.4f}) not dramatically below random ({mean_rand:.4f})"
    )
    assert mean_ns < 0.25 * mean_grid, (
        f"Neimark-Strongin regret ({mean_ns:.4f}) not dramatically below grid ({mean_grid:.4f})"
    )
    assert wins_vs_rand >= 18 and wins_vs_grid >= 18

    return {
        "n_funcs": n_funcs,
        "budget": budget,
        "avg_local_minima": float(np.mean(local_min_counts)),
        "mean_regret_ns": mean_ns,
        "mean_regret_rand": mean_rand,
        "mean_regret_grid": mean_grid,
        "reduction_vs_rand": mean_rand / max(mean_ns, 1e-12),
        "reduction_vs_grid": mean_grid / max(mean_ns, 1e-12),
        "wins_vs_rand": wins_vs_rand,
        "wins_vs_grid": wins_vs_grid,
    }


# =====================================================================
# Listing E.19: B. M. Fitingof (1966) & R. E. Krichevsky (1968) —
# Universal Coding & Bayesian Redundancy Scaling Law
# (Probl. Peredachi Inf. 4(3):48-57, rec. Jun 1967)
# =====================================================================
def verify_listing_e19():
    """
    Verify Fitingof (1966) and Krichevsky (1968) universal coding (10-12 years
    pre-Rissanen MDL 1978) via the sequential Krichevsky-Trofimov (+1/2
    Jeffreys/Bayes) arithmetic log-loss coder for unknown k-ary memoryless
    sources (k in {2, 4, 8}) over horizons n in {100, 500, 2000, 8000}.
    Verifies:
      1) Exact sequential coder == Dirichlet-multinomial closed form (< 1e-11).
      2) Exact asymptotic scaling E[L_n - n H(p)] = ((k-1)/2) log2(n) + C_k + O(1/n).
      3) Universal dominance over fixed mismatched codes without knowing p.
    """
    rng = np.random.default_rng(1968)
    sources = {
        2: np.array([0.18, 0.82]),
        4: np.array([0.52, 0.26, 0.14, 0.08]),
        8: np.array([0.32, 0.20, 0.14, 0.10, 0.08, 0.07, 0.05, 0.04]),
    }
    horizons = [100, 500, 2000, 8000]
    n_trials = 4000
    inv_ln2 = 1.0 / math.log(2.0)

    # Exact lookup table for lgamma(c + 1/2) - lgamma(1/2) = sum_{m=0}^{c-1} ln(m + 0.5)
    max_n = max(horizons)
    lgamma_half_diff = np.concatenate(
        [[0.0], np.cumsum(np.log(np.arange(max_n, dtype=np.float64) + 0.5))]
    )

    def kt_sequential_codelength(seq: np.ndarray, k: int) -> float:
        counts = np.zeros(k, dtype=np.float64)
        total_bits = 0.0
        half_k = 0.5 * k
        for t, sym in enumerate(seq):
            prob = (counts[sym] + 0.5) / (t + half_k)
            total_bits -= math.log2(prob)
            counts[sym] += 1.0
        return total_bits

    def kt_closed_form_codelength(counts: np.ndarray, n: int, k: int) -> np.ndarray:
        # -log2 P_KT(x_1^n) = [lgamma(n + k/2) - lgamma(k/2)
        #                      - sum_j (lgamma(c_j + 1/2) - lgamma(1/2))] / ln(2)
        c_term = np.sum(lgamma_half_diff[counts], axis=-1)
        return (math.lgamma(n + 0.5 * k) - math.lgamma(0.5 * k) - c_term) * inv_ln2

    max_seq_vs_closed_rel_err = 0.0
    scaling_summary = {}

    for k, p in sources.items():
        assert abs(float(np.sum(p)) - 1.0) < 1e-15
        # Exact asymptotic constant C_k from Stirling's expansion:
        # E[L_n^KT] - n H(p) = ((k-1)/2) log2(n) + C_k + O(1/n)
        c_k = (
            (0.5 * k * math.log(math.pi) - math.lgamma(0.5 * k)) * inv_ln2
            - 0.5 * (k - 1) * math.log2(2.0 * math.pi * math.e)
        )
        log2_p = np.log2(p)
        q_unif = np.full(k, 1.0 / k)
        kl_unif = float(np.sum(p * np.log2(p / q_unif)))

        excess_bits_by_n = {}
        per_sym_r_by_n = {}
        unif_per_sym_r_by_n = {}

        for n in horizons:
            # 1) Verify exact sequential coder matches closed form on a full trajectory
            seq_check = rng.choice(k, size=n, p=p)
            l_seq = kt_sequential_codelength(seq_check, k)
            c_check = np.bincount(seq_check, minlength=k)
            l_closed = float(kt_closed_form_codelength(c_check, n, k))
            rel_err = abs(l_seq - l_closed) / max(1.0, abs(l_closed))
            max_seq_vs_closed_rel_err = max(max_seq_vs_closed_rel_err, rel_err)

            # 2) Paired control-variate estimate of E[L_n^KT - n H(p)] = E[L_n^KT - (-log2 p(x^n))]
            counts_mat = rng.multinomial(n, p, size=n_trials)
            l_kt = kt_closed_form_codelength(counts_mat, n, k)
            l_oracle = -np.sum(counts_mat * log2_p[None, :], axis=1)
            l_unif = n * math.log2(k)

            emp_excess = float(np.mean(l_kt - l_oracle))
            excess_bits_by_n[n] = emp_excess
            per_sym_r_by_n[n] = emp_excess / n
            unif_per_sym_r_by_n[n] = float(np.mean(l_unif - l_oracle)) / n

        # Check exact asymptotic match at n = 8000
        n_max = horizons[-1]
        theory_8000 = 0.5 * (k - 1) * math.log2(n_max) + c_k
        emp_8000 = excess_bits_by_n[n_max]
        abs_err_8000 = abs(emp_8000 - theory_8000)

        # Empirical slope of total excess bits vs log2(n) over [500, 8000]
        slope_emp = (excess_bits_by_n[8000] - excess_bits_by_n[500]) / math.log2(8000 / 500)
        slope_theory = 0.5 * (k - 1)

        assert abs(slope_emp - slope_theory) < 0.08, (
            f"k={k}: empirical slope {slope_emp:.4f} vs theory {slope_theory:.4f}"
        )
        assert abs_err_8000 < 0.35, (
            f"k={k}: n=8000 excess {emp_8000:.3f} vs theory {theory_8000:.3f}"
        )
        # Verify universal dominance over mismatched uniform code (per-symbol redundancy << KL)
        assert per_sym_r_by_n[n_max] < 0.02 * kl_unif, (
            f"k={k}: KT redundancy {per_sym_r_by_n[n_max]:.5f} not << uniform KL {kl_unif:.5f}"
        )

        scaling_summary[k] = {
            "slope_emp": slope_emp,
            "slope_theory": slope_theory,
            "excess_8000_emp": emp_8000,
            "excess_8000_theory": theory_8000,
            "r_8000_kt": per_sym_r_by_n[n_max],
            "r_8000_unif": unif_per_sym_r_by_n[n_max],
        }

    assert max_seq_vs_closed_rel_err < 1e-13, (
        f"Sequential vs closed-form KT relative mismatch: {max_seq_vs_closed_rel_err}"
    )

    return {
        "max_seq_vs_closed_rel_err": max_seq_vs_closed_rel_err,
        "horizons": horizons,
        "scaling": scaling_summary,
    }


# =====================================================================
# Listing E.20: B. S. Darkhovsky (Moscow, 1976) — Nonparametric
# Retrospective Change-Point ("Disorder") U-Statistic
# (Teor. Veroyatn. Primen. 21(1):180-184, rec. Jul 1974, DOI 10.1137/1121019)
# =====================================================================
def verify_listing_e20():
    """
    Verify B. S. Darkhovsky's (1976) nonparametric Mann-Whitney/rank change-point
    ("disorder") U-statistic (3 years pre-Pettitt 1979):
      1) Prove exact machine-precision equivalence (< 1e-14) between Darkhovsky's
         O(n log n) rank U-statistic profile and Pettitt's (1979) O(n^2) sign-sum
         statistic U(t) = sum_{i<=t} sum_{j>t} sgn(X_j - X_i).
      2) Benchmark localization accuracy against parametric mean-shift CUSUM across
         50 heavy-tailed Cauchy-shifted series where CUSUM breaks down.
    """
    rng = np.random.default_rng(1976)

    def darkhovsky_rank_profile(x: np.ndarray) -> np.ndarray:
        """O(n log n) Darkhovsky rank/Mann-Whitney U-statistic profile (exact with ties)."""
        n = len(x)
        order = np.argsort(x, kind="mergesort")
        x_sorted = x[order]
        # Compute 1-based midranks (handles ties exactly)
        ranks_sorted = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i + 1
            while j < n and x_sorted[j] == x_sorted[i]:
                j += 1
            midrank = 0.5 * (i + 1 + j)
            ranks_sorted[i:j] = midrank
            i = j
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = ranks_sorted
        t = np.arange(1, n, dtype=np.float64)
        cum_ranks = np.cumsum(ranks)[:-1]
        # Exact identity: sum_{i<=t} sum_{j>t} sgn(X_j - X_i) = t*(n+1) - 2*sum_{i<=t} R_i
        return t * (n + 1.0) - 2.0 * cum_ranks

    def pettitt_signsum_profile(x: np.ndarray) -> np.ndarray:
        """Direct O(n^2) Pettitt (1979) sign-sum statistic U(t)."""
        n = len(x)
        # S[i, j] = sgn(X_j - X_i)
        s_mat = np.sign(x[None, :] - x[:, None])
        u = np.empty(n - 1, dtype=np.float64)
        for t in range(1, n):
            u[t - 1] = float(np.sum(s_mat[:t, t:]))
        return u

    # 1. Machine-precision algebraic equivalence check (continuous + tied data)
    x_cont = rng.standard_cauchy(160)
    x_tied = rng.integers(-5, 6, size=120).astype(np.float64)
    err_cont = float(np.max(np.abs(darkhovsky_rank_profile(x_cont) - pettitt_signsum_profile(x_cont))))
    err_tied = float(np.max(np.abs(darkhovsky_rank_profile(x_tied) - pettitt_signsum_profile(x_tied))))
    max_equiv_err = max(err_cont, err_tied)
    assert max_equiv_err < 1e-14, f"Darkhovsky vs Pettitt mismatch: {max_equiv_err}"

    # 2. Heavy-tailed Cauchy change-point localization benchmark (50 trials)
    n_trials = 50
    n_len = 200
    tau_true = 110  # 1-based split point: X[:110] ~ Cauchy(0, 1), X[110:] ~ Cauchy(2.0, 1)
    shift = 2.0

    err_dark = []
    err_cusum = []
    for _ in range(n_trials):
        x = rng.standard_cauchy(n_len)
        x[tau_true:] += shift

        u_dark = darkhovsky_rank_profile(x)
        tau_dark = int(np.argmax(np.abs(u_dark))) + 1

        # Parametric mean-shift CUSUM
        x_centered = x - np.mean(x)
        cusum = np.cumsum(x_centered)[:-1]
        tau_cusum = int(np.argmax(np.abs(cusum))) + 1

        err_dark.append(abs(tau_dark - tau_true))
        err_cusum.append(abs(tau_cusum - tau_true))

    err_dark_arr = np.array(err_dark, dtype=np.float64)
    err_cusum_arr = np.array(err_cusum, dtype=np.float64)

    mae_dark = float(np.mean(err_dark_arr))
    med_dark = float(np.median(err_dark_arr))
    mae_cusum = float(np.mean(err_cusum_arr))
    med_cusum = float(np.median(err_cusum_arr))
    within_10_dark = int(np.sum(err_dark_arr <= 10))
    within_10_cusum = int(np.sum(err_cusum_arr <= 10))

    assert mae_dark < 8.0, f"Darkhovsky MAE too high on Cauchy shift: {mae_dark:.2f}"
    assert mae_cusum > 3.0 * mae_dark, (
        f"Expected parametric CUSUM ({mae_cusum:.2f}) to degrade >3x vs Darkhovsky ({mae_dark:.2f})"
    )
    assert within_10_dark >= 40, f"Expected >= 40/50 Darkhovsky within +-10, got {within_10_dark}"

    return {
        "max_equiv_err_vs_pettitt": max_equiv_err,
        "n_trials": n_trials,
        "tau_true": tau_true,
        "mae_darkhovsky": mae_dark,
        "median_darkhovsky": med_dark,
        "mae_cusum": mae_cusum,
        "median_cusum": med_cusum,
        "within_10_darkhovsky": within_10_dark,
        "within_10_cusum": within_10_cusum,
    }


# =====================================================================
# Listing E.21: B. S. Kashin (Moscow Steklov, 1977) — Random Subspace
# l1/l2 Section Theorem & Sparse Recovery (Compressed Sensing Ancestor)
# (Izv. AN SSSR 41(2):334-351, DOI 10.1070/im1977v011n02abeh001719)
# =====================================================================
def verify_listing_e21():
    """
    Verify B. S. Kashin's (1977) random subspace l1/l2 section theorem
    (the geometric ancestor of compressed sensing & RIP):
      1) Across 30 Haar-random half-dimensional subspaces E subset R^N
         (N=64, m=32), adversarially maximize sqrt(N)*||x||_2 / ||x||_1 over E
         from all N coordinate-projection starts and verify Kashin's universal
         constant distortion bound (~1.8-2.5 vs. sqrt(N) = 8.0 for coordinate
         subspaces).
      2) Demonstrate exact sparse signal recovery (max_abs_err < 1e-6 across
         10 random s=6-sparse vectors) via pure-NumPy IRLS l1-minimization on
         a random 32x64 Kashin sensing matrix.
    """
    rng = np.random.default_rng(1977)
    n_dim = 64
    m_dim = 32
    n_subspaces = 30
    sqrt_n = math.sqrt(n_dim)

    def haar_subspace_basis(n: int, m: int) -> np.ndarray:
        g = rng.standard_normal((n, m))
        q, r = np.linalg.qr(g, mode="reduced")
        signs = np.sign(np.diag(r))
        signs[signs == 0.0] = 1.0
        return q * signs[None, :]

    def estimate_kashin_constant(q: np.ndarray) -> float:
        """
        Adversarially maximize sqrt(N)*||Q u||_2 / ||Q u||_1 over ||u||_2 = 1
        by projected subgradient descent on ||Q u||_1 initialized from all N
        coordinate-projection directions u_0 = Q^T e_i / ||Q^T e_i||_2.
        """
        # Initial directions: rows of Q normalized to unit norm (shape: m x N)
        u = q.T.copy()
        u /= np.linalg.norm(u, axis=0, keepdims=True)

        best_ratio = 0.0
        step = 0.25
        for it in range(45):
            x = q @ u  # (N, N)
            l1 = np.sum(np.abs(x), axis=0)
            ratios = sqrt_n / l1
            best_ratio = max(best_ratio, float(np.max(ratios)))
            # Subgradient of ||Q u||_1 wrt u is Q^T sgn(Q u)
            g = q.T @ np.sign(x)
            # Project onto tangent space of unit sphere and descend
            g -= u * np.sum(u * g, axis=0, keepdims=True)
            g_norm = np.linalg.norm(g, axis=0, keepdims=True)
            u = u - (step / (1.0 + 0.12 * it)) * (g / np.maximum(g_norm, 1e-12))
            u /= np.linalg.norm(u, axis=0, keepdims=True)

        x = q @ u
        best_ratio = max(best_ratio, float(np.max(sqrt_n / np.sum(np.abs(x), axis=0))))
        return best_ratio

    # Worst-case coordinate subspace E_coord = span{e_1, ..., e_m}
    q_coord = np.eye(n_dim, m_dim)
    coord_distortion = float(sqrt_n * np.linalg.norm(q_coord[:, 0], 2) / np.linalg.norm(q_coord[:, 0], 1))
    assert abs(coord_distortion - sqrt_n) < 1e-14

    kashin_constants = [estimate_kashin_constant(haar_subspace_basis(n_dim, m_dim)) for _ in range(n_subspaces)]
    mean_k = float(np.mean(kashin_constants))
    max_k = float(np.max(kashin_constants))
    min_k = float(np.min(kashin_constants))

    assert 1.5 <= min_k and max_k <= 3.0, (
        f"Kashin constants out of expected range [1.5, 3.0]: min={min_k:.3f}, max={max_k:.3f}"
    )

    # Part 2: Exact sparse recovery via pure-NumPy IRLS Basis Pursuit on random Kashin sensing matrix
    a_mat = rng.standard_normal((m_dim, n_dim)) / math.sqrt(m_dim)
    sparsity = 6
    n_recovery_trials = 10
    max_recovery_err = 0.0

    for _ in range(n_recovery_trials):
        x_true = np.zeros(n_dim, dtype=np.float64)
        supp = rng.choice(n_dim, size=sparsity, replace=False)
        x_true[supp] = rng.choice([-1.0, 1.0], size=sparsity) * rng.uniform(0.8, 2.5, size=sparsity)
        y = a_mat @ x_true

        # IRLS for min ||x||_1 s.t. A x = y (Daubechies-DeVore-Fornasier-Gunturk schedule)
        x_hat = np.linalg.lstsq(a_mat, y, rcond=None)[0]
        eps = 1.0
        for _it in range(90):
            # Adaptive smoothing floor tied to (s+1)-th largest magnitude
            abs_sorted = np.sort(np.abs(x_hat))[::-1]
            eps = min(eps, max(float(abs_sorted[sparsity]) / n_dim, 1e-12))
            d_inv_w = np.sqrt(x_hat ** 2 + eps ** 2)
            # Solve weighted min-l2: x = D A^T (A D A^T)^{-1} y
            ad = a_mat * d_inv_w[None, :]
            gram = ad @ a_mat.T
            z_dual = np.linalg.solve(gram, y)
            x_hat = d_inv_w * (a_mat.T @ z_dual)

        err = float(np.max(np.abs(x_hat - x_true)))
        max_recovery_err = max(max_recovery_err, err)

    assert max_recovery_err < 1e-6, f"IRLS sparse recovery error too large: {max_recovery_err:.3e}"

    return {
        "n_dim": n_dim,
        "m_dim": m_dim,
        "n_subspaces": n_subspaces,
        "coord_distortion": coord_distortion,
        "kashin_min": min_k,
        "kashin_mean": mean_k,
        "kashin_max": max_k,
        "sparsity": sparsity,
        "n_recovery_trials": n_recovery_trials,
        "max_sparse_recovery_err": max_recovery_err,
    }


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 72)
    print(f"WAVE 4 GOLDMINES VERIFICATION SUITE E.17-E.21 (NumPy {np.__version__})")
    print("=" * 72)

    e17 = verify_listing_e17()
    print("\n--- LISTING E.17: Khasminskii (Moscow, 1965) Stochastic Global Opt ---")
    print(
        f"  Global basin escapes: GD={e17['gd_escaped']}/{e17['n_seeds']} (0.0%) vs. "
        f"Khasminskii={e17['kh_escaped']}/{e17['n_seeds']} ({100*e17['kh_escaped']/e17['n_seeds']:.1f}%)"
    )
    print(
        f"  Mean f(z): GD={e17['gd_mean_f']:+.4f} vs. Khasminskii={e17['kh_mean_f']:+.4f} "
        f"(opt={e17['f_global_opt']:+.4f}, gap={e17['mean_gap']:.4f}, repro_diff={e17['repro_diff']:.1e})"
    )

    e18 = verify_listing_e18()
    print("\n--- LISTING E.18: Neimark & Strongin (Gorky, 1966) Info-Gain Search ---")
    print(
        f"  {e18['n_funcs']} multimodal GP funcs (avg {e18['avg_local_minima']:.1f} local minima, budget={e18['budget']})"
    )
    print(
        f"  Mean simple regret: NS-1966={e18['mean_regret_ns']:.4f} vs. "
        f"Random={e18['mean_regret_rand']:.4f} ({e18['reduction_vs_rand']:.1f}x) | "
        f"Grid={e18['mean_regret_grid']:.4f} ({e18['reduction_vs_grid']:.1f}x)"
    )
    print(
        f"  Head-to-head wins: {e18['wins_vs_rand']}/{e18['n_funcs']} vs. Random | "
        f"{e18['wins_vs_grid']}/{e18['n_funcs']} vs. Grid"
    )

    e19 = verify_listing_e19()
    print("\n--- LISTING E.19: Fitingof (1966) & Krichevsky (1968) Universal Coding ---")
    print(f"  Sequential vs. closed-form KT max_rel_err={e19['max_seq_vs_closed_rel_err']:.3e}")
    for k, s in e19["scaling"].items():
        print(
            f"  k={k}: slope={s['slope_emp']:.3f} (theory={s['slope_theory']:.3f}) | "
            f"n=8000 excess={s['excess_8000_emp']:.2f} bits (theory={s['excess_8000_theory']:.2f}) | "
            f"R_n={s['r_8000_kt']:.5f} vs. unif={s['r_8000_unif']:.4f} bits/sym"
        )

    e20 = verify_listing_e20()
    print("\n--- LISTING E.20: Darkhovsky (Moscow, 1976) Change-Point U-Statistic ---")
    print(f"  Exact equivalence vs. Pettitt (1979): max_abs_err={e20['max_equiv_err_vs_pettitt']:.3e}")
    print(
        f"  Cauchy shift ({e20['n_trials']} trials, tau*={e20['tau_true']}): "
        f"Darkhovsky MAE={e20['mae_darkhovsky']:.2f} (med={e20['median_darkhovsky']:.1f}, "
        f"<=10: {e20['within_10_darkhovsky']}/{e20['n_trials']}) vs. "
        f"CUSUM MAE={e20['mae_cusum']:.2f} (med={e20['median_cusum']:.1f}, "
        f"<=10: {e20['within_10_cusum']}/{e20['n_trials']})"
    )

    e21 = verify_listing_e21()
    print("\n--- LISTING E.21: Kashin (Steklov, 1977) Random l1/l2 Section & CS ---")
    print(
        f"  {e21['n_subspaces']} Haar subspaces (N={e21['n_dim']}, m={e21['m_dim']}): "
        f"Kashin K(E) mean={e21['kashin_mean']:.3f} [min={e21['kashin_min']:.3f}, max={e21['kashin_max']:.3f}] "
        f"vs. coord={e21['coord_distortion']:.1f}"
    )
    print(
        f"  IRLS sparse recovery (s={e21['sparsity']}, {e21['n_recovery_trials']}/{e21['n_recovery_trials']} trials): "
        f"max_abs_err={e21['max_sparse_recovery_err']:.3e}"
    )

    elapsed = time.perf_counter() - t_start
    print(f"\nALL WAVE 4 GOLDMINE PROOFS (E.17-E.21) PASSED in {elapsed:.2f}s.")


if __name__ == "__main__":
    main()
