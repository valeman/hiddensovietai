#!/usr/bin/env python3
"""
Listing E.22: A. R. Stefanyuk (Moscow, 1986) — Direct Density-Ratio Estimation
via Empirical-CDF Fredholm Integral Equation & Tikhonov Regularization.

Primary Source:
  A. R. Stefanyuk, "Evaluation of the likelihood ratio function in a problem on
  the 'disorder' of a random process" (Otsenka funktsii otnosheniya pravdopodobiya
  v zadache o 'razladke' sluchaynogo protsessa), Avtomatika i Telemekhanika,
  1986, No. 9, pp. 53-59 (received 22 April 1985; English translation in
  Automation and Remote Control, 47(9):1210-1216, 1986; Math-Net.Ru: at6508).

Historical Priority:
  Formulates direct likelihood-ratio estimation r(x) = g(x)/f(x) without separate
  density estimation via the Fredholm integral equation of the first kind
      integral_a^b theta(y - x) r(x) dF(x) = G(y)   [Eq. (4)]
  discretized with empirical CDFs F_n, G_l [Eq. (6)] and Tikhonov regularization
      M[r, A_w, G_w] = ||A_w r - G_w||^2 + alpha * W(r)   [Eq. (8)]
  21 years before Sugiyama et al. KLIEP (2007) and 27 years before Liu-Yamada-
  Collier-Sugiyama RuLSIF change-point detection (2013).

Pure-NumPy, deterministic seed (1986), zero external dependencies beyond NumPy.
Synthetic statistical distributions only (Gaussian variance-jump & bimodal split).
Copyright (c) 2026 Valery Manokhin. MIT License.
"""

from __future__ import annotations

import math
import time
import numpy as np


def _normal_pdf(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    z = (x - mu) / sigma
    return np.exp(-0.5 * z * z) / (sigma * math.sqrt(2.0 * math.pi))


def _bimodal_matched_pdf(x: np.ndarray, sep: float, sigma: float) -> np.ndarray:
    return 0.5 * _normal_pdf(x, -sep, sigma) + 0.5 * _normal_pdf(x, +sep, sigma)


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based ROC-AUC (pure NumPy, handles ties cleanly)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    n = len(scores)
    ranks_sorted = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks_sorted[i:j] = 0.5 * (i + 1 + j)
        i = j
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    sum_pos_ranks = float(np.sum(ranks[y_true == 1]))
    return (sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg)


def stefanyuk_fredholm_ratio(
    x_ref: np.ndarray,
    y_test: np.ndarray,
    n_knots: int = 24,
    alpha: float = 2e-2,
    r_floor: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Solve Stefanyuk's (1986) empirical-CDF Fredholm integral equation (Eqs. 4, 6, 8):
        min_r  ||A_w r - G_w||_2^2 + alpha * W(r)
    where:
      - knots u_1 < ... < u_K are empirical pooled quantiles of (x_ref, y_test),
      - p_k = bin mass of F_n on interval (u_{k-1}, u_k],
      - (A_w)_{j,k} = 1[k <= j] * p_k  (discrete Heaviside kernel theta(y - x) dF_n(x)),
      - (G_w)_j = G_l(u_j)             (empirical CDF of test sample y_test),
      - W(r) = ||D_1 r||_2^2 + ||D_2 r||_2^2  (discrete TV/Holder smoothness stabilizer).

    Returns (bin_centers, r_hat, p_weights) where r_hat estimates g(x)/f(x) directly.
    """
    pooled = np.concatenate([x_ref, y_test])
    q_edges = np.linspace(0.0, 1.0, n_knots + 1)
    edges = np.quantile(pooled, q_edges)
    # Deduplicate any flat quantile ties gently
    edges = np.unique(edges)
    if len(edges) < 6:
        lo, hi = float(np.min(pooled)), float(np.max(pooled))
        edges = np.linspace(lo - 1e-6, hi + 1e-6, n_knots + 1)
    edges[0] -= 1e-9
    edges[-1] += 1e-9

    k_bins = len(edges) - 1
    centers = 0.5 * (edges[:-1] + edges[1:])

    # Empirical bin probabilities from F_n (reference) and empirical CDF G_l at right edges
    hist_f, _ = np.histogram(x_ref, bins=edges)
    p_f = (hist_f.astype(np.float64) + 1e-6) / (len(x_ref) + k_bins * 1e-6)
    g_cdf = np.mean(y_test[:, None] <= edges[1:][None, :], axis=0)

    # Lower-triangular Heaviside integral operator (A_w r)_j = sum_{k<=j} p_f[k] * r_k
    a_mat = np.tril(np.ones((k_bins, k_bins), dtype=np.float64)) * p_f[None, :]

    # Discrete smoothness stabilizer W(r) = ||D1 r||^2 + ||D2 r||^2 (Eq. 19 analog)
    d1 = np.diff(np.eye(k_bins, dtype=np.float64), n=1, axis=0)
    d2 = np.diff(np.eye(k_bins, dtype=np.float64), n=2, axis=0)
    w_mat = (d1.T @ d1) + (d2.T @ d2)

    # Normal equations of Stefanyuk Eq. (8): (A^T A + alpha W) r = A^T G_l
    lhs = (a_mat.T @ a_mat) + alpha * w_mat + 1e-9 * np.eye(k_bins)
    rhs = a_mat.T @ g_cdf
    r_hat = np.linalg.solve(lhs, rhs)

    # Positivity floor and exact density-ratio normalization E_F[r(X)] = 1
    r_hat = np.maximum(r_hat, r_floor)
    norm = float(np.dot(p_f, r_hat))
    if norm > 0.0:
        r_hat = r_hat / norm

    return centers, r_hat, p_f


def stefanyuk_divergence_score(
    x_ref: np.ndarray,
    y_test: np.ndarray,
    n_knots: int = 18,
    alpha: float = 2e-2,
) -> float:
    """
    Symmetric direct likelihood-ratio disorder statistic based on Stefanyuk Eq. (2) & (8):
      0.5 * ( E_{G_l}[log r_{G/F}(Y)] + E_{F_n}[log r_{F/G}(X)] ) >= 0.
    """
    def _one_way_kl(a: np.ndarray, b: np.ndarray) -> float:
        centers, r_hat, _ = stefanyuk_fredholm_ratio(a, b, n_knots=n_knots, alpha=alpha)
        # Evaluate log r(y) by piecewise linear interpolation across empirical knots
        r_b = np.interp(b, centers, r_hat)
        return float(np.mean(np.log(np.maximum(r_b, 1e-3))))

    return 0.5 * (_one_way_kl(x_ref, y_test) + _one_way_kl(y_test, x_ref))


def verify_listing_e22() -> dict:
    """
    Verify A. R. Stefanyuk (Moscow, 1986, Avtomatika i Telemekhanika No. 9, pp. 53-59):
      1) Exact direct density-ratio recovery r(x) = g(x)/f(x) vs analytic truth on
         two zero-mean-shift synthetic pairs (Gaussian variance jump & moment-matched
         bimodal distribution) + identity check when F = G.
      2) Sliding-window change-point ("disorder") detection across 30 deterministic
         synthetic streams per regime, comparing Stefanyuk (1986) Fredholm direct
         density-ratio scoring against parametric Mean CUSUM.
    """
    def run_all(seed: int) -> dict:
        rng = np.random.default_rng(seed)

        # --- Part 1: Direct density-ratio recovery (n = l = 1500) ---
        n_samp = 1500
        x_base = rng.normal(0.0, 1.0, size=n_samp)

        # 1a. Variance jump: F = N(0, 1), G = N(0, 2^2)
        # Per Stefanyuk Theorem 1 (Eq. 9), alpha scales down with sample size (alpha -> 0, n*alpha -> inf)
        y_var = rng.normal(0.0, 2.0, size=n_samp)
        c_var, r_var, _ = stefanyuk_fredholm_ratio(x_base, y_var, n_knots=26, alpha=1.2e-3)
        r_true_var = _normal_pdf(c_var, 0.0, 2.0) / _normal_pdf(c_var, 0.0, 1.0)
        # Evaluate correlation on interior support where f(x) is well-supported
        mask_v = (c_var >= -2.0) & (c_var <= 2.0)
        corr_var = float(np.corrcoef(r_var[mask_v], r_true_var[mask_v])[0, 1])

        # 1b. Mean- & variance-matched bimodal split:
        #     F = N(0, 1), G = 0.5 N(-sep, sig^2) + 0.5 N(+sep, sig^2)
        #     with sep = sqrt(0.84), sig = 0.4 -> E[Y] = 0.0, Var(Y) = 0.84 + 0.16 = 1.0!
        sep = math.sqrt(0.84)
        sig_bi = 0.4
        signs = rng.choice([-1.0, 1.0], size=n_samp)
        y_bi = signs * sep + rng.normal(0.0, sig_bi, size=n_samp)
        c_bi, r_bi, _ = stefanyuk_fredholm_ratio(x_base, y_bi, n_knots=26, alpha=1.2e-3)
        r_true_bi = _bimodal_matched_pdf(c_bi, sep, sig_bi) / _normal_pdf(c_bi, 0.0, 1.0)
        mask_b = (c_bi >= -1.9) & (c_bi <= 1.9)
        corr_bi = float(np.corrcoef(r_bi[mask_b], r_true_bi[mask_b])[0, 1])

        # 1c. Null identity check: F = G = N(0, 1) -> r(x) ~= 1.0
        y_null = rng.normal(0.0, 1.0, size=n_samp)
        c_null, r_null, _ = stefanyuk_fredholm_ratio(x_base, y_null, n_knots=20, alpha=5e-2)
        null_mae = float(np.mean(np.abs(r_null - 1.0)))

        # --- Part 2: Sliding-window disorder detection (2 synthetic regimes) ---
        n_trials = 30
        t_len = 400
        tau_true = 200
        win = 80
        step = 10  # sliding stride for fast deterministic verification
        eval_ts = list(range(win, t_len - win + 1, step))

        def eval_regime(mode: str) -> dict:
            stef_y, stef_s = [], []
            cusum_y, cusum_s = [], []
            stef_loc_errs, cusum_loc_errs = [], []

            for _ in range(n_trials):
                z_pre = rng.normal(0.0, 1.0, size=tau_true)
                if mode == "variance_jump":
                    z_post = rng.normal(0.0, 2.2, size=t_len - tau_true)
                elif mode == "bimodal_split":
                    s_post = rng.choice([-1.0, 1.0], size=t_len - tau_true)
                    z_post = s_post * sep + rng.normal(0.0, sig_bi, size=t_len - tau_true)
                else:
                    raise ValueError(mode)
                z = np.concatenate([z_pre, z_post])

                path_stef = []
                path_cusum = []
                for t in eval_ts:
                    ref_w = z[t - win : t]
                    tst_w = z[t : t + win]
                    sc_stef = stefanyuk_divergence_score(ref_w, tst_w, n_knots=16, alpha=6e-3)
                    # Naive two-window mean-shift CUSUM statistic |mean(tst) - mean(ref)| / pooled_se
                    se = math.sqrt((np.var(ref_w) + np.var(tst_w)) / win + 1e-12)
                    sc_cusum = abs(float(np.mean(tst_w) - np.mean(ref_w))) / se
                    path_stef.append(sc_stef)
                    path_cusum.append(sc_cusum)

                path_stef_arr = np.array(path_stef, dtype=np.float64)
                path_cusum_arr = np.array(path_cusum, dtype=np.float64)
                ts_arr = np.array(eval_ts, dtype=np.int64)

                # Path-level binary detection: max score in pre-change null zone vs near true change-point
                null_mask = ts_arr <= (tau_true - win)
                event_mask = np.abs(ts_arr - tau_true) <= 24
                stef_y.extend([0, 1])
                stef_s.extend([float(np.max(path_stef_arr[null_mask])), float(np.max(path_stef_arr[event_mask]))])
                cusum_y.extend([0, 1])
                cusum_s.extend([float(np.max(path_cusum_arr[null_mask])), float(np.max(path_cusum_arr[event_mask]))])

                # Localization error of global peak
                tau_hat_stef = int(ts_arr[int(np.argmax(path_stef_arr))])
                tau_hat_cusum = int(ts_arr[int(np.argmax(path_cusum_arr))])
                stef_loc_errs.append(abs(tau_hat_stef - tau_true))
                cusum_loc_errs.append(abs(tau_hat_cusum - tau_true))

            return {
                "stef_auc": _roc_auc(np.array(stef_y), np.array(stef_s)),
                "cusum_auc": _roc_auc(np.array(cusum_y), np.array(cusum_s)),
                "stef_mae": float(np.mean(stef_loc_errs)),
                "cusum_mae": float(np.mean(cusum_loc_errs)),
                "stef_within_16": int(np.sum(np.array(stef_loc_errs) <= 16)),
                "cusum_within_16": int(np.sum(np.array(cusum_loc_errs) <= 16)),
                "n_trials": n_trials,
            }

        reg_var = eval_regime("variance_jump")
        reg_bi = eval_regime("bimodal_split")

        return {
            "corr_var": corr_var,
            "corr_bi": corr_bi,
            "null_mae": null_mae,
            "variance_jump": reg_var,
            "bimodal_split": reg_bi,
        }

    res = run_all(1986)
    res_rep = run_all(1986)
    repro_diff = (
        abs(res["corr_var"] - res_rep["corr_var"])
        + abs(res["corr_bi"] - res_rep["corr_bi"])
        + abs(res["variance_jump"]["stef_auc"] - res_rep["variance_jump"]["stef_auc"])
        + abs(res["bimodal_split"]["stef_auc"] - res_rep["bimodal_split"]["stef_auc"])
    )
    assert repro_diff == 0.0, f"Non-deterministic Stefanyuk E.22 run: {repro_diff}"

    # Strict assertions
    assert res["corr_var"] > 0.95, f"Variance-jump density-ratio corr too low: {res['corr_var']:.4f}"
    assert res["corr_bi"] > 0.95, f"Bimodal density-ratio corr too low: {res['corr_bi']:.4f}"
    assert res["null_mae"] < 0.08, f"Null identity r(x)~=1 MAE too high: {res['null_mae']:.4f}"

    assert res["variance_jump"]["stef_auc"] > 0.95, f"Variance-jump AUC too low: {res['variance_jump']['stef_auc']:.4f}"
    assert res["bimodal_split"]["stef_auc"] > 0.92, f"Bimodal-split AUC too low: {res['bimodal_split']['stef_auc']:.4f}"
    assert res["variance_jump"]["stef_auc"] - res["variance_jump"]["cusum_auc"] > 0.30
    assert res["bimodal_split"]["stef_auc"] - res["bimodal_split"]["cusum_auc"] > 0.30

    res["repro_diff"] = repro_diff
    return res


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 72)
    print(f"LISTING E.22: STEFANYUK (MOSCOW, 1986, at6508) DIRECT DENSITY-RATIO PROOF (NumPy {np.__version__})")
    print("=" * 72)
    r = verify_listing_e22()
    print("\n--- Part 1: Direct Density-Ratio Recovery r(x) = g(x)/f(x) (Eqs. 4, 6, 8) ---")
    print(f"  Gaussian variance jump N(0,1)->N(0,2^2) corr vs analytic r*(x): {r['corr_var']:.4f}")
    print(f"  Moment-matched bimodal split (same mean=0, var=1) corr vs r*(x): {r['corr_bi']:.4f}")
    print(f"  Null identity check F=G=N(0,1): mean |r_hat(x) - 1| = {r['null_mae']:.4f}")

    v = r["variance_jump"]
    b = r["bimodal_split"]
    print("\n--- Part 2: Synthetic Change-Point ('Disorder') Detection (30 paths each) ---")
    print(
        f"  Variance jump  (zero mean shift): Stefanyuk AUC={v['stef_auc']:.4f} "
        f"(MAE={v['stef_mae']:.1f}, <=16: {v['stef_within_16']}/{v['n_trials']}) vs. "
        f"Mean CUSUM AUC={v['cusum_auc']:.4f} (MAE={v['cusum_mae']:.1f}, <=16: {v['cusum_within_16']}/{v['n_trials']})"
    )
    print(
        f"  Bimodal split (same mean & var):  Stefanyuk AUC={b['stef_auc']:.4f} "
        f"(MAE={b['stef_mae']:.1f}, <=16: {b['stef_within_16']}/{b['n_trials']}) vs. "
        f"Mean CUSUM AUC={b['cusum_auc']:.4f} (MAE={b['cusum_mae']:.1f}, <=16: {b['cusum_within_16']}/{b['n_trials']})"
    )
    print(f"  Exact reproducibility diff: {r['repro_diff']:.1e}")
    print(f"\nLISTING E.22 PASSED in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
