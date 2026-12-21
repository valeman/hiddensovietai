#!/usr/bin/env python3
"""
Appendix E Verification Suite: The Hidden History of Soviet AI
(Scholarly Definitive Edition, Valery Manokhin, PhD, MBA, CQF)

Pure-NumPy, zero-dependency reference implementations of twelve
foundational Soviet AI algorithms (1958-2005) with deterministic
reproducible seeds and live numerical verification.

Listings:
  E.1  Nadaraya (1964) Kernel Regression vs. Softmax Attention
  E.2  Brusentsov (1958) Setun Balanced Ternary & BitNet b1.58 MatMul
  E.3  Ivakhnenko (1965-1968) Deep Polynomial GMDH Network
  E.4  Polyak (1964) Heavy-Ball vs. Nesterov (1983) NAG vs. GD
  E.5  Tsetlin (1961) L_{2n,2} Automaton & Yakubovich (1968) Grasshopper
  E.6  Weisfeiler & Leman (1968) 1-WL Graph Color Refinement
  E.7  Stratonovich (1959) Nonlinear Grid Filter vs. Kalman (1960)
  E.8  Vovk, Gammerman & Shafer (1999-2005) Split Conformal Prediction
  E.9  Beda, Korolev, Sukhikh & Frolova (1959, BESM) Graph Autodiff
  E.10 Galushkin (1974, Moscow MIPT) Arctan Surrogate Gradient vs. SpikingJelly ATan
  E.11 Aizerman, Braverman & Rozonoer (1964, IPU) Kernel Trick Primal-Dual Proof
  E.12 Krasulina (1969-1970, Leningrad) Stochastic Online PCA vs. Oja (1982)
"""

from collections import Counter
import hashlib
import math
import numpy as np


# =====================================================================
# Listing E.1: Nadaraya (1964) Kernel Regression vs. Softmax Attention
# =====================================================================
def nadaraya_gaussian_attention(Q, K, V, bandwidth=None):
    """Nadaraya (1964) isotropic Gaussian kernel estimator."""
    d = Q.shape[-1]
    h = (d ** 0.25) if bandwidth is None else float(bandwidth)
    # Squared Euclidean distance ||q_i - k_j||^2
    q_sq = np.sum(Q ** 2, axis=-1, keepdims=True)
    k_sq = np.sum(K ** 2, axis=-1, keepdims=True).T
    dist_sq = q_sq + k_sq - 2.0 * (Q @ K.T)
    log_w = -dist_sq / (2.0 * (h ** 2))
    # Numerically stable Nadaraya normalization
    log_w = log_w - np.max(log_w, axis=-1, keepdims=True)
    w = np.exp(log_w)
    w = w / np.sum(w, axis=-1, keepdims=True)
    return w @ V


def nadaraya_exponential_kernel(Q, K, V, bandwidth=None):
    """Nadaraya estimator with unnormalized exponential dot kernel."""
    d = Q.shape[-1]
    h = (d ** 0.25) if bandwidth is None else float(bandwidth)
    log_w = (Q @ K.T) / (h ** 2)
    log_w = log_w - np.max(log_w, axis=-1, keepdims=True)
    w = np.exp(log_w)
    w = w / np.sum(w, axis=-1, keepdims=True)
    return w @ V


def scaled_dot_product_attention(Q, K, V):
    """Vaswani et al. (2017) scaled dot-product softmax attention."""
    d = Q.shape[-1]
    logits = (Q @ K.T) / np.sqrt(d)
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    weights = np.exp(logits)
    weights = weights / np.sum(weights, axis=-1, keepdims=True)
    return weights @ V


def verify_listing_e1():
    """Verify machine-precision equivalence (< 1e-15) across tensors."""
    rng = np.random.default_rng(1964)
    configs = [
        (16, 16, 32, 32),
        (32, 64, 64, 64),
        (64, 128, 128, 64),
        (128, 128, 256, 128),
    ]
    results = []
    global_max_sphere = 0.0
    global_max_unnorm = 0.0

    for n, m, d, dv in configs:
        max_sphere = 0.0
        max_unnorm = 0.0
        for _ in range(15):
            Q = rng.standard_normal((n, d))
            K = rng.standard_normal((m, d))
            V = rng.standard_normal((m, dv))

            # Case A: Equal-norm (spherical) keys -> exact RBF identity
            K_sph = K / np.linalg.norm(K, axis=-1, keepdims=True)
            out_nad_rbf = nadaraya_gaussian_attention(Q, K_sph, V)
            out_att_sph = scaled_dot_product_attention(Q, K_sph, V)
            err_sph = float(np.max(np.abs(out_nad_rbf - out_att_sph)))
            max_sphere = max(max_sphere, err_sph)

            # Case B: Arbitrary unnormalized Q, K, V -> exponential kernel
            out_nad_exp = nadaraya_exponential_kernel(Q, K, V)
            out_att_raw = scaled_dot_product_attention(Q, K, V)
            err_raw = float(np.max(np.abs(out_nad_exp - out_att_raw)))
            max_unnorm = max(max_unnorm, err_raw)

        global_max_sphere = max(global_max_sphere, max_sphere)
        global_max_unnorm = max(global_max_unnorm, max_unnorm)
        results.append((n, m, d, dv, max_sphere, max_unnorm))

    assert global_max_sphere < 1e-15, f"Sphere err: {global_max_sphere}"
    assert global_max_unnorm < 1e-15, f"Unnorm err: {global_max_unnorm}"
    return results, global_max_sphere, global_max_unnorm


# =====================================================================
# Listing E.2: Brusentsov (1958) Setun Balanced Ternary & BitNet b1.58
# =====================================================================
def int_to_balanced_ternary(n):
    """Encode signed integer n into LSB-first trits in {-1, 0, +1}."""
    if n == 0:
        return [0]
    trits = []
    val = int(n)
    while val != 0:
        rem = val % 3
        val //= 3
        if rem == 2:
            rem = -1
            val += 1
        trits.append(rem)
    return trits


def balanced_ternary_to_int(trits):
    """Decode LSB-first balanced ternary trits to a signed integer."""
    total = 0
    power = 1
    for t in trits:
        total += int(t) * power
        power *= 3
    return total


def negate_balanced_ternary(trits):
    """Setun carry-free negation: flip sign of every trit."""
    return [-t for t in trits]


def add_balanced_ternary(a, b):
    """Exact Setun full-adder in balanced ternary {-1, 0, +1}."""
    length = max(len(a), len(b))
    out = []
    carry = 0
    for i in range(length):
        ta = a[i] if i < len(a) else 0
        tb = b[i] if i < len(b) else 0
        s = ta + tb + carry
        if s >= 2:
            out.append(s - 3)
            carry = 1
        elif s <= -2:
            out.append(s + 3)
            carry = -1
        else:
            out.append(s)
            carry = 0
    if carry != 0:
        out.append(carry)
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def absmean_ternary_quantize(W, eps=1e-8):
    """BitNet b1.58 absmean quantization onto Setun alphabet {-1,0,+1}."""
    gamma = float(np.mean(np.abs(W)))
    W_q = np.clip(np.round(W / (gamma + eps)), -1.0, 1.0).astype(np.int8)
    return W_q, gamma


def ternary_matmul_addsub(X, W_q, gamma):
    """Multiplier-free matmul using only additions and subtractions."""
    m, k = X.shape
    _, n = W_q.shape
    acc = np.zeros((m, n), dtype=np.float64)
    for j in range(n):
        pos_idx = np.flatnonzero(W_q[:, j] == 1)
        neg_idx = np.flatnonzero(W_q[:, j] == -1)
        if pos_idx.size > 0:
            acc[:, j] += np.sum(X[:, pos_idx], axis=1)
        if neg_idx.size > 0:
            acc[:, j] -= np.sum(X[:, neg_idx], axis=1)
    return gamma * acc


def verify_listing_e2():
    """Verify Setun arithmetic and BitNet b1.58 ternary matmul."""
    # 1. Exact bijection and carry-free negation over [-10000, 10000]
    for v in range(-10000, 10001):
        trits = int_to_balanced_ternary(v)
        assert balanced_ternary_to_int(trits) == v
        neg = negate_balanced_ternary(trits)
        assert balanced_ternary_to_int(neg) == -v

    # 2. Exact Setun ripple addition over 5,000 random signed pairs
    rng = np.random.default_rng(1958)
    a_vals = rng.integers(-50000, 50001, size=5000)
    b_vals = rng.integers(-50000, 50001, size=5000)
    for av, bv in zip(a_vals, b_vals):
        ta = int_to_balanced_ternary(int(av))
        tb = int_to_balanced_ternary(int(bv))
        ts = add_balanced_ternary(ta, tb)
        assert balanced_ternary_to_int(ts) == int(av) + int(bv)

    # 3. BitNet b1.58 ternary quantization vs FP32 matmul
    shapes = [(32, 64, 64), (64, 128, 128), (64, 256, 256)]
    matmul_rows = []
    for m, k, n in shapes:
        X = rng.standard_normal((m, k))
        W = rng.standard_normal((k, n)) / np.sqrt(k)
        W_q, gamma = absmean_ternary_quantize(W)
        Y_fp32 = X @ W
        Y_deq = X @ (gamma * W_q.astype(np.float64))
        Y_addsub = ternary_matmul_addsub(X, W_q, gamma)

        addsub_err = float(np.max(np.abs(Y_addsub - Y_deq)))
        assert addsub_err < 1e-12
        rel_frob = float(
            np.linalg.norm(Y_addsub - Y_fp32) / np.linalg.norm(Y_fp32)
        )
        cos_sim = float(
            np.sum(Y_addsub * Y_fp32)
            / (np.linalg.norm(Y_addsub) * np.linalg.norm(Y_fp32))
        )
        zero_frac = float(np.mean(W_q == 0))
        matmul_rows.append(
            (m, k, n, gamma, zero_frac, addsub_err, rel_frob, cos_sim)
        )
    return matmul_rows


# =====================================================================
# Listing E.3: Ivakhnenko (1965-1968) Deep Polynomial GMDH Layer
# =====================================================================
def kolmogorov_gabor_design(u, v):
    """Build 6-term quadratic Kolmogorov-Gabor basis for pair (u, v)."""
    ones = np.ones_like(u)
    return np.column_stack([ones, u, v, u * u, v * v, u * v])


def fit_gmdh_layer(X_tr, y_tr, X_val, y_val, X_te, max_neurons=6,
                   ridge=1e-10):
    """Fit all pairwise quadratic neurons; select top by external val."""
    p = X_tr.shape[1]
    candidates = []
    eye6 = ridge * np.eye(6)
    for i in range(p):
        for j in range(i + 1, p):
            Phi_tr = kolmogorov_gabor_design(X_tr[:, i], X_tr[:, j])
            # Fit strictly on internal training set A
            lhs = Phi_tr.T @ Phi_tr + eye6
            rhs = Phi_tr.T @ y_tr
            coef = np.linalg.solve(lhs, rhs)

            # Evaluate strictly on external validation set B
            Phi_val = kolmogorov_gabor_design(X_val[:, i], X_val[:, j])
            pred_val = Phi_val @ coef
            val_rmse = float(np.sqrt(np.mean((y_val - pred_val) ** 2)))

            pred_tr = Phi_tr @ coef
            Phi_te = kolmogorov_gabor_design(X_te[:, i], X_te[:, j])
            pred_te = Phi_te @ coef
            candidates.append(
                (val_rmse, i, j, coef, pred_tr, pred_val, pred_te)
            )

    candidates.sort(key=lambda item: item[0])
    selected = candidates[: min(max_neurons, len(candidates))]
    Z_tr = np.column_stack([c[4] for c in selected])
    Z_val = np.column_stack([c[5] for c in selected])
    Z_te = np.column_stack([c[6] for c in selected])
    best = selected[0]
    tr_rmse = float(np.sqrt(np.mean((y_tr - best[4]) ** 2)))
    val_rmse = best[0]
    return Z_tr, Z_val, Z_te, selected, tr_rmse, val_rmse


def verify_listing_e3():
    """Run 3-layer Deep GMDH on a hierarchical nonlinear signal + noise."""
    rng = np.random.default_rng(1965)
    n_tr, n_val, n_te = 400, 200, 300
    n_tot = n_tr + n_val + n_te
    # 6 inputs: x0, x1, x2 active; x3, x4, x5 irrelevant distractors
    X = rng.uniform(-1.5, 1.5, size=(n_tot, 6))
    u1 = 0.7 * (X[:, 0] ** 2) + 0.5 * X[:, 0] * X[:, 1] - 0.4 * X[:, 1]
    u2 = 0.6 * (X[:, 2] ** 2) - 0.5 * X[:, 1] * X[:, 2] + 0.3 * X[:, 2]
    y_clean = 0.8 * (u1 ** 2) - 0.6 * u1 * u2 + 0.5 * (u2 ** 2) + 0.4 * u1
    y = y_clean + rng.normal(0.0, 0.10, size=n_tot)

    X_tr, y_tr = X[:n_tr], y[:n_tr]
    X_val, y_val = X[n_tr:n_tr + n_val], y[n_tr:n_tr + n_val]
    X_te, y_te = X[n_tr + n_val:], y[n_tr + n_val:]

    # Baseline: ordinary linear regression on all 6 features
    Phi_lin_tr = np.column_stack([np.ones(n_tr), X_tr])
    Phi_lin_val = np.column_stack([np.ones(n_val), X_val])
    Phi_lin_te = np.column_stack([np.ones(n_te), X_te])
    w_lin, _, _, _ = np.linalg.lstsq(Phi_lin_tr, y_tr, rcond=None)
    lin_tr = float(np.sqrt(np.mean((y_tr - Phi_lin_tr @ w_lin) ** 2)))
    lin_val = float(np.sqrt(np.mean((y_val - Phi_lin_val @ w_lin) ** 2)))
    lin_te = float(np.sqrt(np.mean((y_te - Phi_lin_te @ w_lin) ** 2)))

    # 3-layer Deep Polynomial GMDH (degrees 2 -> 4 -> 8)
    layer_stats = [("Linear OLS", 1, 6, lin_tr, lin_val, lin_te)]
    Z_tr, Z_val, Z_te = X_tr, X_val, X_te
    for depth in range(1, 4):
        n_pairs = Z_tr.shape[1] * (Z_tr.shape[1] - 1) // 2
        Z_tr, Z_val, Z_te, sel, tr_r, val_r = fit_gmdh_layer(
            Z_tr, y_tr, Z_val, y_val, Z_te, max_neurons=6
        )
        te_r = float(np.sqrt(np.mean((y_te - sel[0][6]) ** 2)))
        layer_stats.append(
            (f"GMDH Layer {depth}", 2 ** depth, n_pairs, tr_r, val_r, te_r)
        )
    return layer_stats


# =====================================================================
# Listing E.4: Polyak (1964) Heavy-Ball vs. Nesterov (1983) vs. GD
# =====================================================================
def run_quadratic_optimizers(dim=50, kappa=1000.0, tol=1e-8,
                             max_iter=20000):
    """Compare GD, Polyak Heavy-Ball (1964), and Nesterov NAG (1983)."""
    rng = np.random.default_rng(1964)
    # Random orthogonal matrix Q for rotated ill-conditioned Hessian
    G = rng.standard_normal((dim, dim))
    Q_orth, _ = np.linalg.qr(G)
    mu = 1.0
    L = float(kappa)
    eigvals = np.geomspace(mu, L, dim)
    A = (Q_orth * eigvals) @ Q_orth.T
    x_star = rng.standard_normal(dim)
    b = A @ x_star
    x0 = np.zeros(dim)

    def grad(x):
        return A @ x - b

    g0_norm = float(np.linalg.norm(grad(x0)))
    sqrt_k = math.sqrt(kappa)

    # 1. Standard Gradient Descent (optimal step 2 / (L + mu))
    alpha_gd = 2.0 / (L + mu)
    x = x0.copy()
    it_gd = max_iter
    for k in range(1, max_iter + 1):
        g = grad(x)
        if np.linalg.norm(g) / g0_norm <= tol:
            it_gd = k - 1
            break
        x = x - alpha_gd * g
    res_gd = float(np.linalg.norm(grad(x)) / g0_norm)

    # 2. Polyak (1964) Heavy-Ball Momentum (optimal quadratic rates)
    alpha_hb = 4.0 / ((math.sqrt(L) + math.sqrt(mu)) ** 2)
    beta_hb = ((sqrt_k - 1.0) / (sqrt_k + 1.0)) ** 2
    x = x0.copy()
    x_prev = x0.copy()
    it_hb = max_iter
    for k in range(1, max_iter + 1):
        g = grad(x)
        if np.linalg.norm(g) / g0_norm <= tol:
            it_hb = k - 1
            break
        x_next = x - alpha_hb * g + beta_hb * (x - x_prev)
        x_prev = x
        x = x_next
    res_hb = float(np.linalg.norm(grad(x)) / g0_norm)

    # 3. Nesterov (1983) Accelerated Gradient (strongly convex form)
    alpha_nag = 1.0 / L
    beta_nag = (sqrt_k - 1.0) / (sqrt_k + 1.0)
    x = x0.copy()
    y = x0.copy()
    it_nag = max_iter
    for k in range(1, max_iter + 1):
        g_x = grad(x)
        if np.linalg.norm(g_x) / g0_norm <= tol:
            it_nag = k - 1
            break
        x_next = y - alpha_nag * grad(y)
        y = x_next + beta_nag * (x_next - x)
        x = x_next
    res_nag = float(np.linalg.norm(grad(x)) / g0_norm)

    # 4. Nesterov (1983) O(1/k^2) convex schedule (mu-free)
    x = x0.copy()
    y = x0.copy()
    t = 1.0
    it_nag_cvx = max_iter
    for k in range(1, max_iter + 1):
        g_x = grad(x)
        if np.linalg.norm(g_x) / g0_norm <= tol:
            it_nag_cvx = k - 1
            break
        x_next = y - (1.0 / L) * grad(y)
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        y = x_next + ((t - 1.0) / t_next) * (x_next - x)
        x = x_next
        t = t_next
    res_nag_cvx = float(np.linalg.norm(grad(x)) / g0_norm)

    return {
        "GD": (it_gd, res_gd, alpha_gd, 0.0),
        "Polyak_HB": (it_hb, res_hb, alpha_hb, beta_hb),
        "Nesterov_SC": (it_nag, res_nag, alpha_nag, beta_nag),
        "Nesterov_1k2": (it_nag_cvx, res_nag_cvx, 1.0 / L, -1.0),
    }


# =====================================================================
# Listing E.5: Tsetlin (1961) L_{2n,2} & Yakubovich (1968) Grasshopper
# =====================================================================
def tsetlin_exact_opt_prob(n, p1, p2):
    """Exact stationary probability of optimal arm 1 in L_{2n,2}."""
    r1 = (1.0 - p1) / p1
    r2 = (1.0 - p2) / p2
    # Detailed balance across linear tactic chains of depth n
    s1 = (r1 ** n - 1.0) / (r1 - 1.0) if abs(r1 - 1.0) > 1e-12 else n
    s2 = (r2 ** n - 1.0) / (r2 - 1.0) if abs(r2 - 1.0) > 1e-12 else n
    w1 = s1 / p1
    w2 = s2 / p2
    return w1 / (w1 + w2)


def simulate_tsetlin_l2n2(n, p1, p2, steps=100000, seed=1961):
    """Simulate Tsetlin (1961) L_{2n,2} linear-tactic automaton."""
    rng = np.random.default_rng(seed)
    # Action a in {0, 1}; depth d in {1, ..., n} (1 = boundary, n = deep)
    action = 0
    depth = 1
    opt_count = 0
    reward_sum = 0.0
    burn = steps // 5
    penalties = (p1, p2)
    u = rng.random(steps)
    for t in range(steps):
        penalized = u[t] < penalties[action]
        if t >= burn:
            opt_count += int(action == 0)
            reward_sum += 0.0 if penalized else 1.0
        if penalized:
            if depth > 1:
                depth -= 1
            else:
                action = 1 - action
        else:
            if depth < n:
                depth += 1
    eval_steps = steps - burn
    return opt_count / eval_steps, reward_sum / eval_steps


def simulate_yakubovich_grasshopper(steps=5000, dim=6, margin=0.35,
                                    seed=1968):
    """Yakubovich (1968) Kuznechik finitely convergent RL agent."""
    rng = np.random.default_rng(seed)
    # Hidden safe-jump hyperplane w_true (unit norm)
    w_true = rng.standard_normal(dim)
    w_true = w_true / np.linalg.norm(w_true)

    # Stream of sensory contexts satisfying Yakubovich margin condition
    X = rng.standard_normal((steps, dim))
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    dots = X @ w_true
    signs = np.where(dots >= 0.0, 1.0, -1.0)
    X = X + signs[:, None] * margin * w_true[None, :]
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    safe_actions = np.where((X @ w_true) >= 0.0, 1.0, -1.0)

    # Random unaligned initial policy (agent begins with real mistakes)
    w = rng.standard_normal(dim)
    gamma = 0.25
    updates = 0
    pain_events = 0
    last_pain_step = 0
    last_update_step = 0
    post_conv_rewards = 0
    post_conv_steps = 0

    for t in range(steps):
        phi = X[t]
        pred = 1.0 if float(w @ phi) >= 0.0 else -1.0
        pain = (pred != safe_actions[t])
        if pain:
            pain_events += 1
            last_pain_step = t + 1
        # Yakubovich ROI condition: z^T w >= gamma
        z = safe_actions[t] * phi
        deficit = gamma - float(w @ z)
        if deficit > 0.0:
            updates += 1
            last_update_step = t + 1
            # Strip relaxation step (Lyapunov contraction on ||w - w*||^2)
            w = w + (deficit / float(z @ z)) * z
        if t >= 1000:
            post_conv_steps += 1
            post_conv_rewards += 0 if pain else 1

    min_true_margin = float(np.min(np.abs(X @ w_true)))
    cos_align = float((w @ w_true) / (np.linalg.norm(w) + 1e-12))
    return {
        "updates": updates,
        "pain_events": pain_events,
        "last_pain_step": last_pain_step,
        "last_update_step": last_update_step,
        "post_conv_reward_rate": post_conv_rewards / post_conv_steps,
        "overall_reward_rate": (steps - pain_events) / steps,
        "min_true_margin": min_true_margin,
        "cosine_alignment": cos_align,
    }


def verify_listing_e5():
    """Verify Tsetlin L_{2n,2} asymptotic optimality & Yakubovich RL."""
    p1, p2 = 0.25, 0.65
    tsetlin_rows = []
    for n in [2, 4, 8, 12]:
        exact_p = tsetlin_exact_opt_prob(n, p1, p2)
        emp_p, emp_rew = simulate_tsetlin_l2n2(n, p1, p2, steps=100000)
        tsetlin_rows.append((n, exact_p, emp_p, emp_rew))
    yak = simulate_yakubovich_grasshopper(steps=5000, dim=6, margin=0.35)
    assert yak["post_conv_reward_rate"] == 1.0
    return tsetlin_rows, yak


# =====================================================================
# Listing E.6: Weisfeiler & Leman (1968) 1-WL Color Refinement
# =====================================================================
def wl_1_color_refinement(adj, max_iter=5):
    """Canonical 1-WL color refinement using graph-independent hashes."""
    n = adj.shape[0]
    neighbors = [np.flatnonzero(adj[v]).tolist() for v in range(n)]
    colors = ["c0"] * n
    history = [tuple(sorted(Counter(colors).items()))]
    stable_iter = max_iter
    prev_partition = None

    for it in range(1, max_iter + 1):
        new_colors = []
        for v in range(n):
            nbr_multiset = ",".join(sorted(colors[u] for u in neighbors[v]))
            sig = f"{colors[v]}|[{nbr_multiset}]".encode("ascii")
            digest = hashlib.blake2b(sig, digest_size=4).hexdigest()
            new_colors.append(digest)
        history.append(tuple(sorted(Counter(new_colors).items())))

        # Check partition stabilization (equivalence classes unchanged)
        part_map = {}
        cur_part = []
        for c in new_colors:
            if c not in part_map:
                part_map[c] = len(part_map)
            cur_part.append(part_map[c])
        if cur_part == prev_partition and stable_iter == max_iter:
            stable_iter = it - 1
        prev_partition = cur_part
        colors = new_colors

    return colors, stable_iter, history


def make_adj(n, edges):
    """Construct symmetric binary adjacency matrix from undirected edges."""
    A = np.zeros((n, n), dtype=np.int64)
    for u, v in edges:
        A[u, v] = 1
        A[v, u] = 1
    return A


def verify_listing_e6():
    """Verify 1-WL equivalence on C_6 vs K_3+K_3 and separation power."""
    # Pair 1: C_6 (6-cycle) vs K_3 U K_3 (two disjoint triangles)
    c6 = make_adj(6, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)])
    k3k3 = make_adj(6, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)])

    # Pair 2: Non-isomorphic graphs with IDENTICAL degree multiset
    # {1, 2, 2, 2, 2, 3}:
    # G_A: 4-cycle (0-1-2-3-0) + tail (0-4-5)
    # G_B: triangle (0-1-2-0) + path (2-3-4-5)
    g_a = make_adj(6, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (4, 5)])
    g_b = make_adj(6, [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5)])

    # Permuted copy of G_A to verify isomorphism invariance
    perm = np.array([3, 5, 0, 4, 1, 2])
    g_a_perm = g_a[np.ix_(perm, perm)]

    # Pair 3: Path P_6 vs Star K_{1,5}
    p6 = make_adj(6, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)])
    star = make_adj(6, [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5)])

    graphs = {
        "C_6": c6,
        "K_3+K_3": k3k3,
        "G_A (C4+P2)": g_a,
        "G_A_perm": g_a_perm,
        "G_B (K3+P3)": g_b,
        "P_6": p6,
        "K_{1,5}": star,
    }
    out = {}
    for name, A in graphs.items():
        cols, iters, hist = wl_1_color_refinement(A)
        deg_seq = tuple(sorted(int(x) for x in A.sum(axis=1)))
        out[name] = {
            "deg_seq": deg_seq,
            "iters": iters,
            "n_classes": len(set(cols)),
            "final_hist": hist[-1],
            "history": hist,
        }

    # Assertions matching Weisfeiler-Leman (1968) & Xu et al. (2019)
    assert out["C_6"]["final_hist"] == out["K_3+K_3"]["final_hist"]
    assert out["G_A (C4+P2)"]["deg_seq"] == out["G_B (K3+P3)"]["deg_seq"]
    assert out["G_A (C4+P2)"]["final_hist"] != out["G_B (K3+P3)"]["final_hist"]
    assert out["G_A (C4+P2)"]["final_hist"] == out["G_A_perm"]["final_hist"]
    assert out["P_6"]["final_hist"] != out["K_{1,5}"]["final_hist"]
    return out


# =====================================================================
# Listing E.7: Stratonovich (1959) Nonlinear Filter vs. Kalman (1960)
# =====================================================================
def generate_nonlinear_ssm(T=100, q_var=10.0, r_var=1.0, rng=None):
    """Canonical bimodal nonlinear state-space tracking benchmark."""
    if rng is None:
        rng = np.random.default_rng(1959)
    x = np.zeros(T)
    y = np.zeros(T)
    x[0] = rng.normal(0.0, math.sqrt(5.0))
    y[0] = (x[0] ** 2) / 20.0 + rng.normal(0.0, math.sqrt(r_var))
    for t in range(1, T):
        drift = (
            0.5 * x[t - 1]
            + 25.0 * x[t - 1] / (1.0 + x[t - 1] ** 2)
            + 8.0 * math.cos(1.2 * t)
        )
        x[t] = drift + rng.normal(0.0, math.sqrt(q_var))
        y[t] = (x[t] ** 2) / 20.0 + rng.normal(0.0, math.sqrt(r_var))
    return x, y


def stratonovich_grid_filter(y, q_var=10.0, r_var=1.0,
                             grid_min=-25.0, grid_max=25.0, n_grid=251):
    """Stratonovich (1959) discrete nonlinear Bayesian posterior filter."""
    T = len(y)
    grid = np.linspace(grid_min, grid_max, n_grid)
    dx = grid[1] - grid[0]
    # Initial prior N(0, 5)
    log_p = -0.5 * (grid ** 2) / 5.0
    log_p -= np.max(log_p)
    p = np.exp(log_p)
    p /= np.sum(p) * dx

    est_mean = np.zeros(T)
    est_std = np.zeros(T)

    # Update at t = 0
    log_lik0 = -0.5 * ((y[0] - (grid ** 2) / 20.0) ** 2) / r_var
    log_post = np.log(p + 1e-300) + log_lik0
    log_post -= np.max(log_post)
    p = np.exp(log_post)
    p /= np.sum(p) * dx
    est_mean[0] = float(np.sum(grid * p) * dx)
    est_std[0] = float(np.sqrt(np.sum(((grid - est_mean[0]) ** 2) * p) * dx))

    base_drift = 0.5 * grid + 25.0 * grid / (1.0 + grid ** 2)
    for t in range(1, T):
        # Chapman-Kolmogorov nonlinear prediction integral
        mu_next = base_drift + 8.0 * math.cos(1.2 * t)
        # Transition kernel K[i, j] = p(x_t = grid[i] | x_{t-1} = grid[j])
        diff = grid[:, None] - mu_next[None, :]
        trans = np.exp(-0.5 * (diff ** 2) / q_var) / math.sqrt(
            2.0 * math.pi * q_var
        )
        p_pred = (trans @ p) * dx
        p_pred = np.maximum(p_pred, 1e-300)

        # Bayes nonlinear likelihood update (preserves bimodal posterior!)
        log_lik = -0.5 * ((y[t] - (grid ** 2) / 20.0) ** 2) / r_var
        log_post = np.log(p_pred) + log_lik
        log_post -= np.max(log_post)
        p = np.exp(log_post)
        p /= np.sum(p) * dx

        est_mean[t] = float(np.sum(grid * p) * dx)
        est_std[t] = float(
            np.sqrt(np.sum(((grid - est_mean[t]) ** 2) * p) * dx)
        )
    return est_mean, est_std


def linear_kalman_filter(y, q_var=10.0, r_var=1.0):
    """Standard linear Kalman (1960) filter with linear state/obs approx."""
    T = len(y)
    # Linearized nominal model: x_t = 0.5 x_{t-1} + 8 cos(1.2 t) + w_t
    # Linear observation approximation around x_bar = 10: h(x) ~ x
    F = 0.5
    H = 1.0
    m = 0.0
    P = 5.0
    est = np.zeros(T)
    for t in range(T):
        if t > 0:
            m = F * m + 8.0 * math.cos(1.2 * t)
            P = F * P * F + q_var
        S = H * P * H + r_var
        K = P * H / S
        m = m + K * (y[t] - H * m)
        P = (1.0 - K * H) * P
        est[t] = m
    return est


def extended_kalman_filter(y, q_var=10.0, r_var=1.0):
    """First-order Extended Kalman Filter (unimodal Gaussian tangent)."""
    T = len(y)
    m = 0.0
    P = 5.0
    est = np.zeros(T)
    for t in range(T):
        if t > 0:
            # Jacobian of f(x) = 0.5 x + 25 x / (1 + x^2)
            denom = (1.0 + m * m) ** 2
            F = 0.5 + 25.0 * (1.0 - m * m) / denom
            m = (
                0.5 * m
                + 25.0 * m / (1.0 + m * m)
                + 8.0 * math.cos(1.2 * t)
            )
            P = F * P * F + q_var
        # Jacobian of h(x) = x^2 / 20 is H = x / 10
        H = m / 10.0
        h_m = (m * m) / 20.0
        S = H * P * H + r_var
        K = P * H / S
        m = m + K * (y[t] - h_m)
        P = max((1.0 - K * H) * P, 1e-6)
        est[t] = m
    return est


def verify_listing_e7():
    """Benchmark Stratonovich (1959) vs. Kalman & EKF over 30 trials."""
    rng = np.random.default_rng(1959)
    n_trials = 30
    T = 100
    rmses_strat, rmses_ekf, rmses_kf = [], [], []
    for _ in range(n_trials):
        x, y = generate_nonlinear_ssm(T=T, q_var=10.0, r_var=1.0, rng=rng)
        m_strat, _ = stratonovich_grid_filter(y, q_var=10.0, r_var=1.0)
        m_ekf = extended_kalman_filter(y, q_var=10.0, r_var=1.0)
        m_kf = linear_kalman_filter(y, q_var=10.0, r_var=1.0)

        rmses_strat.append(float(np.sqrt(np.mean((x - m_strat) ** 2))))
        rmses_ekf.append(float(np.sqrt(np.mean((x - m_ekf) ** 2))))
        rmses_kf.append(float(np.sqrt(np.mean((x - m_kf) ** 2))))

    res = {
        "n_trials": n_trials,
        "T": T,
        "strat_mean": float(np.mean(rmses_strat)),
        "strat_std": float(np.std(rmses_strat)),
        "ekf_mean": float(np.mean(rmses_ekf)),
        "ekf_std": float(np.std(rmses_ekf)),
        "kf_mean": float(np.mean(rmses_kf)),
        "kf_std": float(np.std(rmses_kf)),
        "strat_wins_vs_ekf": int(
            sum(s < e for s, e in zip(rmses_strat, rmses_ekf))
        ),
        "strat_wins_vs_kf": int(
            sum(s < k for s, k in zip(rmses_strat, rmses_kf))
        ),
    }
    assert res["strat_mean"] < res["ekf_mean"]
    assert res["strat_mean"] < res["kf_mean"]
    return res


# =====================================================================
# Listing E.8: Vovk, Gammerman & Shafer (1999-2005) Split Conformal
# =====================================================================
def poly_features(x, degree=4):
    """Vandermonde polynomial design matrix [1, x, ..., x^degree]."""
    return np.column_stack([x ** k for k in range(degree + 1)])


def fit_ridge_poly(x_tr, y_tr, degree=4, lam=1e-2):
    """Pure-NumPy ridge polynomial regressor."""
    Phi = poly_features(x_tr, degree)
    I = np.eye(degree + 1)
    I[0, 0] = 0.0
    return np.linalg.solve(Phi.T @ Phi + lam * I, Phi.T @ y_tr)


def split_conformal_quantile(cal_scores, alpha):
    """Exact finite-sample Vovk-Gammerman-Shafer conformal quantile."""
    n_cal = len(cal_scores)
    k = int(math.ceil((1.0 - alpha) * (n_cal + 1)))
    k = min(max(k, 1), n_cal)
    sorted_scores = np.sort(cal_scores)
    return float(sorted_scores[k - 1])


def verify_listing_e8(n_trials=500, n_train=300, n_cal=150, n_test=200):
    """500-trial Monte Carlo verification on heavy-tailed Student-t data."""
    rng = np.random.default_rng(2005)
    alphas = [0.20, 0.10, 0.05]
    z_crit = {0.20: 1.28155, 0.10: 1.64485, 0.05: 1.95996}

    cov_cp = {a: [] for a in alphas}
    cov_gauss = {a: [] for a in alphas}
    width_cp = {a: [] for a in alphas}
    width_gauss = {a: [] for a in alphas}

    n_tot = n_train + n_cal + n_test
    df_t = 2.2  # Heavy-tailed Student-t (infinite fourth moment)

    for _ in range(n_trials):
        X = rng.uniform(-3.0, 3.0, size=n_tot)
        # Heavy-tailed + heteroscedastic non-Gaussian noise
        noise = 0.4 * (1.0 + 0.5 * np.abs(X)) * rng.standard_t(df_t, n_tot)
        Y = np.sin(1.5 * X) + 0.25 * (X ** 2) + noise

        x_tr, y_tr = X[:n_train], Y[:n_train]
        x_cal, y_cal = X[n_train:n_train + n_cal], Y[n_train:n_train + n_cal]
        x_te, y_te = X[n_train + n_cal:], Y[n_train + n_cal:]

        w = fit_ridge_poly(x_tr, y_tr, degree=4, lam=1e-2)
        y_hat_tr = poly_features(x_tr, 4) @ w
        y_hat_cal = poly_features(x_cal, 4) @ w
        y_hat_te = poly_features(x_te, 4) @ w

        cal_scores = np.abs(y_cal - y_hat_cal)
        te_err = np.abs(y_te - y_hat_te)
        # Classical normal-theory MAD scale underestimates heavy tails
        mad_sigma = float(1.4826 * np.median(np.abs(y_tr - y_hat_tr)))

        for a in alphas:
            q_hat = split_conformal_quantile(cal_scores, a)
            cov_cp[a].append(float(np.mean(te_err <= q_hat)))
            width_cp[a].append(2.0 * q_hat)

            g_rad = z_crit[a] * mad_sigma
            cov_gauss[a].append(float(np.mean(te_err <= g_rad)))
            width_gauss[a].append(2.0 * g_rad)

    summary = {}
    for a in alphas:
        target = 1.0 - a
        upper_bound = target + 1.0 / (n_cal + 1)
        mean_cp = float(np.mean(cov_cp[a]))
        se_cp = float(np.std(cov_cp[a]) / math.sqrt(n_trials))
        mean_g = float(np.mean(cov_gauss[a]))
        summary[a] = {
            "target": target,
            "upper_bound": upper_bound,
            "cp_cov": mean_cp,
            "cp_se": se_cp,
            "cp_width": float(np.mean(width_cp[a])),
            "gauss_cov": mean_g,
            "gauss_width": float(np.mean(width_gauss[a])),
        }
    assert summary[0.10]["cp_cov"] >= 0.90
    return summary


# =====================================================================
# Master Verification Runner
# =====================================================================
def main():
    print("================================================================")
    print("APPENDIX E LIVE VERIFICATION SUITE (NumPy", np.__version__ + ")")
    print("================================================================")

    print("\n--- LISTING E.1: Nadaraya (1964) vs. Softmax Attention ---")
    e1_rows, max_sph, max_raw = verify_listing_e1()
    for n, m, d, dv, es, er in e1_rows:
        print(
            f"  Shape ({n:3d},{m:3d},{d:3d},{dv:3d}) | "
            f"Spherical RBF max_err={es:.3e} | ExpKernel max_err={er:.3e}"
        )
    print(f"  Global max_abs_err: sphere={max_sph:.3e}, exp={max_raw:.3e}")

    print("\n--- LISTING E.2: Brusentsov (1958) Setun & BitNet b1.58 ---")
    e2_rows = verify_listing_e2()
    print("  Bijection & negation verified on [-10000, +10000]: 0 errors")
    print("  Ripple adder verified on 5000 random signed pairs: 0 errors")
    print(f"  Information density: log2(3) = {math.log2(3):.6f} bits/trit")
    for m, k, n, gam, zf, aerr, rf, cs in e2_rows:
        print(
            f"  ({m:2d}x{k:3d})@({k:3d}x{n:3d}) | gamma={gam:.5f} | "
            f"zero={zf*100:.2f}% | addsub_err={aerr:.2e} | "
            f"rel_frob={rf:.4f} | cos_sim={cs:.5f}"
        )

    print("\n--- LISTING E.3: Ivakhnenko (1965-1968) Deep GMDH ---")
    e3_rows = verify_listing_e3()
    for name, deg, npairs, tr, va, te in e3_rows:
        print(
            f"  {name:14s} | deg={deg:2d} | pairs={npairs:2d} | "
            f"Train={tr:.4f} | Val={va:.4f} | Test={te:.4f}"
        )

    print("\n--- LISTING E.4: Polyak (1964) vs. Nesterov (1983) vs. GD ---")
    e4 = run_quadratic_optimizers(dim=50, kappa=1000.0, tol=1e-8)
    gd_it = e4["GD"][0]
    for name, (it, res, alpha, beta) in e4.items():
        spd = gd_it / it if it > 0 else 0.0
        print(
            f"  {name:13s} | iters={it:5d} | speedup={spd:5.2f}x | "
            f"rel_grad={res:.3e} | alpha={alpha:.5f} | beta={beta:.5f}"
        )

    print("\n--- LISTING E.5: Tsetlin (1961) & Yakubovich (1968) RL ---")
    t_rows, yak = verify_listing_e5()
    for n, ex, emp, rew in t_rows:
        print(
            f"  Tsetlin L_{{2*{n:2d},2}} | exact P_opt={ex:.5f} | "
            f"emp P_opt={emp:.5f} | mean_reward={rew:.5f}"
        )
    print(
        f"  Yakubovich Grasshopper (d=6, T=5000): roi_updates={yak['updates']}, "
        f"pain_events={yak['pain_events']}, "
        f"last_pain_step={yak['last_pain_step']}, "
        f"last_update_step={yak['last_update_step']}, "
        f"post_conv_reward={yak['post_conv_reward_rate']:.5f}, "
        f"overall_reward={yak['overall_reward_rate']:.5f}, "
        f"cos_align={yak['cosine_alignment']:.5f}"
    )

    print("\n--- LISTING E.6: Weisfeiler & Leman (1968) 1-WL ---")
    e6 = verify_listing_e6()
    for name, info in e6.items():
        print(
            f"  {name:14s} | deg={info['deg_seq']} | iters={info['iters']} | "
            f"classes={info['n_classes']} | hist={info['final_hist']}"
        )

    print("\n--- LISTING E.7: Stratonovich (1959) vs. Kalman (1960) ---")
    e7 = verify_listing_e7()
    print(
        f"  30 trials x T={e7['T']} | "
        f"Stratonovich RMSE={e7['strat_mean']:.4f} +/- {e7['strat_std']:.4f} | "
        f"EKF RMSE={e7['ekf_mean']:.4f} +/- {e7['ekf_std']:.4f} | "
        f"Linear KF RMSE={e7['kf_mean']:.4f} +/- {e7['kf_std']:.4f}"
    )
    print(
        f"  Stratonovich win rate: {e7['strat_wins_vs_ekf']}/30 vs EKF, "
        f"{e7['strat_wins_vs_kf']}/30 vs Linear KF"
    )

    print("\n--- LISTING E.8: Vovk-Gammerman-Shafer Split Conformal ---")
    e8 = verify_listing_e8(n_trials=500, n_train=300, n_cal=150, n_test=200)
    for a, d in e8.items():
        print(
            f"  alpha={a:.2f} | target=[{d['target']:.4f}, {d['upper_bound']:.4f}) | "
            f"CP cov={d['cp_cov']:.4f} (+/-{d['cp_se']:.4f}), width={d['cp_width']:.3f} | "
            f"Gauss-MAD cov={d['gauss_cov']:.4f}, width={d['gauss_width']:.3f}"
        )

    print("\n--- LISTING E.9: Beda-Korolev-Sukhikh-Frolova (1959, BESM / JPRS 2696) Autodiff ---")
    e9 = verify_listing_e9()
    print(
        f"  BESM graph f(a,b,x)=a+b+sin(sqrt(x)) on 200 pts | "
        f"max_abs_err(df/dx)={e9['max_err_besm']:.3e} | "
        f"nested 6-op graph max_abs_err={e9['max_err_nested']:.3e}"
    )

    print("\n--- LISTING E.10: Galushkin (1974, p. 185) Surrogate Gradient vs. SpikingJelly ATan ---")
    e10 = verify_listing_e10()
    print(
        f"  20,001-pt grid (alpha=2.0, B=pi): max_float64_diff={e10['max_grid_diff']:.3e} | "
        f"Hard-Heaviside XOR convergence: {e10['xor_wins']}/20 seeds (mean_acc={e10['xor_acc']*100:.1f}%)"
    )

    print("\n--- LISTING E.11: Aizerman-Braverman-Rozonoer (1964, IPU) Kernel Trick ---")
    e11 = verify_listing_e11()
    print(
        f"  Primal vs Dual quadratic potential kernel max_err={e11['primal_dual_err']:.3e} | "
        f"Concentric circles test acc: Linear={e11['lin_acc']*100:.1f}% vs Aizerman Kernel={e11['ker_acc']*100:.1f}%"
    )

    print("\n--- LISTING E.12: Krasulina (1969/70, Leningrad) Online PCA vs. Oja (1982) ---")
    e12 = verify_listing_e12()
    print(
        f"  d=12, T=8000 | Krasulina (1969/70) |cos|={e12['kras_cos']:.5f} | "
        f"Oja (1982) |cos|={e12['oja_cos']:.5f}"
    )


# =====================================================================
# Listing E.9: Beda, Korolev, Sukhikh & Frolova (1959, BESM / JPRS 2696)
# =====================================================================
def verify_listing_e9():
    """Verify 1959 BESM three-address computation graph + backward elimination."""
    rng = np.random.default_rng(1959)
    a = rng.uniform(-2.0, 2.0, 200)
    b = rng.uniform(-2.0, 2.0, 200)
    x = rng.uniform(0.2, 5.0, 200)

    # Exact BESM JPRS 2696 p.1-2 example: f(a,b,x) = a + b + sin(sqrt(x))
    # Forward 3-address pairs: u4=sqrt(x), u3=sin(u4), u2=a+b, u1=u2+u3
    u4 = np.sqrt(x)
    u3 = np.sin(u4)
    u2 = a + b
    u1 = u2 + u3
    # Step 2-3: backward elimination from output u1
    du1 = np.ones_like(u1)
    du3 = du1 * 1.0
    du4 = du3 * np.cos(u4)
    dx_besm = du4 * (0.5 / np.sqrt(x))
    dx_exact = np.cos(np.sqrt(x)) / (2.0 * np.sqrt(x))
    max_err_besm = float(np.max(np.abs(dx_besm - dx_exact)))

    # Deeper 6-op graph: g(x) = exp(sin(x^2)) * log(1 + x^2)
    v1 = x * x
    v2 = np.sin(v1)
    v3 = np.exp(v2)
    v4 = 1.0 + v1
    v5 = np.log(v4)
    v6 = v3 * v5
    dv6 = np.ones_like(v6)
    dv3 = dv6 * v5
    dv5 = dv6 * v3
    dv4 = dv5 / v4
    dv2 = dv3 * v3
    dv1 = dv2 * np.cos(v1) + dv4
    dx_nested = dv1 * (2.0 * x)
    dx_nested_exact = (
        np.exp(np.sin(x**2)) * np.cos(x**2) * 2.0 * x * np.log(1.0 + x**2)
        + np.exp(np.sin(x**2)) * (2.0 * x / (1.0 + x**2))
    )
    max_err_nested = float(np.max(np.abs(dx_nested - dx_nested_exact)))
    assert max_err_besm < 1e-15
    assert max_err_nested < 1e-13
    return {"max_err_besm": max_err_besm, "max_err_nested": max_err_nested}


# =====================================================================
# Listing E.10: Galushkin (1974, p. 185) Surrogate Gradient vs. SpikingJelly
# =====================================================================
def verify_listing_e10():
    """Verify Galushkin (1974) arctan/Lorentzian surrogate gradient == SpikingJelly ATan."""
    u = np.linspace(-10.0, 10.0, 20001)
    alpha = 2.0
    B = (math.pi / 2.0) * alpha  # B = pi at SpikingJelly default alpha=2.0
    # Galushkin (1974, p. 185): d/du [0.5 + (1/pi)*arctan(B*u)] = (B/pi)/(1 + (B*u)^2)
    grad_galushkin = (B / math.pi) / (1.0 + (B * u) ** 2)
    # SpikingJelly ATan surrogate: (alpha/2) / (1 + (pi/2 * alpha * u)^2)
    grad_spikingjelly = (alpha / 2.0) / (1.0 + ((math.pi / 2.0) * alpha * u) ** 2)
    max_grid_diff = float(np.max(np.abs(grad_galushkin - grad_spikingjelly)))
    assert max_grid_diff == 0.0

    # Train 2-4-1 hard-Heaviside MLP on XOR across 20 seeds using Galushkin's 1974 kernel
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    Y = np.array([[0.0], [1.0], [1.0], [0.0]])
    wins = 0
    accs = []
    for seed in range(20):
        rng = np.random.default_rng(1974 + seed)
        W1 = rng.normal(0.0, 1.0, (2, 6))
        b1 = np.zeros((1, 6))
        W2 = rng.normal(0.0, 1.0, (6, 1))
        b2 = np.zeros((1, 1))
        for _ in range(800):
            z1 = X @ W1 + b1
            h1 = (z1 >= 0.0).astype(np.float64)  # Hard binary Heaviside forward!
            z2 = h1 @ W2 + b2
            yhat = (z2 >= 0.0).astype(np.float64)
            err = yhat - Y
            if np.all(err == 0.0):
                break
            g2 = err * ((B / math.pi) / (1.0 + (B * z2) ** 2))
            g1 = (g2 @ W2.T) * ((B / math.pi) / (1.0 + (B * z1) ** 2))
            W2 -= 0.4 * (h1.T @ g2)
            b2 -= 0.4 * np.sum(g2, axis=0, keepdims=True)
            W1 -= 0.4 * (X.T @ g1)
            b1 -= 0.4 * np.sum(g1, axis=0, keepdims=True)
        acc = float(np.mean((( (X @ W1 + b1) >= 0.0 ).astype(np.float64) @ W2 + b2 >= 0.0) == Y))
        accs.append(acc)
        if acc == 1.0:
            wins += 1
    assert wins == 20
    return {"max_grid_diff": max_grid_diff, "xor_wins": wins, "xor_acc": float(np.mean(accs))}


# =====================================================================
# Listing E.11: Aizerman, Braverman & Rozonoer (1964, Moscow IPU) Kernel Trick
# =====================================================================
def verify_listing_e11():
    """Verify exact primal-dual potential kernel identity & nonlinear circle separation."""
    rng = np.random.default_rng(1964)
    X = rng.normal(0.0, 1.0, (40, 2))
    # Explicit feature map phi(x) = [1, sqrt(2)*x1, sqrt(2)*x2, x1^2, sqrt(2)*x1*x2, x2^2]
    Phi = np.column_stack([
        np.ones(len(X)),
        math.sqrt(2.0) * X[:, 0],
        math.sqrt(2.0) * X[:, 1],
        X[:, 0] ** 2,
        math.sqrt(2.0) * X[:, 0] * X[:, 1],
        X[:, 1] ** 2,
    ])
    K_primal = Phi @ Phi.T
    K_dual = (1.0 + X @ X.T) ** 2
    primal_dual_err = float(np.max(np.abs(K_primal - K_dual)))
    assert primal_dual_err < 1e-13

    # Concentric circles: y=+1 for r < 1.0, y=-1 for r > 1.4
    n = 300
    ang = rng.uniform(0.0, 2.0 * math.pi, n)
    r = np.where(np.arange(n) < n // 2, rng.normal(0.65, 0.12, n), rng.normal(1.65, 0.12, n))
    Xc = np.column_stack([r * np.cos(ang), r * np.sin(ang)])
    yc = np.where(np.arange(n) < n // 2, 1.0, -1.0)
    perm = rng.permutation(n)
    Xc, yc = Xc[perm], yc[perm]
    X_tr, y_tr, X_te, y_te = Xc[:200], yc[:200], Xc[200:], yc[200:]

    # Linear perceptron baseline
    w = np.zeros(3)
    X_tr_b = np.column_stack([np.ones(len(X_tr)), X_tr])
    X_te_b = np.column_stack([np.ones(len(X_te)), X_te])
    for _ in range(15):
        for xi, yi in zip(X_tr_b, y_tr):
            if yi * float(w @ xi) <= 0.0:
                w += yi * xi
    lin_acc = float(np.mean(np.sign(X_te_b @ w) == y_te))

    # Aizerman-Braverman-Rozonoer (1964) dual potential-function perceptron
    K_tr = (1.0 + X_tr @ X_tr.T) ** 2
    alpha_c = np.zeros(len(X_tr))
    for _ in range(40):
        errors = 0
        for i in range(len(X_tr)):
            if y_tr[i] * float(np.dot(alpha_c * y_tr, K_tr[:, i])) <= 0.0:
                alpha_c[i] += 1.0
                errors += 1
        if errors == 0:
            break
    K_te = (1.0 + X_te @ X_tr.T) ** 2
    ker_acc = float(np.mean(np.sign(K_te @ (alpha_c * y_tr)) == y_te))
    assert ker_acc >= 0.99
    return {"primal_dual_err": primal_dual_err, "lin_acc": lin_acc, "ker_acc": ker_acc}


# =====================================================================
# Listing E.12: Krasulina (1969/70, Leningrad) Online PCA vs. Oja (1982)
# =====================================================================
def verify_listing_e12():
    """Verify Krasulina (1969/70) stochastic PCA matches exact top eigenvector & Oja (1982)."""
    rng = np.random.default_rng(1970)
    d, T = 12, 8000
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    eigs = np.array([10.0, 3.0, 2.0, 1.5, 1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    Sigma = (Q * eigs) @ Q.T
    v_true = Q[:, 0]
    L_chol = np.linalg.cholesky(Sigma)
    X = rng.standard_normal((T, d)) @ L_chol.T

    w0 = rng.standard_normal(d)
    w0 /= np.linalg.norm(w0)
    wk, wo = w0.copy(), w0.copy()
    for t in range(1, T + 1):
        xt = X[t - 1]
        eta = 0.25 / (t + 25.0)
        # Krasulina (1969/70): Rayleigh-quotient stochastic approximation
        dot_k = float(xt @ wk)
        rq = (dot_k * dot_k) / float(wk @ wk)
        wk = wk + eta * (dot_k * xt - rq * wk)
        wk /= np.linalg.norm(wk)
        # Oja (1982): linearized projection rule
        dot_o = float(xt @ wo)
        wo = wo + eta * dot_o * (xt - dot_o * wo)
        wo /= np.linalg.norm(wo)

    kras_cos = float(abs(wk @ v_true))
    oja_cos = float(abs(wo @ v_true))
    assert kras_cos > 0.995
    assert oja_cos > 0.995
    return {"kras_cos": kras_cos, "oja_cos": oja_cos}


if __name__ == "__main__":
    main()
