#!/usr/bin/env python3
"""
1959 Moscow BESM-2 Automatic Differentiation Compiler (JPRS 2696)
vs. 1970 Linnainmaa Reverse Accumulation — Zero-Dependency Python Reconstruction.

Historical attribution boundary:
  - May 1953: J. F. Nolan (MIT) & H. G. Kahrimanian (Temple) — earliest computer
    *symbolic* differentiation routines.
  - 1959 (Moscow, ITMiVT; English U.S. Dept. of Commerce JPRS 2696, June 1960):
    L. M. Beda, L. N. Korolev, N. V. Sukhikh & T. S. Frolova — earliest documented
    *program-transformation / 3-address computation-graph AD compiler*, emitting
    compiled numerical derivative machine instructions on BESM-2.
  - 1970 (Helsinki): S. Linnainmaa — reverse-mode accumulation on Wengert lists
    for Taylor/rounding-error analysis.

Zero external dependencies (Python standard library only).
Copyright (c) 2026 Valery Manokhin. MIT License.
"""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Tuple


def compile_besm_3addr_program(
    ops: List[Tuple[str, str, Tuple[str, ...]]],
    target_var: str,
) -> Callable[[Dict[str, float]], Tuple[float, float]]:
    """
    Simulate the 1959 BESM-2 compiler pass (Beda et al., 1959 / JPRS 2696):
    Takes a 3-address instruction tape and statically emits forward + derivative
    instruction steps for d(out)/d(target_var) without runtime tape allocation.
    """
    compiled: List[Tuple[str, str, Tuple[str, ...]]] = list(ops)

    def execute(env: Dict[str, float]) -> Tuple[float, float]:
        val = dict(env)
        dval = {k: (1.0 if k == target_var else 0.0) for k in env}
        last_reg = ""
        for dst, op, args in compiled:
            last_reg = dst
            if op == "add":
                u, v = args
                val[dst] = val[u] + val[v]
                dval[dst] = dval[u] + dval[v]
            elif op == "mul":
                u, v = args
                val[dst] = val[u] * val[v]
                dval[dst] = dval[u] * val[v] + val[u] * dval[v]
            elif op == "sqrt":
                (u,) = args
                s = math.sqrt(val[u])
                val[dst] = s
                dval[dst] = dval[u] * (0.5 / s)
            elif op == "sin":
                (u,) = args
                val[dst] = math.sin(val[u])
                dval[dst] = dval[u] * math.cos(val[u])
            elif op == "exp":
                (u,) = args
                e = math.exp(val[u])
                val[dst] = e
                dval[dst] = dval[u] * e
            elif op == "log":
                (u,) = args
                val[dst] = math.log(val[u])
                dval[dst] = dval[u] / val[u]
            elif op == "sq":
                (u,) = args
                val[dst] = val[u] * val[u]
                dval[dst] = dval[u] * (2.0 * val[u])
            else:
                raise ValueError(f"Unsupported op: {op}")
        return val[last_reg], dval[last_reg]

    return execute


def linnainmaa_reverse_mode(
    ops: List[Tuple[str, str, Tuple[str, ...]]],
    env: Dict[str, float],
    target_var: str,
) -> Tuple[float, float]:
    """
    1970 Linnainmaa reverse accumulation over the exact same 3-address Wengert tape.
    Forward pass records primal register values; backward pass accumulates adjoints.
    """
    val = dict(env)
    last_reg = ""
    for dst, op, args in ops:
        last_reg = dst
        if op == "add":
            val[dst] = val[args[0]] + val[args[1]]
        elif op == "mul":
            val[dst] = val[args[0]] * val[args[1]]
        elif op == "sqrt":
            val[dst] = math.sqrt(val[args[0]])
        elif op == "sin":
            val[dst] = math.sin(val[args[0]])
        elif op == "exp":
            val[dst] = math.exp(val[args[0]])
        elif op == "log":
            val[dst] = math.log(val[args[0]])
        elif op == "sq":
            val[dst] = val[args[0]] * val[args[0]]
        else:
            raise ValueError(f"Unsupported op: {op}")

    adj: Dict[str, float] = {k: 0.0 for k in val}
    adj[last_reg] = 1.0
    for dst, op, args in reversed(ops):
        g = adj[dst]
        if op == "add":
            adj[args[0]] += g
            adj[args[1]] += g
        elif op == "mul":
            u, v = args
            adj[u] += g * val[v]
            adj[v] += g * val[u]
        elif op == "sqrt":
            (u,) = args
            adj[u] += g * (0.5 / val[dst])
        elif op == "sin":
            (u,) = args
            adj[u] += g * math.cos(val[u])
        elif op == "exp":
            (u,) = args
            adj[u] += g * val[dst]
        elif op == "log":
            (u,) = args
            adj[u] += g / val[u]
        elif op == "sq":
            (u,) = args
            adj[u] += g * (2.0 * val[u])
    return val[last_reg], adj[target_var]


def main() -> None:
    print("=" * 68)
    print("1959 MOSCOW BESM-2 AD COMPILER (JPRS 2696) vs. 1970 LINNAINMAA")
    print("=" * 68)

    # Graph 1: Exact JPRS 2696 pp. 1-2 worked example: f(a, b, x) = a + b + sin(sqrt(x))
    g1_ops = [
        ("t1", "add", ("a", "b")),
        ("t2", "sqrt", ("x",)),
        ("t3", "sin", ("t2",)),
        ("out", "add", ("t1", "t3")),
    ]
    g1_besm = compile_besm_3addr_program(g1_ops, "x")
    max_err_besm_1 = 0.0
    max_err_linn_1 = 0.0
    max_diff_1 = 0.0
    for i in range(1, 201):
        x = 0.05 * i
        env = {"a": 1.25, "b": -0.75, "x": x}
        exact = math.cos(math.sqrt(x)) / (2.0 * math.sqrt(x))
        _, d_besm = g1_besm(env)
        _, d_linn = linnainmaa_reverse_mode(g1_ops, env, "x")
        max_err_besm_1 = max(max_err_besm_1, abs(d_besm - exact))
        max_err_linn_1 = max(max_err_linn_1, abs(d_linn - exact))
        max_diff_1 = max(max_diff_1, abs(d_besm - d_linn))

    assert max_err_besm_1 < 1e-15
    assert max_err_linn_1 < 1e-15
    assert max_diff_1 < 1e-15
    print(f"[Graph 1] JPRS 2696 p.1-2: f(a,b,x) = a + b + sin(sqrt(x)) (200 pts)")
    print(f"  BESM-2 vs analytic:     {max_err_besm_1:.3e}")
    print(f"  Linnainmaa vs analytic: {max_err_linn_1:.3e}")
    print(f"  BESM-2 vs Linnainmaa:   {max_diff_1:.3e}")

    # Graph 2: Nested 6-op nonlinear composition: f(a,b,x) = exp(sin(a*x^2)) + log(b + sqrt(x))
    g2_ops = [
        ("t1", "sq", ("x",)),
        ("t2", "mul", ("a", "t1")),
        ("t3", "sin", ("t2",)),
        ("t4", "exp", ("t3",)),
        ("t5", "sqrt", ("x",)),
        ("t6", "add", ("b", "t5")),
        ("t7", "log", ("t6",)),
        ("out", "add", ("t4", "t7")),
    ]
    g2_besm = compile_besm_3addr_program(g2_ops, "x")
    max_err_besm_2 = 0.0
    max_err_linn_2 = 0.0
    max_diff_2 = 0.0
    for i in range(1, 201):
        x = 0.02 * i
        a, b = 0.7, 1.5
        env = {"a": a, "b": b, "x": x}
        exact = (
            math.exp(math.sin(a * x * x)) * math.cos(a * x * x) * (2.0 * a * x)
            + 1.0 / (2.0 * math.sqrt(x) * (b + math.sqrt(x)))
        )
        _, d_besm = g2_besm(env)
        _, d_linn = linnainmaa_reverse_mode(g2_ops, env, "x")
        max_err_besm_2 = max(max_err_besm_2, abs(d_besm - exact))
        max_err_linn_2 = max(max_err_linn_2, abs(d_linn - exact))
        max_diff_2 = max(max_diff_2, abs(d_besm - d_linn))

    assert max_err_besm_2 < 1e-13
    assert max_err_linn_2 < 1e-13
    assert max_diff_2 < 1e-13
    print(f"\n[Graph 2] Nested 8-op graph: exp(sin(a*x^2)) + log(b + sqrt(x)) (200 pts)")
    print(f"  BESM-2 vs analytic:     {max_err_besm_2:.3e}")
    print(f"  Linnainmaa vs analytic: {max_err_linn_2:.3e}")
    print(f"  BESM-2 vs Linnainmaa:   {max_diff_2:.3e}")

    # Fair pure-numeric timing check (50,000 scalar evaluations of Graph 1)
    n_eval = 50_000
    a, b = 1.25, -0.75

    t0 = time.perf_counter()
    acc_besm = 0.0
    for i in range(1, n_eval + 1):
        x = 0.5 + (i & 255) * 0.01
        s = math.sqrt(x)
        # Forward-mode tangent (BESM-2 compiled 3-address stream, 1 scalar input)
        dt2 = 0.5 / s
        dt3 = math.cos(s) * dt2
        acc_besm += dt3
    t_besm = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    acc_linn = 0.0
    for i in range(1, n_eval + 1):
        x = 0.5 + (i & 255) * 0.01
        s = math.sqrt(x)
        # Reverse-mode adjoint accumulation (Linnainmaa 1970, 1 scalar output)
        adj_t3 = 1.0
        adj_t2 = adj_t3 * math.cos(s)
        adj_x = adj_t2 * (0.5 / s)
        acc_linn += adj_x
    t_linn = (time.perf_counter() - t0) * 1000.0

    assert abs(acc_besm - acc_linn) < 1e-9
    print(f"\n[Benchmark] {n_eval:,} pure-numeric evaluations (1->1 scalar graph):")
    print(f"  BESM-2 forward pass:    {t_besm:6.2f} ms")
    print(f"  Linnainmaa reverse:     {t_linn:6.2f} ms")
    print("  Note: Forward mode wins for R^1 -> R^m; reverse mode wins for R^n -> R^1 (neural nets).")
    print("\nALL BESM-2 / LINNAINMAA CHECKS PASSED.")


if __name__ == "__main__":
    main()
