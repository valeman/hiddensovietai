# The Hidden History of Soviet AI — Executable Proofs & Forensic Audit Suite

[![Verify Proofs](https://github.com/valeman/hiddensovietai/actions/workflows/verify.yml/badge.svg)](https://github.com/valeman/hiddensovietai/actions/workflows/verify.yml)
[![DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25420505-blue.svg)](https://doi.org/10.5281/zenodo.25420505)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Deterministic, zero-dependency Python/NumPy implementations of **12 foundational Soviet machine learning, optimization, and control algorithms (1958–2005)** alongside the **verbatim citation audit ledger (`audits.json`)** from:

> **Valery Manokhin (2026).** *The Hidden History of Soviet Artificial Intelligence: Seven Verbatim Citation Audits, Declassified Cold War Translations, and a 6-Axis Archival Coverage Framework (1930–1995).* Zenodo Open-Access Preprint. DOI: [`10.5281/zenodo.25420505`](https://doi.org/10.5281/zenodo.25420505)

- **Open-Access Paper (Zenodo):** [zenodo.org/records/25420505](https://zenodo.org/records/25420505)
- **Free 11-Chapter Open Web Book:** [hiddensovietai.com/book](https://hiddensovietai.com/book)
- **92-Dossier Cold War U.S. Intelligence & Translation Ledger:** [hiddensovietai.com/what-did-the-west-know](https://hiddensovietai.com/what-did-the-west-know)
- **Interactive Browser Autodiff Lab (1959 BESM-2 vs. 1970 Linnainmaa):** [hiddensovietai.com/who-invented-backpropagation#besm-vs-linnainmaa-demo](https://hiddensovietai.com/who-invented-backpropagation#besm-vs-linnainmaa-demo)
- **Interactive 40-Pillar Attribution Rubric:** [hiddensovietai.com/how-much-of-ai-came-from-ussr](https://hiddensovietai.com/how-much-of-ai-came-from-ussr)

---

## Quick Start (Runs in < 2 Seconds)

```bash
git clone https://github.com/valeman/hiddensovietai.git
cd hiddensovietai

# 1. Zero-dependency (Python stdlib only): 1959 BESM-2 AD compiler vs. 1970 Linnainmaa
python3 besm_autodiff_1959.py

# 2. Full 12-algorithm verification suite (requires only numpy)
python3 verify_appendix_e.py
```

---

## 12 Deterministic Verification Proofs (`verify_appendix_e.py`)

Every listing runs with fixed deterministic seeds and asserts exact algebraic or empirical tolerances (verified on Python 3.11+ / NumPy 2.x):

| Listing | Soviet Primary Source (Year, City) | Modern Counterpart / Benchmark | Verified Live Result |
|---|---|---|---|
| **E.1** | E. A. Nadaraya (1964, Tbilisi) | Scaled dot-product softmax attention (constant-norm keys, $h^2=\sqrt{d_k}$) | Max error `3.331e-16` (spherical RBF), `9.992e-16` (exp kernel) |
| **E.2** | N. P. Brusentsov (1958, Moscow MSU) | Setun balanced ternary `{-1,0,+1}` & BitNet `b1.58` matmul | `0` bijection/adder errors on `[-10000, +10000]`; `1.584963` bits/trit; `cos_sim = 0.892` |
| **E.3** | A. G. Ivakhnenko & V. G. Lapa (1965–68, Kiev) | Deep polynomial GMDH multilayer network | Test RMSE `1.1874` (OLS) → `0.3633` (Layer 3, deg 8) |
| **E.4** | B. T. Polyak (1964, Moscow IPU) & Yu. Nesterov (1983) | Heavy-Ball Momentum & NAG vs. Gradient Descent | `22.98×` (Polyak: 385 iters) & `19.97×` (NAG: 443) vs. GD (8,848) |
| **E.5** | M. L. Tsetlin (1961) & V. A. Yakubovich (1968, Leningrad) | Learning automata $L_{2n,2}$ & Grasshopper adaptive RL | $L_{24,2}$ $P_{\text{opt}} = 1.00000$; Grasshopper post-convergence reward `1.00000` |
| **E.6** | B. Weisfeiler & A. Leman (1968, Moscow) | 1-WL color refinement (GNN expressivity ceiling) | Distinguishes non-isomorphic `G_A`/`G_B`; reproduces `C_6` vs. `K_3+K_3` 1-WL ceiling |
| **E.7** | R. L. Stratonovich (1959, Moscow MSU) | Nonlinear Markov grid filter vs. EKF & Linear KF (Kalman 1960) | **30/30 wins** vs. EKF (`4.59` vs. `22.14` RMSE) & **30/30** vs. Linear KF (`12.91`) |
| **E.8** | V. Vovk, A. Gammerman & G. Shafer (1999–2005) | Split Conformal Prediction distribution-free coverage | Empirical coverage `0.8007` / `0.9005` / `0.9540` vs. miscalibrated Gauss-MAD `0.7395` / `0.8185` / `0.8634` |
| **E.9** | L. M. Beda, L. N. Korolev, N. V. Sukhikh & T. S. Frolova (1959, Moscow BESM-2, `JPRS 2696`) | 3-address computation-graph AD compiler vs. reverse accumulation | `max_abs_err = 1.110e-16` on `JPRS 2696` pp. 1–2 graph `a + b + sin(sqrt(x))` |
| **E.10** | A. I. Galushkin (1974, Moscow MIPT, p. 185) | Arctan surrogate gradient vs. SpikingJelly `ATan` | `0.000e+00` float64 diff across 20,001 points; `20/20` hard-Heaviside XOR seeds (`100%`) |
| **E.11** | M. A. Aizerman, E. M. Braverman & L. I. Rozonoer (1964, Moscow IPU) | Potential-function kernel trick (primal vs. dual) | Primal-dual error `1.421e-14`; concentric circles `99.0%` vs. `49.0%` linear |
| **E.12** | T. P. Krasulina (1969–70, Leningrad) | Stochastic online PCA vs. Oja's rule (1982) | `|cos| = 0.99977` vs. `0.99977` ($d=12, T=8000$) |

---

## Forensic Citation Audits & Primary Documentary Evidence (`audits.json`)

The companion ledger [`audits.json`](audits.json) summarizes verbatim full-text citation audits and primary Cold War documentary records explored in detail on [hiddensovietai.com](https://hiddensovietai.com/):

- **Cold War Translation Infrastructure:** 92 declassified U.S. Intelligence, Commerce JPRS, USAF FTD/DTIC, RAND, NASA NTRS, and cover-to-cover Western scientific society dossiers (SIAM, ISA/Plenum, AMS, Pergamon). Across publicly circulated translated originals, median English availability lag was **7.0 months** (e.g., `JPRS 2696` published June 1960; `JPRS 37,803` sold publicly by the U.S. Dept. of Commerce for $6.00 in September 1966).
- **Selected Verbatim Citation Audits:**
  - **Attention & Kernels:** 0/14 landmark attention papers (2013–2021, 938,165 chars) cited Nadaraya (1964) or Aizerman et al. (1964) — [Interactive Audit](https://hiddensovietai.com/nadaraya-transformer-math)
  - **Reinforcement Learning & Q-Learning:** 0/9 Soviet RL pillars across 548 pages of Sutton & Barto (2018); Watkins (1989) PhD cited Dynkin (`1/63`, dropping Moscow co-author Yushkevich on p. 230) and Watkins & Dayan (1992) dropped it (`0/14`) — [RL Audit](https://hiddensovietai.com/who-invented-reinforcement-learning) · [Q-Learning Audit](https://hiddensovietai.com/who-invented-q-learning)
  - **EM, Information Geometry & Hashing:** Mikhail Schlesinger (Kiev, 1968, EM in English 9 years before Dempster–Laird–Rubin), N. N. Chentsov (1972, Fisher metric uniqueness), A. P. Ershov (1957/58, hashing credited by Knuth), and R. L. Stratonovich (1960, finite-state HMM filtering) — [Audit Track](https://hiddensovietai.com/who-invented-em-algorithm)
  - **Associative Memory / Hopfield Networks:** Classical precursors (Amari 1972, Nakano 1972, Little 1974, Pastur & Figotin 1977–78 in Kharkov) and modern naming (Krotov & Hopfield 2016 → Ramsauer & Hochreiter 2021) — [Audit Track](https://hiddensovietai.com/who-invented-hopfield-networks)
  - **Deep Learning Historiography:** 37/50 Soviet pioneers omitted in Schmidhuber (2015, 2022); 35/48 uncited across 2,104 OpenAlex works of Hinton, LeCun, and Bengio.

---

## Historical Fairness & Attribution Boundaries

This repository strictly separates **publication priority**, **algebraic correspondence**, **public English circulation**, and **bibliographic credit** — and explicitly distinguishes structural Cold War network disconnection from personal misconduct:

- **1953 Symbolic Differentiation vs. 1959 BESM-2 AD Compiler:** J. F. Nolan (MIT, May 1953) and H. G. Kahrimanian (Temple, May 1953) demonstrated the earliest computer *symbolic* differentiation routines. Beda, Korolev, Sukhikh & Frolova (Moscow, 1959; `JPRS 2696`, June 1960) documented the earliest *program-transformation / 3-address computation-graph AD compiler* emitting compiled numerical derivative code on BESM-2.
- **EM Precursors:** Schlesinger (Kiev, 1968) published an explicit EM-style mixture algorithm in English 9 years before Dempster–Laird–Rubin (1977), while earlier special cases existed (Newcomb 1886, Hartley 1958, Baum–Welch 1966–70).
- **Independent Discovery:** J. MacQueen developed sequential $k$-means independently in 1962–1965 (published 1967), and R. E. Kalman's March 1960 linear filter paper preceded the English SIAM translation of Stratonovich (1959/1960).
- **Attention Scope:** Listing E.1 proves an algebraic correspondence between Nadaraya's (1964) isotropic Gaussian kernel estimator and scaled dot-product softmax attention specifically under constant-norm keys (e.g., explicit L2 QK-normalization, $h^2 = \sqrt{d_k}$) — not under unnormalized pre-projection LayerNorm/RMSNorm.
- **Fair Credits Recorded:** Kipf & Welling (2017) and Bronstein et al. (2021) explicitly credit Weisfeiler–Leman and Gromov; Sutton & Barto (2018) credit Pavlov (1927) and Tsetlin; Knuth (1973) explicitly credits Ershov (1957).

---

## Repository Contents

| File | Description |
|---|---|
| [`verify_appendix_e.py`](verify_appendix_e.py) | All 12 pure-NumPy algorithmic verifications (E.1–E.12), deterministic seeds |
| [`besm_autodiff_1959.py`](besm_autodiff_1959.py) | Standalone stdlib-only Python reconstruction & benchmark of 1959 BESM-2 AD vs. 1970 Linnainmaa |
| [`audits.json`](audits.json) | Machine-readable ledger of 16 forensic citation audits and numerical benchmarks |
| [`citation.bib`](citation.bib) | BibTeX entries for the Zenodo preprint (`10.5281/zenodo.25420505`) and Open Web Book |
| [`CITATION.cff`](CITATION.cff) | GitHub native citation metadata |

---

## Citation

```bibtex
@misc{manokhin2026hiddensovietai_preprint,
  author       = {Manokhin, Valery},
  title        = {The Hidden History of Soviet Artificial Intelligence: Seven Verbatim Citation Audits, Declassified Cold War Translations, and a 6-Axis Archival Coverage Framework (1930--1995)},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {1.0},
  doi          = {10.5281/zenodo.25420505},
  url          = {https://zenodo.org/records/25420505}
}
```

## License

Code is released under the [MIT License](LICENSE) (`Copyright (c) 2026 Valery Manokhin`). Structured audit data (`audits.json`) is released under CC BY 4.0.
