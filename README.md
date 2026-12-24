# The Hidden History of Soviet AI — 22 Executable Proofs, Open Datasets & Forensic Citation Audits

[![Verify 22 Proofs](https://github.com/valeman/hiddensovietai/actions/workflows/verify.yml/badge.svg)](https://github.com/valeman/hiddensovietai/actions/workflows/verify.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/valeman/hiddensovietai/blob/main/notebooks/Hidden_Soviet_AI_16_Proofs.ipynb)
[![DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25420505-blue.svg)](https://doi.org/10.5281/zenodo.25420505)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> ### Interactive Web Portal, Book & Offline Scanner
> | Resource | Direct Link |
> |---|---|
> | **322-Page Open Web Book & Expanded Edition** | [hiddensovietai.com/book](https://hiddensovietai.com/book?utm_source=github&utm_medium=readme) |
> | **23-Pillar / 66-Pioneer Offline Soviet AI DNA Scanner** | [hiddensovietai.com/soviet-dna-scanner](https://hiddensovietai.com/soviet-dna-scanner?utm_source=github&utm_medium=readme) |
> | **11-Paper Sakana AI & Fugu Audit (`0/55`)** | [hiddensovietai.com/sakana-ai-soviet-audit](https://hiddensovietai.com/sakana-ai-soviet-audit?utm_source=github&utm_medium=readme) |
> | **Forensic ENF & Pisarenko (1973) Audit** | [hiddensovietai.com/forensic-enf-soviet-dna](https://hiddensovietai.com/forensic-enf-soviet-dna?utm_source=github&utm_medium=readme) |
> | **Stefanyuk (1986) Direct Density-Ratio Priority (`E.22`)** | [hiddensovietai.com/direct-density-ratio-1986-stefanyuk](https://hiddensovietai.com/direct-density-ratio-1986-stefanyuk?utm_source=github&utm_medium=readme) |

Deterministic, zero-dependency Python/NumPy implementations of **22 foundational Soviet machine learning, optimization, information geometry, universal coding, change-point, direct density-ratio, compressed sensing, and control algorithms (1957–2005)** alongside frozen **open JSON/CSV datasets** (92 Cold War U.S. intelligence/translation dossiers, the 40-pillar AI origin attribution ledger, raw OpenAlex citation audits, and verbatim bibliography ledgers) from:

> **Valery Manokhin (2026).** *The Hidden History of Soviet Artificial Intelligence: Seven Verbatim Citation Audits, Declassified Cold War Translations, and a 6-Axis Archival Coverage Framework (1930–1995).* Zenodo Open-Access Preprint. DOI: [`10.5281/zenodo.25420505`](https://doi.org/10.5281/zenodo.25420505)

- **Open-Access Paper (Zenodo):** [zenodo.org/records/25420505](https://zenodo.org/records/25420505)
- **Free 11-Chapter Open Web Book:** [hiddensovietai.com/book](https://hiddensovietai.com/book)
- **92-Dossier Cold War U.S. Intelligence & Translation Vault:** [hiddensovietai.com/what-did-the-west-know](https://hiddensovietai.com/what-did-the-west-know)
- **Interactive Browser Autodiff Lab (1959 BESM-2 vs. 1970 Linnainmaa):** [hiddensovietai.com/who-invented-backpropagation#besm-vs-linnainmaa-demo](https://hiddensovietai.com/who-invented-backpropagation#besm-vs-linnainmaa-demo)
- **Interactive 40-Pillar Attribution Rubric:** [hiddensovietai.com/how-much-of-ai-came-from-ussr](https://hiddensovietai.com/how-much-of-ai-came-from-ussr)
- **Soviet AI DNA Scanner (Web + 100% Offline PDF Mode):** [hiddensovietai.com/soviet-dna-scanner](https://hiddensovietai.com/soviet-dna-scanner)

---

<p align="center">
  <img src="assets/soviet_share_of_ai_40_pillars.png" alt="40-Pillar Soviet AI Attribution Audit" width="100%">
</p>

---

## Quick Start (Runs in < 6 Seconds)

```bash
git clone https://github.com/valeman/hiddensovietai.git
cd hiddensovietai

# 1. Zero dependencies (Python stdlib only): 1959 BESM-2 AD vs. 1970 Linnainmaa
python3 besm_autodiff_1959.py

# 2. Zero dependencies (Python stdlib only): reproduce 40-pillar rubric, Fisher test, Good-Turing & Cold War lags
python3 scripts/reproduce_statistics.py

# 3. Core 12 pure-NumPy proofs (E.1–E.12)
python3 verify_appendix_e.py

# 4. Extended 4 pure-NumPy proofs (E.13–E.16: Schlesinger EM, Chentsov Fisher-Rao, Ershov Hashing, Stratonovich HMM)
python3 scripts/verify_em_chentsov_ershov.py

# 5. Wave 4 Goldmines 5 pure-NumPy proofs (E.17–E.21: Khasminskii, Neimark–Strongin, Fitingof–Krichevsky, Darkhovsky, Kashin)
python3 scripts/verify_wave4_goldmines.py

# 6. Listing E.22 pure-NumPy proof (Stefanyuk 1986 Empirical-CDF Fredholm Direct Density-Ratio Estimation)
python3 scripts/verify_stefanyuk_1986.py

# 7. Offline Soviet AI DNA Scanner (audit any local PDF/TXT/MD/TEX paper or arXiv ID)
python3 scripts/soviet_dna_scanner.py path/to/paper.pdf
python3 scripts/soviet_dna_scanner.py --arxiv 2509.19349
```

Or click **Open in Colab** above to run proofs in your browser with zero local setup, or use the **100% offline browser PDF scanner** at [hiddensovietai.com/soviet-dna-scanner](https://hiddensovietai.com/soviet-dna-scanner).

---

## 22 Deterministic Verification Proofs (`E.1–E.22`)

Every proof uses fixed deterministic seeds and asserts exact algebraic or empirical tolerances on CI (Python 3.11 & 3.12):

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
| **E.9** | L. M. Beda, L. N. Korolev, N. V. Sukhikh & T. S. Frolova (1959, BESM-2, `JPRS 2696`) | 3-address computation-graph AD compiler vs. reverse accumulation | `max_abs_err = 1.110e-16` on `JPRS 2696` pp. 1–2 graph `a + b + sin(sqrt(x))` |
| **E.10** | A. I. Galushkin (1974, Moscow MIPT, p. 185) | Arctan surrogate gradient vs. SpikingJelly `ATan` | `0.000e+00` float64 diff across 20,001 points; `20/20` hard-Heaviside XOR seeds (`100%`) |
| **E.11** | M. A. Aizerman, E. M. Braverman & L. I. Rozonoer (1964, Moscow IPU) | Potential-function kernel trick (primal vs. dual) | Primal-dual error `1.421e-14`; concentric circles `99.0%` vs. `49.0%` linear |
| **E.12** | T. P. Krasulina (1969–70, Leningrad) | Stochastic online PCA vs. Oja's rule (1982) | `|cos| = 0.99977` vs. `0.99977` ($d=12, T=8000$) |
| **E.13** | M. I. Schlesinger (1968, Kiev, *Cybernetics*) | Iterative EM Gaussian mixture separation (pre-Dempster–Laird–Rubin 1977) | Monotonic log-likelihood verified (`-11878.65 → -8187.44`); mean recovery `< 0.035`, weight `< 0.003` |
| **E.14** | N. N. Chentsov (1972, Moscow) | Fisher–Rao metric uniqueness & Markov contraction (information geometry / natural gradient) | Sufficient invariance `1.776e-15` (100 Dirichlet trials); coarse contraction max ratio `0.3925` |
| **E.15** | A. P. Ershov (1957/58, Moscow) | Open-addressing linear-probing hashing (credited by Knuth, TAOCP Vol. 3) | `11,468` keys (`α=0.70`), `0` errors; empirical probes `2.198` vs. Knuth theory `2.166` |
| **E.16** | R. L. Stratonovich (1960, Moscow MSU, SIAM *TPA*) | Finite-state conditional Markov (HMM) posterior filter (pre-Baum–Welch 1966) | Exact brute-force match across `19,683` state paths (`1.887e-15`) |
| **E.17** | R. Z. Khasminskii (1965, Moscow, *Probl. Peredachi Inf.* 1(3):113–117) | Gradient + stochastic diffusion noise global optimization (18 yrs pre-Simulated Annealing 1983, 21 yrs pre-Geman–Hwang 1986) | Deceptive 2D double-well: GD `0/30 (0.0%)` vs. Khasminskii `29/30 (96.7%)` escapes; mean `f(z)` `+1.3267` vs. `-1.2529` (`gap=2.5796`, `repro_diff=0.0`) |
| **E.18** | Yu. I. Neimark & R. G. Strongin (1966, rec. Apr 1965, Gorky, *Avtomat. i Telemekh.*) | Maximum-expected-information-gain Bayesian extremum search (43 yrs pre-Entropy Search 2009–12) | 20 multimodal GP funcs (budget 14): regret `0.0021` vs. Random `0.2220` (`104.9×`) & Grid `0.1146` (`54.1×`); wins `20/20` Random, `19/20` Grid |
| **E.19** | B. M. Fitingof (1966) & R. E. Krichevsky (1968, rec. Jun 1967, Novosibirsk, *Probl. Peredachi Inf.*) | Universal coding & exact Bayesian redundancy law $\frac{k-1}{2n}\log_2 n + O(1/n)$ (10–12 yrs pre-Rissanen MDL 1978) | Sequential vs. closed-form KT `6.629e-14`; exact slopes `0.507 / 1.489 / 3.506` vs. `0.5 / 1.5 / 3.5` ($k=2,4,8$); $n=8000$ excess `6.09 / 16.58 / 35.10` vs. theory `6.09 / 16.61 / 35.07` bits |
| **E.20** | B. S. Darkhovsky (1976, rec. Jul 1974, Moscow, *TVP* 21(1):180–184, `10.1137/1121019`) | Nonparametric retrospective change-point ("disorder") rank U-statistic (3 yrs pre-Pettitt 1979) | Exact match vs. Pettitt (`0.000e+00`); 50 Cauchy-shifted series: Darkhovsky MAE `3.64` (`46/50` within `±10`) vs. CUSUM MAE `35.14` (`13/50`) |
| **E.21** | B. S. Kashin (1977, Moscow Steklov, *Izv. AN SSSR* 41(2):334–351, `10.1070/im1977v011n02abeh001719`) | Random subspace $\ell_1/\ell_2$ section theorem & sparse recovery (compressed sensing ancestor) | 30 Haar subspaces ($N=64, m=32$): mean distortion `2.343` (`[2.253, 2.520]`) vs. coord `8.0`; IRLS sparse recovery ($s=6$, 10/10) `max_abs_err=5.612e-12` |
| **E.22** | A. R. Stefanyuk (1986, rec. Apr 1985, Moscow, *Avtomat. i Telemekh.* No. 9, pp. 53–59, `at6508`, `arXiv = 0`) | Direct density-ratio estimation via empirical-CDF Fredholm integral equation & Tikhonov regularization (21 yrs pre-KLIEP 2007, 27 yrs pre-RuLSIF 2013) | Analytic $g/f$ recovery `r = 0.9875` (var jump) & `0.9760` (moment-matched bimodal), null MAE `0.0610`; synthetic CPD ROC-AUC `1.0000` (var jump) & `0.9522` (bimodal) vs. Mean CUSUM `0.4489` / `0.5289` (`repro_diff=0.0`) |

---

## Visual Evidence & Open Replication Datasets (`data/`)

<p align="center">
  <img src="assets/cold_war_92_dossiers_translation_lag_chart.png" alt="92 Declassified Cold War US Intelligence Dossiers Translation Lag" width="100%">
</p>

<p align="center">
  <img src="assets/kalman_vs_stratonovich_1959_audit.png" alt="Inside the Kalman Filter: Five Soviet Layers and Stratonovich 1959 Proof" width="100%">
</p>

All structured datasets are versioned directly in this repository (click CSV files to browse them interactively in GitHub):

| File | Records | Description |
|---|---|---|
| [`data/soviet_share_40_pillars.csv`](data/soviet_share_40_pillars.csv) / [`.json`](data/soviet_share_40_pillars.json) | 40 pillars | 5-layer attribution rubric (`84.4%` Opt/Control, `65.6%` Neural/Kernels, `50.6%` equal-weighted, `0.0%` Modern DL/Compute) |
| [`data/declassified_us_intel_dossiers_2026.csv`](data/declassified_us_intel_dossiers_2026.csv) / [`.json`](data/declassified_us_intel_dossiers_2026.json) | 88 (+4 baseline = 92) | Declassified CIA FOIA, Commerce JPRS, USAF FTD/DTIC, RAND, and NASA NTRS dossiers with dates, lags, and direct URLs |
| [`data/godfathers_scientific_audit.json`](data/godfathers_scientific_audit.json) | 48 pioneers | Career citation audit across Hinton, LeCun, Bengio (2,104 OpenAlex works) and Schmidhuber (2015, 2022) |
| [`data/LeCun_Bengio_OpenAlex_Raw_Audit_2026-12-14.json`](data/LeCun_Bengio_OpenAlex_Raw_Audit_2026-12-14.json) | Raw audit | Reproducible OpenAlex resolution snapshot (`2026-12-14`) |
| [`audits.json`](audits.json) | 16 audits | Machine-readable summary of verbatim citation audits and numerical benchmarks |

---

## Empirical Attribution Standard

This repository reports only what primary archival documents, dated English translations, and verbatim bibliographies directly verify — without excusing systematic omissions behind a "language barrier" myth that the 92-dossier Cold War translation ledger refutes:

- **English Availability vs. Systematic Omission:** Flagship Soviet breakthroughs circulated in English via cover-to-cover Western scientific society journals (SIAM, ISA/Plenum, AMS, Pergamon), publicly sold U.S. Dept. of Commerce JPRS editions (e.g., `JPRS 2696`, `JPRS 37,803` for `$6.00`), and open RAND reports within a median 7–8 months — yet went systematically uncited across canonical Western AI bibliographies (`0/14` attention papers citing Nadaraya 1964; `35/48` pioneers uncited across 2,104 OpenAlex works of Hinton, LeCun, and Bengio, with Hinton showing the steepest Soviet omission rate; `0/9` Soviet RL pillars in Sutton & Barto 2018; Watkins dropping Dynkin between his 1989 PhD and 1992 paper).
- **1953 Symbolic Differentiation vs. 1959 BESM-2 AD Compiler:** J. F. Nolan (MIT, May 1953) and H. G. Kahrimanian (Temple, May 1953) demonstrated the earliest computer *symbolic* differentiation routines. Beda, Korolev, Sukhikh & Frolova (Moscow, 1959; `JPRS 2696`, June 1960) documented the earliest *program-transformation / 3-address computation-graph AD compiler* emitting compiled numerical derivative code on BESM-2.
- **EM Precursors:** Schlesinger (Kiev, 1968) published an explicit iterative EM mixture algorithm in English 9 years before Dempster–Laird–Rubin (1977), while earlier special cases existed (Newcomb 1886, Hartley 1958, Baum–Welch 1966–70).
- **Independent & Pre-Translation Timelines:** J. MacQueen developed sequential $k$-means independently in 1962–1965 (published 1967), and R. E. Kalman's March 1960 linear filter paper preceded the English SIAM translation of Stratonovich (1959/1960) (though Kolmogorov 1941 predated Kalman by 19 years, and Kalman met Stratonovich face-to-face at the June 1960 Moscow IFAC Congress).
- **Attention Scope:** Listing E.1 proves an algebraic correspondence between Nadaraya's (1964) isotropic Gaussian kernel estimator and scaled dot-product softmax attention specifically under constant-norm keys (e.g., explicit L2 QK-normalization, $h^2 = \sqrt{d_k}$) — not under unnormalized pre-projection LayerNorm/RMSNorm.
- **Classified vs. Public Channels:** `scripts/reproduce_statistics.py` explicitly segregates classified CIA dossiers (declassified in 2018) from publicly circulated translations (Commerce JPRS, SIAM, ISA/Plenum, AMS, open RAND reports).
- **Verified Fair Credits Recorded:** Kipf & Welling (2017) and Bronstein et al. (2021) explicitly credit Weisfeiler–Leman and Gromov; Sutton & Barto (2018) credit Pavlov (1927) and Tsetlin; Knuth (1973) explicitly credits Ershov (1957).

Think a pillar score is wrong or we missed an earlier precursor? Open an issue using our [Challenge / Precursor templates](.github/ISSUE_TEMPLATE) or see [`CONTRIBUTING.md`](CONTRIBUTING.md).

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

## Companion Portals & Open-Source Projects

- **[HiddenSovietAI.com](https://hiddensovietai.com/)** — Interactive 11-chapter archival edition, live AI labs & declassified CIA dossiers
- **[HiddenRussianMath.com](https://hiddenrussianmath.com/)** — 1136–1995 Russian & Soviet mathematics priority audits and 6 live labs
- **[RussianMathBooks.com](https://russianmathbooks.com/)** — Faithful English editions of Kiselev, Popova, Fikhtengol'ts, Gantmacher, Markov & Rachinsky
- **[ConformalPrediction.com](https://conformalprediction.com/)** & **[ConformalBenchmark.org](https://conformalbenchmark.org/)** — Finite-sample uncertainty quantification & live forecasting leaderboards
- **[Valeriy.ai](https://valeriy.ai/)** — Author hub, research papers & bibliography

## License

Code is released under the [MIT License](LICENSE) (`Copyright (c) 2026 Valery Manokhin`). Structured audit datasets (`audits.json`, `data/*`) are released under CC BY 4.0.
