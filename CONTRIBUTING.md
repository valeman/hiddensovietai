# Contributing & Challenging Findings

This repository is designed to be **falsifiable**. Corrections, earlier Western or Soviet precursors, counter-examples to any of the 16 proofs, and challenges to any row of the 40-pillar attribution ledger are explicitly welcome.

## Standards for Pull Requests & Issues
1. **Primary Sources Only:** Every historical priority or citation claim must include an exact primary bibliographic reference (author, year, journal/monograph, page/equation number, and DOI/URL/scan locator when available).
2. **Strict Primary-Evidence Standard:**
   - Separate *publication priority*, *algebraic equivalence*, *dated public English circulation*, and *explicit bibliographic credit*.
   - Ground every omission or credit claim directly in verbatim bibliography counts and dated English availability — neither speculating on private motives nor excusing documented omissions behind an unsupported "language barrier" claim.
3. **Executable Reproducibility:** Any numerical proof added or modified under `verify_appendix_e.py`, `besm_autodiff_1959.py`, or `scripts/` must use fixed deterministic seeds and depend only on Python stdlib + NumPy.

## Quick Verification Before Opening a PR

```bash
python3 besm_autodiff_1959.py
python3 verify_appendix_e.py
python3 scripts/verify_em_chentsov_ershov.py
python3 scripts/reproduce_statistics.py
```
