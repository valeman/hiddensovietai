#!/usr/bin/env python3
"""
Soviet AI DNA Scanner — 100% Offline Forensic Citation & Algorithmic DNA CLI.

Usage:
  python3 scripts/soviet_dna_scanner.py path/to/paper.pdf
  python3 scripts/soviet_dna_scanner.py path/to/paper.txt
  python3 scripts/soviet_dna_scanner.py --arxiv 2509.19349

Zero required third-party packages (uses system pdftotext if available for PDFs,
or reads .txt/.md/.tex directly).
Copyright (c) 2026 Valery Manokhin. MIT License.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request

DNA_PILLARS = [
    ("Attention / Softmax Kernel Pooling (Nadaraya 1964)", r"\b(?:transformer|self[- ]attention|softmax attention|cross[- ]attention|dot[- ]product attention)\b"),
    ("Kernel Trick / RKHS / SVM (Aizerman 1964; Vapnik-Chervonenkis 1963-71)", r"\b(?:kernel trick|reproducing kernel|RKHS|support vector machine|SVM|potential function)\b"),
    ("Backprop / Autodiff / Surrogate Gradients (BESM 1959; Galushkin 1974)", r"\b(?:backprop|back-propagation|automatic differentiation|autodiff|surrogate gradient|reverse[- ]mode)\b"),
    ("Momentum / Accelerated First-Order Opt (Polyak 1964; Nesterov 1983)", r"\b(?:momentum|heavy[- ]ball|nesterov|stochastic gradient|AdamW?|first[- ]order optimization)\b"),
    ("RL / Bandits / Policy Search (Pavlov 1927; Feldbaum 1960; Tsetlin 1961; Yakubovich 1968)", r"\b(?:reinforcement learning|Q[- ]learning|GRPO|PPO|policy gradient|bandit|exploration[- ]exploitation|MDP|POMDP|reward signal)\b"),
    ("Evolutionary / Random Search / NAS (Rastrigin 1963; Ivakhnenko 1965 GMDH)", r"\b(?:evolutionary|neuroevolution|genetic algorithm|Pareto|random search|architecture search|MAP[- ]Elites|archive[- ]based)\b"),
    ("Associative / Continuous Memory (Pastur-Figotin 1977; Krotov 2016; Lyapunov 1892)", r"\b(?:hopfield|associative memory|continuous memory|energy[- ]based memory|spin[- ]glass|attractor network)\b"),
    ("Optimal Transport / Wasserstein / Diffusion (Kantorovich 1942; Girsanov 1960; Vaserstein 1969)", r"\b(?:optimal transport|wasserstein|diffusion model|score matching|stochastic differential equation|Fokker[- ]Planck|Girsanov)\b"),
    ("Nonlinear Filtering / HMM / State-Space (Kolmogorov 1941; Stratonovich 1959-60)", r"\b(?:kalman filter|extended kalman|nonlinear filter|hidden markov|HMM|state[- ]space model|SSM|bayesian filter)\b"),
    ("EM / Unsupervised Clustering / k-Means (Schlesinger 1968; Ivakhnenko 1965; Braverman 1966)", r"\b(?:expectation[- ]maximization|EM algorithm|k[- ]means|mixture model|unsupervised clustering|self[- ]learning)\b"),
    ("Information Geometry / Natural Gradient (Chentsov 1972; Pinsker 1964)", r"\b(?:information geometry|natural gradient|fisher information|fisher[- ]rao|KL divergence|mutual information|information bottleneck)\b"),
    ("GNN / 1-WL / Geometric DL (Weisfeiler-Leman 1968; Gromov 1969; Pontryagin 1934)", r"\b(?:graph neural network|GNN|message passing|weisfeiler|graph isomorphism|equivariant|manifold|hyperbolic)\b"),
    ("Ternary / 1.58-Bit Quantization (Brusentsov 1958 Setun)", r"\b(?:ternary|1\.58[- ]bit|bitnet|\{-1,\s*0,\s*\+?1\}|trit)\b"),
    ("Boolean Circuit / SAT / Logic Synthesis (Lupanov 1958; Glushkov 1961; Tseitin 1968)", r"\b(?:logic synthesis|boolean circuit|SAT solver|CNF|theorem proving|formal verification)\b"),
    ("Recursive Self-Improvement / Program Evolution (Glushkov 1965; Turchin 1970-77)", r"\b(?:self[- ]improv|program evolution|code evolution|recursive self|metasystem|open[- ]ended evolution)\b"),
    ("Conformal / Distribution-Free Uncertainty (Vovk-Gammerman-Shafer 1999; Vapnik-Chervonenkis)", r"\b(?:conformal prediction|distribution[- ]free|exchangeability|coverage guarantee|PAC learning|VC dimension)\b"),
    ("Collective of Algorithms / MoE / Multi-Agent Routing (Rastrigin-Erenshtein 1975; Zhuravlev 1976; Tsetlin-Varshavsky 1961-73)", r"\b(?:mixture of experts|MoE|collective intelligence|orchestrat\w*|multi[- ]agent|model routing|dynamic routing|ensemble gating|specialist models?)\b"),
]

PIONEERS = [
    ("Kolmogorov", r"\bKolmogorov\b"), ("Nadaraya", r"\bNadaraya\b"), ("Aizerman", r"\bAizerman\b"),
    ("Braverman", r"\bBraverman\b"), ("Rozonoer", r"\bRozonoer\b"), ("Ivakhnenko/GMDH", r"\bIvakhnenko\b|\bGMDH\b"),
    ("Galushkin", r"\bGalushkin\b"), ("Vapnik", r"\bVapnik\b"), ("Chervonenkis", r"\bChervonenkis\b"),
    ("Vovk", r"\bVovk\b"), ("Polyak", r"\bPolyak\b"), ("Nesterov", r"\bNesterov\b"),
    ("Kantorovich", r"\bKantorovich\b"), ("Vaserstein/Wasserstein", r"\bVaserstein\b|\bWasserstein\b"),
    ("Stratonovich", r"\bStratonovich\b"), ("Pontryagin", r"\bPontryagin\b"), ("Pavlov", r"\bPavlov\b"),
    ("Tsetlin", r"\bTsetlin\b"), ("Varshavsky", r"\bVarshavsk[iy]\b"), ("Yakubovich", r"\bYakubovich\b"),
    ("Feldbaum", r"\bFeldbaum\b"), ("Tsypkin", r"\bTsypkin\b"), ("Sragovich", r"\bSragovich\b"),
    ("Dynkin", r"\bDynkin\b"), ("Yushkevich", r"\bYushkevich\b"), ("Lyapunov", r"\bLyapunov\b"),
    ("Markov", r"\bMarkov\b"), ("Chebyshev", r"\bChebyshev\b|\bTchebycheff\b"), ("Girsanov", r"\bGirsanov\b"),
    ("Skorokhod", r"\bSkorokhod\b"), ("Pinsker", r"\bPinsker\b"), ("Weisfeiler-Leman", r"\bWeisfeiler\b|\bLeman\b"),
    ("Gromov", r"\bGromov\b"), ("Brusentsov/Setun", r"\bBrusentsov\b|\bSetun\b"), ("Glushkov", r"\bGlushkov\b"),
    ("Bongard", r"\bBongard\b"), ("Ershov", r"\bErshov\b"), ("Schlesinger", r"\bSchlesinger\b|\bShlezinger\b"),
    ("Chentsov", r"\bChentsov\b"), ("Lupanov", r"\bLupanov\b"), ("Tseitin", r"\bTseitin\b"),
    ("Dobrushin", r"\bDobrushin\b"), ("Rastrigin", r"\bRastrigin\b"), ("Turchin", r"\bTurchin\b"),
    ("Bernstein", r"\bBernstein\b"), ("Pastur/Figotin", r"\bPastur\b|\bFigotin\b"), ("Krotov", r"\bKrotov\b"),
    ("Matiyasevich", r"\bMatiyasevich\b"), ("Zhuravlev", r"\bZhuravlev\b"), ("Khachiyan", r"\bKhachiyan\b"),
    ("Nemirovski", r"\bNemirovsk[iy]\b"), ("Leonid Levin", r"\bLeonid\s+Levin\b|\bLevin\s+search\b"),
    ("Krasulina", r"\bKrasulina\b"), ("Beda/Korolev", r"\bBeda\b|\bKorolev\b"), ("Khasminskii", r"\bKhasminsk[iy]+\b"),
]

HOMONYM_RE = re.compile(
    r"(Michael\s+S\.?\s+Bernstein|Todor\s+Markov|Kimberly\s+J\.?\s+Schlesinger|J\.?\s*C\.?\s+Bongard|Bongard\s+and\s+Lipson|Markov\s+decision\s+process|Markov\s+chain|Wasserstein\s+GAN|Hidden\s+Markov\s+Model)",
    re.I,
)


def extract_pdf_text(pdf_path: str) -> str:
    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        p = subprocess.run([pdftotext, pdf_path, "-"], capture_output=True, text=True)
        if p.returncode == 0 and p.stdout.strip():
            return p.stdout
    try:
        from pypdf import PdfReader  # type: ignore
        return "\n".join(page.extract_text() or "" for page in PdfReader(pdf_path).pages)
    except Exception as exc:
        raise RuntimeError("Install poppler (`pdftotext`) or `pypdf` to extract local PDFs.") from exc


def scan_text(text: str, label: str) -> dict:
    clean = re.sub(r"\s+", " ", re.sub(r"-\s*\n\s*", "", text)).strip()
    dna = {}
    for name, pat in DNA_PILLARS:
        cnt = len(re.findall(pat, clean, re.I))
        if cnt:
            dna[name] = cnt

    pioneers = {}
    clean_cited = 0
    for name, pat in PIONEERS:
        ms = list(re.finditer(pat, clean, re.I))
        if ms:
            samples = [clean[max(0, m.start() - 60):min(len(clean), m.end() + 80)] for m in ms[:2]]
            likely_homonym = all(HOMONYM_RE.search(s) for s in samples)
            if not likely_homonym:
                clean_cited += 1
            pioneers[name] = {"count": len(ms), "likely_homonym_or_generic": likely_homonym, "samples": samples}

    return {
        "label": label,
        "chars": len(clean),
        "dna_pillars_detected": len(dna),
        "dna_pillars_total": len(DNA_PILLARS),
        "soviet_pioneers_clean_mentions": clean_cited,
        "soviet_pioneers_total": len(PIONEERS),
        "dna": dna,
        "pioneers": pioneers,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Soviet AI DNA & Citation Scanner")
    parser.add_argument("file", nargs="?", help="Path to local .pdf, .txt, .md, or .tex paper")
    parser.add_argument("--arxiv", help="Optional arXiv ID to download & scan locally (e.g. 2509.19349)")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args()

    if not args.file and not args.arxiv:
        parser.print_help()
        sys.exit(0)

    if args.arxiv:
        m = re.search(r"(\d{4}\.\d{4,5}(?:v\d+)?)", args.arxiv)
        if not m:
            sys.exit("Invalid arXiv ID")
        aid = m.group(1)
        with tempfile.TemporaryDirectory() as td:
            pdf_p = os.path.join(td, f"{aid}.pdf")
            req = urllib.request.Request(f"https://arxiv.org/pdf/{aid}.pdf", headers={"User-Agent": "SovietDNAScanner/1.0"})
            open(pdf_p, "wb").write(urllib.request.urlopen(req, timeout=25).read())
            text = extract_pdf_text(pdf_p)
            res = scan_text(text, f"arXiv:{aid}")
    else:
        if args.file.lower().endswith(".pdf"):
            text = extract_pdf_text(args.file)
        else:
            text = open(args.file, "r", encoding="utf-8", errors="replace").read()
        res = scan_text(text, os.path.basename(args.file))

    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    print("=" * 68)
    print(f"SOVIET AI DNA SCANNER — {res['label']} ({res['chars']:,} chars)")
    print("=" * 68)
    print(f"  Soviet Mathematical DNA Pillars Used: {res['dna_pillars_detected']} / {res['dna_pillars_total']}")
    print(f"  Soviet Pioneers Mentioned (Clean):    {res['soviet_pioneers_clean_mentions']} / {res['soviet_pioneers_total']}")
    if res["dna"]:
        print("\nDetected Soviet Algorithmic DNA:")
        for k, v in sorted(res["dna"].items(), key=lambda kv: -kv[1]):
            print(f"  - [{v:3d}x] {k}")
    print("\nVerbatim Soviet Pioneer Mentions:")
    if not res["pioneers"]:
        print("  0 / 55 Soviet pioneers mentioned anywhere in text.")
    else:
        for k, info in res["pioneers"].items():
            tag = " [HOMONYM/GENERIC]" if info["likely_homonym_or_generic"] else ""
            print(f"  - {k}: {info['count']}x{tag}")
            for s in info["samples"]:
                print(f"      ...{s}...")


if __name__ == "__main__":
    main()
