#!/usr/bin/env python3
"""
Gerador procedural de dados sintéticos v2 (com `context`), seguindo as regras de
docs/guia_dados_sinteticos/PROMPT_GERACAO.md:

- cotas por figure_type e painéis da seção 2 do guia (escaladas para --total);
- ~45% multi-painel, uma tabela por painel separada por "\n\n";
- tabela construída a partir dos MESMOS valores plotados;
- espectros por picos (nunca grade uniforme), sem "~"/"approx" nas células;
- título/legenda realistas e variados, sem números da tabela na legenda.

Uso:
    python scripts/generate_synthetic_v2.py --out data/synthetic_v2_500 --total 500 --seed 2026
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# ---------------------------------------------------------------------------
# Cotas (guia, plano de 200) -> (single, multi)
# ---------------------------------------------------------------------------
BASE_QUOTAS = {
    "stacked spectra chart": (18, 17),
    "multi spectra chart": (17, 18),
    "spectra chart": (12, 13),
    "multiple line chart": (18, 17),
    "multi-axis chart": (17, 8),
    "contour heatmap": (12, 8),
    "reaction energy profile diagram": (10, 5),
    "bar chart": (6, 4),  # bar/scatter: alterna internamente
}
ALD, ALE = "Atomic Layer Deposition", "Atomic Layer Etching"

# ---------------------------------------------------------------------------
# Base de conhecimento
# ---------------------------------------------------------------------------
ALD_MATERIALS = [
    # film, precursor, coreactant, substrates, xps (core, [(assign, BE)]), xrd peaks [(hkl, 2θ)]
    ("Al2O3", "TMA", "H2O", ["Si(100)", "SiO2/Si", "GaN"], ("Al 2p", [("Al-O", 74.6), ("Al-OH", 75.8)]), []),
    ("HfO2", "TEMAHf", "O3", ["Si(100)", "Ge", "TiN"], ("Hf 4f", [("Hf 4f7/2", 16.9), ("Hf 4f5/2", 18.6)]), [("(-111)", 28.3), ("(111)", 31.6), ("(002)", 34.4), ("(220)", 50.5)]),
    ("ZrO2", "TEMAZr", "H2O", ["Si(100)", "TiN", "Pt"], ("Zr 3d", [("Zr 3d5/2", 182.2), ("Zr 3d3/2", 184.6)]), [("(101)", 30.2), ("(110)", 35.2), ("(112)", 50.4), ("(211)", 60.0)]),
    ("TiO2", "TTIP", "H2O", ["Si(100)", "glass", "FTO"], ("Ti 2p", [("Ti 2p3/2", 458.8), ("Ti 2p1/2", 464.5)]), [("A(101)", 25.3), ("A(004)", 37.8), ("A(200)", 48.0), ("A(105)", 53.9)]),
    ("ZnO", "DEZ", "H2O", ["Si(100)", "sapphire", "PET"], ("Zn 2p", [("Zn 2p3/2", 1021.8), ("Zn 2p1/2", 1044.9)]), [("(100)", 31.8), ("(002)", 34.4), ("(101)", 36.3), ("(110)", 56.6)]),
    ("TiN", "TDMAT", "N2 plasma", ["SiO2/Si", "Si(100)"], ("Ti 2p", [("Ti-N", 455.1), ("Ti-O-N", 456.7), ("Ti-O", 458.6)]), [("(111)", 36.7), ("(200)", 42.6), ("(220)", 61.8)]),
    ("SiO2", "BDEAS", "O2 plasma", ["Si(100)", "GaN"], ("Si 2p", [("Si-Si", 99.3), ("Si-O", 103.4)]), []),
    ("Ga2O3", "TMGa", "O2 plasma", ["sapphire", "Si(100)"], ("Ga 3d", [("Ga-O", 20.5)]), [("(-201)", 18.9), ("(-401)", 30.1), ("(002)", 31.7), ("(111)", 35.2)]),
    ("In2O3", "TMIn", "H2O", ["glass", "Si(100)"], ("In 3d", [("In 3d5/2", 444.4), ("In 3d3/2", 452.0)]), [("(222)", 30.6), ("(400)", 35.5), ("(440)", 51.0), ("(622)", 60.7)]),
    ("Pt", "MeCpPtMe3", "O2", ["Al2O3", "SiO2/Si"], ("Pt 4f", [("Pt 4f7/2", 71.2), ("Pt 4f5/2", 74.5)]), [("(111)", 39.8), ("(200)", 46.2), ("(220)", 67.5)]),
    ("Ru", "Ru(EtCp)2", "O2", ["TiN", "SiO2/Si"], ("Ru 3d", [("Ru 3d5/2", 280.1), ("Ru 3d3/2", 284.3)]), [("(100)", 38.4), ("(002)", 42.2), ("(101)", 44.0)]),
    ("AlN", "TMA", "NH3 plasma", ["Si(111)", "sapphire"], ("N 1s", [("Al-N", 396.9), ("N-O", 398.6)]), [("(100)", 33.2), ("(002)", 36.0), ("(101)", 37.9)]),
    ("MoS2", "Mo(CO)6", "H2S", ["SiO2/Si", "sapphire"], ("Mo 3d", [("Mo 3d5/2", 229.3), ("Mo 3d3/2", 232.5), ("S 2s", 226.6)]), [("(002)", 14.4), ("(100)", 32.7), ("(105)", 49.8)]),
    ("Co3O4", "CoCp2", "O3", ["Si(100)", "SiO2/Si"], ("Co 2p", [("Co3+", 779.6), ("Co2+", 781.0)]), [("(220)", 31.3), ("(311)", 36.8), ("(400)", 44.8), ("(511)", 59.4)]),
    ("SnO2", "TDMASn", "H2O2", ["glass", "Si(100)"], ("Sn 3d", [("Sn 3d5/2", 486.6), ("Sn 3d3/2", 495.0)]), [("(110)", 26.6), ("(101)", 33.9), ("(211)", 51.8)]),
    ("Ta2O5", "PDMAT", "H2O", ["Si(100)", "TiN"], ("Ta 4f", [("Ta 4f7/2", 26.5), ("Ta 4f5/2", 28.4)]), []),
    ("NiO", "Ni(dmamb)2", "O3", ["Si(100)", "ITO"], ("Ni 2p", [("Ni2+", 854.0), ("Ni3+", 855.7)]), [("(111)", 37.3), ("(200)", 43.3), ("(220)", 62.9)]),
    ("Y2O3", "Y(iPrCp)3", "H2O", ["Si(100)", "GaAs"], ("Y 3d", [("Y 3d5/2", 157.0), ("Y 3d3/2", 159.1)]), [("(222)", 29.1), ("(400)", 33.8), ("(440)", 48.5)]),
]
ALE_MATERIALS = [
    # film, step A, step B, xps, xrd
    ("Al2O3", "HF", "TMA", ("Al 2p", [("Al-O", 74.6), ("Al-F", 76.4)]), []),
    ("HfO2", "HF", "DMAC", ("Hf 4f", [("Hf-O", 16.9), ("Hf-F", 18.3)]), [("(-111)", 28.3), ("(111)", 31.6)]),
    ("ZrO2", "HF", "SiCl4", ("Zr 3d", [("Zr-O", 182.2), ("Zr-F", 183.9)]), [("(101)", 30.2), ("(110)", 35.2)]),
    ("Si", "Cl2 plasma", "Ar+ ions", ("Si 2p", [("Si-Si", 99.3), ("SiClx", 100.6), ("Si-O", 103.2)]), [("(111)", 28.4), ("(220)", 47.3)]),
    ("SiO2", "C4F8 plasma", "Ar+ ions", ("C 1s", [("C-C", 284.8), ("CF", 287.3), ("CF2", 291.2)]), []),
    ("GaN", "Cl2 plasma", "Ar+ ions", ("Ga 3d", [("Ga-N", 19.8), ("Ga-Cl", 21.0)]), [("(002)", 34.6), ("(101)", 36.9)]),
    ("TiN", "O3", "HF", ("Ti 2p", [("Ti-N", 455.1), ("Ti-O", 458.6), ("Ti-F", 460.0)]), [("(111)", 36.7), ("(200)", 42.6)]),
    ("W", "O3", "WF6", ("W 4f", [("W0", 31.4), ("WO3", 35.8)]), [("(110)", 40.3), ("(200)", 58.3)]),
    ("ZnO", "HF", "TMA", ("Zn 2p", [("Zn 2p3/2", 1021.8), ("Zn-F", 1022.9)]), [("(002)", 34.4), ("(101)", 36.3)]),
    ("Ge", "Cl2 plasma", "Ar+ ions", ("Ge 3d", [("Ge-Ge", 29.4), ("GeClx", 30.6), ("GeO2", 32.5)]), [("(111)", 27.3), ("(220)", 45.3)]),
    ("MoS2", "O2 plasma", "Ar+ ions", ("Mo 3d", [("Mo-S", 229.3), ("MoO3", 232.9)]), [("(002)", 14.4)]),
    ("Cu", "hfacH", "O2 plasma", ("Cu 2p", [("Cu0", 932.6), ("Cu2+", 934.4)]), [("(111)", 43.3), ("(200)", 50.4)]),
    ("InGaAs", "Cl2 plasma", "Ar+ ions", ("As 3d", [("As-Ga", 41.0), ("As-O", 44.2)]), []),
    ("Ru", "O2 plasma", "Ar+ ions", ("Ru 3d", [("Ru0", 280.1), ("RuO2", 280.8)]), [("(101)", 44.0)]),
]

FTIR_BANDS = [("O-H stretch", 3400), ("C-H stretch", 2925), ("N-H stretch", 3300), ("C=O stretch", 1650),
              ("Si-O-Si", 1075), ("Al-O", 700), ("Hf-O", 520), ("M-F", 640), ("C-F", 1230), ("Ti-O", 450)]
RAMAN = {"TiO2": [("Eg", 144), ("B1g", 397), ("A1g", 516), ("Eg'", 639)], "ZnO": [("E2low", 99), ("E2high", 437), ("A1(LO)", 574)],
         "MoS2": [("E12g", 383), ("A1g", 408)], "Si": [("TO", 520)], "HfO2": [("Ag", 132), ("Bg", 382), ("Ag'", 497)],
         "GaN": [("E2high", 568), ("A1(LO)", 735)], "Ge": [("TO", 300)]}

JOURNAL_FIG = ["Fig. {n}.", "FIG. {n}.", "Figure {n}.", "Fig. {n}", "Figure {n}:"]

# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def fmt(v: float, d: int) -> str:
    s = f"{v:.{d}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return s


def md_table(headers: List[str], rows: List[List[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def gauss(x, mu, a, w):
    return a * np.exp(-0.5 * ((x - mu) / w) ** 2)


@dataclass
class Ctx:
    rng: random.Random
    domain: str
    mat: tuple
    sim: bool
    used_types: List[str] = field(default_factory=list)
    sub: str = ""

    @property
    def film(self) -> str:
        return self.mat[0]

    @property
    def ald(self) -> bool:
        return self.domain == ALD


@dataclass
class Panel:
    table: str
    plot: Callable  # plot(fig, slot) -> None ; slot is a SubplotSpec
    caption: str
    numbers: List[str]


def nums_of(rows: List[List[str]]) -> List[str]:
    out = []
    for r in rows:
        for c in r:
            out += re.findall(r"-?\d+(?:\.\d+)?", c)
    return out


def proc_param(ctx: Ctx):
    r = ctx.rng
    if ctx.ald:
        opts = [
            ("Substrate Temperature (°C)", "deposition temperature", lambda: sorted(r.sample(range(100, 401, 25), r.randint(6, 8)))),
            (f"{ctx.mat[1]} Pulse Time (s)", f"{ctx.mat[1]} pulse length", lambda: sorted(r.sample([0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0], r.randint(5, 7)))),
            ("Number of ALD Cycles", "number of cycles", lambda: sorted(r.sample(range(25, 501, 25), r.randint(5, 8)))),
            ("Purge Time (s)", "purge duration", lambda: sorted(r.sample([1, 2, 3, 5, 8, 10, 15, 20, 30], r.randint(5, 7)))),
        ]
        if "plasma" in ctx.mat[2]:
            opts.append(("Plasma Power (W)", "plasma power", lambda: sorted(r.sample(range(50, 501, 50), r.randint(5, 7)))))
    else:
        opts = [
            ("Etch Temperature (°C)", "etch temperature", lambda: sorted(r.sample(range(150, 351, 25), r.randint(5, 7)))),
            ("Number of ALE Cycles", "number of cycles", lambda: sorted(r.sample(range(10, 301, 10), r.randint(5, 8)))),
            ("Ion Energy (eV)", "ion energy", lambda: sorted(r.sample(range(10, 121, 10), r.randint(6, 8)))),
            (f"{ctx.mat[1]} Exposure Time (s)", f"{ctx.mat[1]} exposure", lambda: sorted(r.sample([0.1, 0.25, 0.5, 1, 2, 3, 5, 8], r.randint(5, 7)))),
            ("RF Bias Power (W)", "RF bias power", lambda: sorted(r.sample(range(10, 151, 10), r.randint(5, 7)))),
        ]
    name, phrase, gen = r.choice(opts)
    xs = gen()
    return name, phrase, [float(x) for x in xs]


def xfmt(xs):
    return 0 if all(float(x).is_integer() for x in xs) else 2


def style_ax(ax, r: random.Random):
    if r.random() < 0.45:
        ax.grid(True, ls=r.choice(["-", "--", ":"]), alpha=0.35)
    ax.tick_params(direction=r.choice(["in", "out"]))


MARKERS = ["o", "s", "^", "D", "v", "p", "*", "h"]
LINES = ["-", "--", ":", "-."]


def series_colors(r, n):
    cmap = r.choice(["tab10", "Set1", "Dark2", "viridis", "plasma", "cividis"])
    cm = plt.get_cmap(cmap)
    if cmap in ("viridis", "plasma", "cividis"):
        return [cm(0.1 + 0.8 * i / max(1, n - 1)) for i in range(n)]
    return [cm(i) for i in range(n)]


# ---------------------------------------------------------------------------
# Geradores de painel
# ---------------------------------------------------------------------------

def p_spectra(ctx: Ctx) -> Panel:
    r = ctx.rng
    xps = ctx.mat[4] if ctx.ald else ctx.mat[3]
    xrd = ctx.mat[5] if ctx.ald else ctx.mat[4]
    techs = ["XPS", "FTIR"]
    if xrd:
        techs.append("XRD")
    if ctx.film in RAMAN:
        techs.append("Raman")
    tech = r.choice(techs)
    if tech == "XPS":
        core, peaks = xps
        peaks = [(a, round(be + r.uniform(-0.3, 0.3), 1)) for a, be in peaks]
        unit_i = r.choice(["Intensity (counts/s)", "Intensity (a.u.)"])
        hdr = ["Peak Assignment", "Binding Energy (eV)", unit_i]
        xl, rev, w = "Binding Energy (eV)", True, 0.7
        cap = f"high-resolution {core} XPS spectrum of the {ctx.film} {'film' if ctx.ald else 'surface after ALE'}"
    elif tech == "XRD":
        peaks = [(h, round(t + r.uniform(-0.2, 0.2), 1)) for h, t in xrd]
        hdr = ["Reflection", "2θ (°)", "Intensity (a.u.)"]
        xl, rev, w = "2θ (degree)", False, 0.35
        cap = f"GIXRD pattern of the {ctx.film} film"
    elif tech == "Raman":
        peaks = [(m, round(p + r.uniform(-3, 3))) for m, p in RAMAN[ctx.film]]
        hdr = ["Raman Mode", "Raman Shift (cm⁻¹)", "Intensity (a.u.)"]
        xl, rev, w = "Raman Shift (cm$^{-1}$)", False, 7
        cap = f"Raman spectrum of the {ctx.film} layer"
    else:
        peaks = [(b, round(p + r.uniform(-15, 15))) for b, p in r.sample(FTIR_BANDS, r.randint(3, 5))]
        hdr = ["Band Assignment", "Wavenumber (cm⁻¹)", "Absorbance (a.u.)"]
        xl, rev, w = "Wavenumber (cm$^{-1}$)", True, 35
        cap = f"FTIR spectrum of the {ctx.film} {'film' if ctx.ald else 'surface'}"
    peaks.sort(key=lambda p: p[1])
    big = "counts" in hdr[2]
    ints = [round(r.uniform(800, 9000), -1) if big else round(r.uniform(0.15, 1.0), 2) for _ in peaks]
    d = 0 if big else 2
    rows = [[a, fmt(p, 1 if tech == "XPS" or tech == "XRD" else 0), fmt(i, d)] for (a, p), i in zip(peaks, ints)]
    pos = [p for _, p in peaks]
    lo, hi = min(pos) - 8 * w - 2, max(pos) + 8 * w + 2

    def plot(ax):
        x = np.linspace(lo, hi, 1500)
        comps = [gauss(x, p, i, w) for p, i in zip(pos, ints)]
        y = np.sum(comps, axis=0)
        ax.plot(x, y, color=r.choice(["k", "C0", "navy", "darkred"]), lw=1.4)
        if tech == "XPS" and r.random() < 0.6:
            for c in comps:
                ax.plot(x, c, ls="--", lw=0.9)
        for (a, p), i in zip(peaks, ints):
            ax.annotate(f"{a}\n{fmt(p, 1 if tech in ('XPS', 'XRD') else 0)}", (p, i), textcoords="offset points",
                        xytext=(0, 6), ha="center", fontsize=7)
        ax.set_xlim(lo, hi)
        if rev:
            ax.invert_xaxis()
        ax.set_ylim(0, max(ints) * 1.3)
        ax.set_xlabel(xl)
        ax.set_ylabel(hdr[2])
        style_ax(ax, r)

    return Panel(md_table(hdr, rows), plot, cap, nums_of(rows))


def p_stacked(ctx: Ctx) -> Panel:
    r = ctx.rng
    xrd = ctx.mat[5] if ctx.ald else ctx.mat[4]
    if xrd and (ctx.film not in RAMAN or r.random() < 0.6):
        peaks = [(h, round(t + r.uniform(-0.2, 0.2), 1)) for h, t in xrd]
        xl, xh, d, w, tech = "2θ (degree)", "2θ (°)", 1, 0.35, "GIXRD patterns"
    elif ctx.film in RAMAN:
        peaks = [(m, float(round(p + r.uniform(-3, 3)))) for m, p in RAMAN[ctx.film]]
        xl, xh, d, w, tech = "Raman Shift (cm$^{-1}$)", "Raman Shift (cm⁻¹)", 0, 7, "Raman spectra"
    else:
        peaks = [(b, float(round(p + r.uniform(-15, 15)))) for b, p in r.sample(FTIR_BANDS, r.randint(3, 5))]
        xl, xh, d, w, tech = "Wavenumber (cm$^{-1}$)", "Wavenumber (cm⁻¹)", 0, 35, "FTIR spectra"
    peaks.sort(key=lambda p: p[1])
    if ctx.ald:
        kind = r.choice(["temp", "anneal", "cycles"])
    else:
        kind = r.choice(["cycles", "temp"])
    n = r.randint(2, 4)
    if kind == "temp":
        conds = sorted(r.sample(range(150, 401, 50), n)); labels = [f"{c} °C" for c in conds]
        cphr = "deposited at different temperatures" if ctx.ald else "etched at different temperatures"
    elif kind == "anneal":
        conds = sorted(r.sample(range(300, 901, 100), n - 1)); labels = ["as-deposited"] + [f"{c} °C" for c in conds]
        cphr = "as-deposited and after post-deposition annealing"
    else:
        conds = sorted(r.sample(range(50, 501, 50), n)); labels = [f"{c} cycles" for c in conds]
        cphr = "after increasing numbers of cycles"
    # intensidades crescem/decrescem por condição; alguns picos ausentes -> "-"
    trend = 1 if (ctx.ald and kind != "cycles") or kind == "cycles" and ctx.ald else -1
    inten = []
    for j in range(len(labels)):
        row = []
        for k in range(len(peaks)):
            base = r.uniform(0.2, 1.0) * (0.4 + 0.6 * (j + 1) / len(labels) if trend > 0 else 1.2 - 0.6 * (j + 1) / len(labels))
            row.append(None if (j == 0 and r.random() < 0.25) else round(min(base, 1.0), 2))
        inten.append(row)
    hdr = [xh, "Assignment"] + [f"Intensity {l} (a.u.)" for l in labels]
    rows = []
    for k, (a, p) in enumerate(peaks):
        rows.append([fmt(p, d), a] + ["-" if inten[j][k] is None else fmt(inten[j][k], 2) for j in range(len(labels))])
    pos = [p for _, p in peaks]
    lo, hi = min(pos) - 10 * w, max(pos) + 10 * w
    cols = series_colors(r, len(labels))
    off = r.uniform(1.1, 1.4)
    cap = f"{tech} of {ctx.film} {'films' if ctx.ald else 'samples'} {cphr}"

    def plot(ax):
        x = np.linspace(lo, hi, 1500)
        for j, l in enumerate(labels):
            y = sum(gauss(x, p, inten[j][k] or 0.0, w) for k, p in enumerate(pos)) + j * off
            ax.plot(x, y, color=cols[j], lw=1.2)
            ax.text(hi - (hi - lo) * 0.02, j * off + 0.08, l, ha="right", fontsize=7, color=cols[j])
            for k, p in enumerate(pos):
                if inten[j][k] is not None and j == len(labels) - 1:
                    ax.text(p, j * off + inten[j][k] + 0.05, peaks[k][0], ha="center", fontsize=6.5)
        if "Wavenumber" in xl:
            ax.invert_xaxis()
        ax.set_yticks([])
        ax.set_xlabel(xl)
        ax.set_ylabel("Intensity (a.u., offset)")
        style_ax(ax, r)

    return Panel(md_table(hdr, rows), plot, cap, nums_of([[c for c in row if c != "-"] for row in rows]))


def p_multi_spectra(ctx: Ctx) -> Panel:
    r = ctx.rng
    kind = r.choice(["qms", "pl", "oes"]) if not ctx.sim else "pressure"
    if kind == "qms":
        pool = ["CH4", "C2H6", "CO2", "H2O", "CO", "HNMe2"] if ctx.ald else ["HF", "CH4", "CH3F", "HCl", "CO2", "SiF4", "H2O"]
        species = r.sample(pool, r.randint(2, 3))
        xh, yh, xl, cap = "Time (s)", "QMS Signal (a.u.)", "Time (s)", f"in situ QMS signals of reaction by-products during one {'ALD' if ctx.ald else 'ALE'} cycle of {ctx.film}"
        span, w0 = (0.0, r.choice([10.0, 20.0, 30.0])), None
    elif kind == "pl":
        species = r.sample(["as-deposited", "annealed in N2", "annealed in O2", "annealed in forming gas"], r.randint(2, 3))
        xh, yh, xl, cap = "Wavelength (nm)", "PL Intensity (a.u.)", "Wavelength (nm)", f"photoluminescence spectra of {ctx.film} films under different post-treatments"
        span = (300.0, 800.0)
    elif kind == "oes":
        species = r.sample(["Ar I", "F I", "Cl I", "O I", "N2 SPS", "H α"], r.randint(2, 3))
        xh, yh, xl, cap = "Time (s)", "OES Emission Intensity (a.u.)", "Time (s)", f"optical emission traces recorded during the plasma step of {ctx.film} {'PEALD' if ctx.ald else 'ALE'}"
        span = (0.0, r.choice([5.0, 10.0, 15.0]))
    else:
        species = ["Precursor", "Reaction Product", "Co-reactant"][: r.randint(2, 3)]
        xh, yh, xl, cap = "Time (s)", "Normalized Partial Pressure (p/p0)", "Time (s)", f"simulated normalized partial pressures at the reactor outlet for a single {'ALD' if ctx.ald else 'ALE'} dose of {ctx.film}"
        span = (0.0, r.choice([1.0, 2.0, 3.0]))
    L = span[1] - span[0]
    pk = []
    for s in species:
        mu = span[0] + L * r.uniform(0.15, 0.85)
        pk.append((mu, round(r.uniform(0.3, 1.0), 2), L * r.uniform(0.04, 0.1)))
    d = 0 if L >= 100 else (1 if L >= 5 else 2)
    keyx = sorted({round(span[0], d), round(span[1], d), *[round(m, d) for m, _, _ in pk]})
    rows = []
    for xv in keyx:
        rows.append([fmt(xv, d)] + [fmt(gauss(xv, m, a, w), 2) for m, a, w in pk])
    hdr = [xh] + [f"{yh.split(' (')[0]} {s} ({yh.split('(')[-1]}" for s in species]
    cols = series_colors(r, len(species))

    def plot(ax):
        x = np.linspace(span[0], span[1], 800)
        for (m, a, w), s, c, ls in zip(pk, species, cols, LINES):
            ax.plot(x, gauss(x, m, a, w), color=c, ls=ls if r.random() < 0.4 else "-", label=s, lw=1.4)
        ax.set_xlabel(xl)
        ax.set_ylabel(yh)
        ax.set_ylim(0, 1.15)
        ax.legend(fontsize=7, loc=r.choice(["upper right", "upper left", "best"]))
        style_ax(ax, r)

    return Panel(md_table(hdr, rows), plot, cap, nums_of(rows))


def _saturating(r, xs, kind):
    x0, x1 = xs[0], xs[-1]
    if kind == "sat":
        tau = (x1 - x0) * r.uniform(0.1, 0.4) + 1e-9
        return lambda x: 1 - math.exp(-(x - x0 + (x1 - x0) * 0.05) / tau)
    if kind == "lin":
        return lambda x: (x - x0 + (x1 - x0) * 0.1) / (x1 - x0)
    if kind == "window":
        a, b = x0 + (x1 - x0) * 0.3, x0 + (x1 - x0) * 0.65
        return lambda x: 0.75 + (0.25 * ((a - x) / (a - x0)) * -1 if x < a else 0) + (0.4 * ((x - b) / (x1 - b)) if x > b else 0)
    return lambda x: 1 - 0.6 * (x - x0) / (x1 - x0)


def quantity(ctx: Ctx, r):
    if ctx.ald:
        return r.choice([("Growth Per Cycle (Å/cycle)", "growth per cycle", 0.6, 2), ("Thickness (nm)", "film thickness", 40, 1),
                         ("Refractive Index", "refractive index", 2.1, 3), ("Density (g/cm³)", "film density", 5.0, 2)])
    return r.choice([("Etch Per Cycle (Å/cycle)", "etch per cycle", 1.2, 2), ("Thickness Removed (nm)", "removed thickness", 15, 1),
                     ("Mass Change (ng/cm²)", "mass change", 60, 1)])


def p_multiple_line(ctx: Ctx) -> Panel:
    r = ctx.rng
    xh, xphr, xs = proc_param(ctx)
    qh, qphr, scale, d = quantity(ctx, r)
    n = r.randint(2, 4)
    if ctx.ald:
        labels = r.sample(["on Si", "on SiO2", "on TiN", "on Pt", "on Cu", "on glass", "on sapphire", "thermal", "plasma-enhanced"], n)
    else:
        labels = r.sample([ctx.film, "SiO2", "Si3N4", "Al2O3", "HfO2", "TiN", "W", "Si"], n)
        labels = list(dict.fromkeys(labels))
    kind = "lin" if "Cycles" in xh else r.choice(["sat", "window", "lin"])
    f = _saturating(r, xs, kind)
    prop = qh.startswith(("Refractive", "Density"))
    ys = [[round(scale * (r.uniform(0.85, 1.05) + 0.12 * f(x)) if prop else scale * r.uniform(0.5, 1.2) * f(x) + scale * 0.02, d) for x in xs] for _ in labels]
    xd = xfmt(xs)
    rows = [[fmt(x, xd)] + [fmt(ys[j][i], d) for j in range(len(labels))] for i, x in enumerate(xs)]
    qname, qunit = (qh.split(" (")[0], " (" + qh.split(" (")[1]) if " (" in qh else (qh, "")
    hdr = [xh] + [f"{qname} {l}{qunit}" for l in labels]
    logx = "Time" in xh and xs[0] > 0 and xs[-1] / xs[0] > 20 and r.random() < 0.5
    err = r.random() < 0.3
    cols = series_colors(r, len(labels))
    mk = r.sample(MARKERS, len(labels))
    subj = "films" if ctx.ald else "materials"
    cap = f"{qphr} of {ctx.film} {subj} as a function of {xphr}" if ctx.ald else f"{qphr} of different {subj} as a function of {xphr} during {ctx.film} ALE"

    def plot(ax):
        for j, l in enumerate(labels):
            kw = dict(color=cols[j], marker=mk[j], ls=r.choice(LINES), label=l, ms=5, lw=1.2)
            if err:
                ax.errorbar(xs, ys[j], yerr=[abs(v) * 0.04 for v in ys[j]], capsize=2, **kw)
            else:
                ax.plot(xs, ys[j], **kw)
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(xh)
        ax.set_ylabel(qh)
        ax.legend(fontsize=7, loc=r.choice(["best", "lower right", "upper left"]), frameon=r.random() < 0.6)
        style_ax(ax, r)

    return Panel(md_table(hdr, rows), plot, cap, nums_of(rows))


def p_multi_axis(ctx: Ctx) -> Panel:
    r = ctx.rng
    xh, xphr, xs = proc_param(ctx)
    q1, p1, s1, d1 = quantity(ctx, r)
    q2 = r.choice([("Resistivity (µΩ·cm)", "resistivity", 300, 0), ("Impurity Content (at.%)", "carbon content", 6, 1),
                   ("Surface Roughness (nm)", "RMS roughness", 1.2, 2), ("Refractive Index", "refractive index", 2.0, 3),
                   ("Selectivity", "etch selectivity", 20, 1)] if not ctx.ald else
                  [("Resistivity (µΩ·cm)", "resistivity", 300, 0), ("Impurity Content (at.%)", "carbon impurity", 6, 1),
                   ("Surface Roughness (nm)", "RMS roughness", 1.2, 2), ("Band Gap (eV)", "optical band gap", 4.5, 2)])
    if q2[0] == q1[0]:
        q2 = ("Impurity Content (at.%)", "impurity content", 6, 1)
    q2h, p2, s2, d2 = q2
    f = _saturating(r, xs, r.choice(["sat", "window", "lin"]))
    g = _saturating(r, xs, "dec")
    prop = q1.startswith(("Refractive", "Density"))
    y1 = [round(s1 * (0.9 + 0.12 * f(x)) if prop else s1 * r.uniform(0.9, 1.1) * f(x) + s1 * 0.05, d1) for x in xs]
    y2 = [round(s2 * (0.3 + g(x)), d2) for x in xs]
    xd = xfmt(xs)
    rows = [[fmt(x, xd), fmt(a, d1), fmt(b, d2)] for x, a, b in zip(xs, y1, y2)]
    hdr = [xh, f"{q1} left axis".replace(") left", ", left axis)") if "(" in q1 else f"{q1} (left axis)",
           f"{q2h} right axis".replace(") right", ", right axis)") if "(" in q2h else f"{q2h} (right axis)"]
    if r.random() < 0.5:
        hdr = [xh, q1, q2h]
    c1, c2 = r.choice([("C0", "C3"), ("k", "r"), ("navy", "darkorange"), ("C2", "C4")])
    cap = f"{p1} (left axis) and {p2} (right axis) of {ctx.film} {'films' if ctx.ald else 'layers'} versus {xphr}"

    def plot(ax):
        ax.plot(xs, y1, color=c1, marker=r.choice(MARKERS), ls="-")
        ax.set_xlabel(xh)
        ax.set_ylabel(q1, color=c1)
        ax.tick_params(axis="y", colors=c1)
        ax2 = ax.twinx()
        ax2.plot(xs, y2, color=c2, marker=r.choice(MARKERS), ls=r.choice(["--", "-", ":"]))
        ax2.set_ylabel(q2h, color=c2)
        ax2.tick_params(axis="y", colors=c2)
        if r.random() < 0.5:
            i = len(xs) // 4
            ax.annotate("", xy=(xs[0], y1[0]), xytext=(xs[i], y1[i]), arrowprops=dict(arrowstyle="->", color=c1))
            ax2.annotate("", xy=(xs[-1], y2[-1]), xytext=(xs[-1 - i], y2[-1 - i]), arrowprops=dict(arrowstyle="->", color=c2))
        style_ax(ax, r)

    return Panel(md_table(hdr, rows), plot, cap, nums_of(rows))


def p_heatmap(ctx: Ctx) -> Panel:
    r = ctx.rng
    nx, ny = r.randint(3, 5), r.randint(3, 4)
    if ctx.sim or r.random() < 0.4:
        xh, yh = (f"{ctx.mat[1]} Pulse Time (s)", "Temperature (°C)") if ctx.ald else ("Ion Energy (eV)", "Temperature (°C)")
        xv = sorted(r.sample([0.1, 0.2, 0.5, 1.0, 2.0, 5.0] if ctx.ald else [20, 30, 40, 50, 60, 80], nx))
        yv = sorted(r.sample([150, 200, 250, 300, 350], ny))
        cap = f"{'simulated ' if ctx.sim else ''}map of {'growth per cycle' if ctx.ald else 'etch per cycle'} over the process window of {ctx.film}"
        vh, vd, base = ("GPC (Å/cycle)", 2, 0.8) if ctx.ald else ("EPC (Å/cycle)", 2, 1.0)
    else:
        xh, yh = "X Position (mm)", "Y Position (mm)"
        xv = [float(v) for v in np.linspace(-r.choice([60, 75, 100, 140]), 0, nx).round(0)]
        xv = sorted(set(xv + [-v for v in xv]))[:nx] if False else [float(v) for v in np.linspace(-r.choice([60, 75, 100, 140]), r.choice([60, 75, 100, 140]), nx).round(0)]
        yv = [float(v) for v in np.linspace(-r.choice([50, 75, 100]), r.choice([50, 75, 100]), ny).round(0)]
        cap = f"wafer map of {ctx.film} {'thickness' if ctx.ald else 'etched depth'} after the {'deposition' if ctx.ald else 'etch'} process"
        vh, vd, base = ("Thickness (nm)", 1, r.uniform(15, 60)) if ctx.ald else ("Etched Depth (nm)", 1, r.uniform(5, 30))
    vals = [[round(base * (1 + r.uniform(-0.12, 0.12) + 0.05 * (i - ny / 2) / ny), vd) for _ in xv] for i, _ in enumerate(yv)]
    rows = []
    for i, y in enumerate(yv):
        for j, x in enumerate(xv):
            rows.append([fmt(x, xfmt(xv)), fmt(y, xfmt(yv)), fmt(vals[i][j], vd)])
    hdr = [xh, yh, vh]
    annot = r.random() < 0.6
    cmap = r.choice(["viridis", "plasma", "inferno", "coolwarm", "jet", "magma"])

    def plot(ax):
        im = ax.imshow(vals, origin="lower", cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(xv)), [fmt(x, xfmt(xv)) for x in xv])
        ax.set_yticks(range(len(yv)), [fmt(y, xfmt(yv)) for y in yv])
        ax.set_xlabel(xh)
        ax.set_ylabel(yh)
        cb = plt.colorbar(im, ax=ax)
        cb.set_label(vh)
        if annot:
            for i in range(len(yv)):
                for j in range(len(xv)):
                    ax.text(j, i, fmt(vals[i][j], vd), ha="center", va="center", fontsize=7, color="w")

    return Panel(md_table(hdr, rows), plot, cap, nums_of(rows))


def p_energy(ctx: Ctx) -> Panel:
    r = ctx.rng
    unit = r.choice(["eV", "eV", "kJ/mol"])
    sc = 1 if unit == "eV" else 96.5
    d = 2 if unit == "eV" else 1
    pre = ctx.mat[1]
    steps = ["Initial State", f"{pre} Adsorbed", "Transition State", "Intermediate", "Final State"]
    steps = steps[: r.randint(3, 5)] if r.random() < 0.5 else steps
    if "Transition State" not in steps:
        steps.insert(min(2, len(steps)), "Transition State")
    routes = r.sample(["Route 1", "Route 2"], r.randint(1, 2)) if r.random() < 0.5 else ["Pathway"]
    if len(routes) == 2:
        routes = [r.choice(["on -OH site", "on bare site"]), r.choice(["on -NH2 site", "on bridging O"])]
    E = []
    for _ in routes:
        e, vals = 0.0, []
        for s in steps:
            if s == "Initial State":
                e = 0.0
            elif s == "Transition State":
                e = e + r.uniform(0.3, 1.2)
            else:
                e = e - r.uniform(0.2, 1.3) if r.random() < 0.7 else e + r.uniform(0.05, 0.4)
            vals.append(round(e * sc, d))
        E.append(vals)
    hdr = ["Reaction Step"] + ([f"Energy (eV)" if unit == "eV" else "Energy (kJ/mol)"] if len(routes) == 1 else [f"Energy {ro} ({unit})" for ro in routes])
    rows = [[s] + [fmt(E[k][i], d) for k in range(len(routes))] for i, s in enumerate(steps)]
    cols = series_colors(r, len(routes))
    cap = f"DFT-computed energy profile{'s' if len(routes) > 1 else ''} for the {'chemisorption of ' + pre + ' on the growing ' + ctx.film + ' surface' if ctx.ald else 'surface reaction of ' + pre + ' with ' + ctx.film}"

    def plot(ax):
        for k, ro in enumerate(routes):
            for i, e in enumerate(E[k]):
                ax.hlines(e, i - 0.3, i + 0.3, color=cols[k], lw=2.2)
                ax.text(i, e + 0.04 * sc, fmt(e, d), ha="center", fontsize=7, color=cols[k])
                if i:
                    ax.plot([i - 0.7, i - 0.3], [E[k][i - 1], e], ls=":", color=cols[k])
            ax.plot([], [], color=cols[k], label=ro)
        ax.set_xticks(range(len(steps)), [s.replace(" ", "\n", 1) for s in steps], fontsize=7)
        ax.set_ylabel(f"Relative Energy ({unit})")
        if len(routes) > 1:
            ax.legend(fontsize=7)
        style_ax(ax, r)

    return Panel(md_table(hdr, rows), plot, cap, nums_of(rows))


def p_bar(ctx: Ctx) -> Panel:
    r = ctx.rng
    qh, qphr, scale, d = quantity(ctx, r)
    if r.random() < 0.5:  # bar
        cats = r.sample(["Si", "SiO2", "Si3N4", "TiN", "Pt", "Cu", "Al2O3", "HfO2", "W", "Ge"], r.randint(3, 6))
        vals = [round(scale * r.uniform(0.2, 1.3), d) for _ in cats]
        hdr, rows = ["Substrate" if ctx.ald else "Material", qh], [[c, fmt(v, d)] for c, v in zip(cats, vals)]
        cap = f"{qphr} of {ctx.film} measured on different {'substrates' if ctx.ald else 'materials under identical ALE conditions'}"
        color = r.choice(["C0", "gray", "teal", "indianred"])

        def plot(ax):
            b = ax.bar(cats, vals, color=color, edgecolor="k", hatch=r.choice(["", "", "//"]))
            if r.random() < 0.6:
                ax.bar_label(b, labels=[fmt(v, d) for v in vals], fontsize=7)
            ax.set_ylabel(qh)
            style_ax(ax, r)
    else:  # scatter
        xh, xphr, xs = proc_param(ctx)
        f = _saturating(r, xs, "lin")
        vals = [round(scale * (0.3 + 0.7 * f(x)) * r.uniform(0.85, 1.15), d) for x in xs]
        xd = xfmt(xs)
        hdr, rows = [xh, qh], [[fmt(x, xd), fmt(v, d)] for x, v in zip(xs, vals)]
        cap = f"{qphr} of {ctx.film} versus {xphr}; each point corresponds to one sample"
        m = r.choice(MARKERS)

        def plot(ax):
            ax.scatter(xs, vals, marker=m, s=35, c=r.choice(["k", "C1", "C2"]))
            ax.set_xlabel(xh)
            ax.set_ylabel(qh)
            style_ax(ax, r)

    return Panel(md_table(hdr, rows), plot, cap, nums_of(rows))


GEN = {
    "stacked spectra chart": p_stacked,
    "multi spectra chart": p_multi_spectra,
    "spectra chart": p_spectra,
    "multiple line chart": p_multiple_line,
    "multi-axis chart": p_multi_axis,
    "contour heatmap": p_heatmap,
    "reaction energy profile diagram": p_energy,
    "bar chart": p_bar,
}
COMPANIONS = {
    "stacked spectra chart": ["spectra chart", "multiple line chart"],
    "multi spectra chart": ["multiple line chart", "spectra chart"],
    "spectra chart": ["multiple line chart", "stacked spectra chart", "multi-axis chart"],
    "multiple line chart": ["spectra chart", "bar chart", "multi-axis chart"],
    "multi-axis chart": ["multiple line chart", "spectra chart"],
    "contour heatmap": ["multiple line chart", "contour heatmap"],
    "reaction energy profile diagram": ["reaction energy profile diagram", "multi spectra chart"],
    "bar chart": ["multiple line chart", "spectra chart"],
}

# ---------------------------------------------------------------------------
# Título / legenda
# ---------------------------------------------------------------------------

def make_title(ctx: Ctx) -> str:
    r, m = ctx.rng, ctx.mat
    if ctx.ald:
        sub = ctx.sub
        mode = "Plasma-Enhanced Atomic Layer Deposition" if "plasma" in m[2] else r.choice(["Atomic Layer Deposition", "Thermal Atomic Layer Deposition"])
        app = r.choice(["for Gate Dielectric Applications", "for Diffusion Barrier Layers", "for Thin-Film Transistors", "for Passivation of Solar Cells",
                        "as Catalyst Supports", "for Area-Selective Deposition", "for Resistive Switching Memories", "for Gas Sensing"])
        pats = [f"{mode} of {m[0]} Thin Films Using {m[1]} and {m[2]} {app}",
                f"Growth Mechanism and Properties of {m[0]} Films Deposited by {mode} on {sub}",
                f"Low-Temperature {mode} of {m[0]} from {m[1]}: Film Composition and Electrical Properties",
                f"Effect of Process Parameters on {m[0]} Grown by {mode} {app}"]
        if ctx.sim:
            pats = [f"First-Principles Study of {m[1]} Surface Reactions During {m[0]} Atomic Layer Deposition",
                    f"Reactor-Scale Modeling of {m[0]} Atomic Layer Deposition from {m[1]} and {m[2]}"]
    else:
        pats = [f"Atomic Layer Etching of {m[0]} Using Sequential {m[1]} and {m[2]} Exposures",
                f"Thermal Atomic Layer Etching of {m[0]}: Self-Limiting Behavior and Surface Chemistry",
                f"Selective Atomic Layer Etching of {m[0]} with {m[1]} for Sub-Nanometer Patterning",
                f"Isotropic Atomic Layer Etching of {m[0]} Studied by In Situ Diagnostics"]
        if "plasma" in m[1] or "ions" in m[2]:
            pats.append(f"Plasma Atomic Layer Etching of {m[0]} Using {m[1]} Modification and {m[2]} Removal")
        if ctx.sim:
            pats = [f"Density Functional Theory Study of {m[1]} Reactions in {m[0]} Atomic Layer Etching",
                    f"Modeling Surface Reactions for Atomic Layer Etching of {m[0]}"]
    return r.choice(pats)


def make_caption(ctx: Ctx, panels: List[Panel], fig_n: int) -> str:
    r = ctx.rng
    head = r.choice(JOURNAL_FIG).format(n=fig_n)
    cond_bits = []
    if ctx.ald:
        cond_bits = [f"using {ctx.mat[1]} and {ctx.mat[2]}", f"grown on {ctx.sub} substrates", "within the ALD window", ""]
    else:
        cond_bits = [f"using {ctx.mat[1]} and {ctx.mat[2]} half-cycles", "under self-limiting conditions", ""]
    tails = ["", "", " The solid lines are guides to the eye.", " Error bars represent the standard deviation of three measurements.",
             " Data were collected ex situ.", " The dashed lines indicate the fitted components."]
    def cap1(p):
        c = p.caption
        bit = r.choice(cond_bits)
        return (c + (" " + bit if bit else "")).strip()
    if len(panels) == 1:
        body = cap1(panels[0])
        body = body[0].upper() + body[1:] + "."
    else:
        parts = [f"({chr(97 + i)}) {cap1(p)}" for i, p in enumerate(panels)]
        sep = r.choice(["; ", ". "])
        body = sep.join(p if sep == "; " else p[:4] + p[4].upper() + p[5:] for p in parts) + "."
    extra = " Curves are vertically offset for clarity." if any("patterns of" in p.caption or "spectra of" in p.caption and "offset" not in p.caption for p in panels if p.caption.startswith(("GIXRD patterns", "Raman spectra", "FTIR spectra"))) else ""
    return f"{head} {body}{extra}{r.choice(tails)}"


def scrub_leak(caption: str, numbers: List[str]) -> Optional[str]:
    nset = {n.lstrip("-") for n in numbers}
    toks = re.findall(r"(?<![A-Za-z0-9.])\d+(?:\.\d+)?(?![A-Za-z0-9])", caption.split(" ", 2)[-1])
    return None if any(t in nset for t in toks) else caption


# ---------------------------------------------------------------------------
# Montagem da figura
# ---------------------------------------------------------------------------

def render(path: str, panels: List[Panel], r: random.Random):
    n = len(panels)
    if n == 1:
        w, h = r.choice([(600, 460), (700, 500), (800, 520), (650, 480)])
        rows, cols = 1, 1
    elif n == 2:
        layout = r.choice(["h", "h", "v"])
        rows, cols = (1, 2) if layout == "h" else (2, 1)
        w, h = (r.randint(950, 1100), r.randint(420, 520)) if layout == "h" else (r.randint(600, 720), r.randint(820, 950))
    elif n == 3:
        rows, cols = (1, 3) if r.random() < 0.6 else (3, 1)
        w, h = (1100, r.randint(380, 460)) if cols == 3 else (650, 1100)
    else:
        rows, cols = 2, 2
        w, h = r.randint(900, 1100), r.randint(760, 900)
    plt.rcParams.update({"font.family": r.choice(["DejaVu Sans", "DejaVu Serif", "Liberation Sans", "Liberation Serif"]),
                         "font.size": r.choice([8, 9, 10])})
    fig, axs = plt.subplots(rows, cols, figsize=(w / 100, h / 100), dpi=100, squeeze=False)
    inside = r.random() < 0.5
    for i, (p, ax) in enumerate(zip(panels, axs.flat)):
        p.plot(ax)
        if n > 1:
            lab = r.choice(["({})", "{}", "({})"]).format(chr(97 + i))
            if inside:
                ax.text(0.03, 0.95, lab, transform=ax.transAxes, fontweight="bold", va="top")
            else:
                ax.set_title(lab, loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=100, pil_kwargs={"quality": 92})
    plt.close(fig)
    plt.rcdefaults()


def build_plan(total: int, r: random.Random):
    base = sum(s + m for s, m in BASE_QUOTAS.values())
    plan = []
    for t, (s, m) in BASE_QUOTAS.items():
        plan += [(t, 1)] * round(s * total / base)
        plan += [(t, 2)] * round(m * total / base)
    while len(plan) > total:
        plan.pop(r.randrange(len(plan)))
    while len(plan) < total:
        plan.append(("multiple line chart", 1))
    r.shuffle(plan)
    out = []
    for t, multi in plan:
        if multi == 1:
            out.append([t])
        else:
            n = r.choices([2, 3, 4], weights=[0.6, 0.25, 0.15])[0]
            if r.random() < 0.7:
                out.append([t] * n)
            else:
                lay = [t] + [r.choice(COMPANIONS[t]) for _ in range(n - 1)]
                out.append(lay)
    return out


def figure_type_str(layout: List[str]) -> str:
    return ", ".join(dict.fromkeys(layout))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic_v2_500")
    ap.add_argument("--total", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--id-start", type=int, default=10001)
    ap.add_argument("--ale-frac", type=float, default=0.30)
    args = ap.parse_args()

    r = random.Random(args.seed)
    np.random.seed(args.seed)
    os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
    plan = build_plan(args.total, r)
    recs, captions = [], set()
    for k, layout in enumerate(plan):
        uid = args.id_start + k
        for attempt in range(30):
            domain = ALE if r.random() < args.ale_frac else ALD
            sim = "reaction energy profile diagram" in layout or (r.random() < 0.12 and layout[0] in ("multi spectra chart", "contour heatmap"))
            mat = r.choice(ALE_MATERIALS if domain == ALE else ALD_MATERIALS)
            ctx = Ctx(r, domain, mat, sim)
            if domain == ALD:
                ctx.sub = r.choice(mat[3])
            try:
                panels = [GEN[t](ctx) for t in layout]
            except (ValueError, IndexError, ZeroDivisionError):
                continue
            table = "\n\n".join(p.table for p in panels)
            if len(table) > 2500 or re.search(r"~|≈|approx", table):
                continue
            fig_n = r.randint(1, 12)
            cap = scrub_leak(make_caption(ctx, panels, fig_n), sum((p.numbers for p in panels), []))
            if not cap or cap in captions:
                continue
            break
        else:
            raise RuntimeError(f"Falha ao gerar amostra {k} ({layout})")
        captions.add(cap)
        title = make_title(ctx)
        ftype = figure_type_str(layout)
        dsnake = domain.lower().replace(" ", "_")
        sid = f"synthetic__{dsnake}__{'simulation' if sim else 'experimental'}_usecase__{uid}__fig_{fig_n}"
        img = f"images/{sid}.jpg"
        render(os.path.join(args.out, img), panels, r)
        context = f"- Paper Title: {title}\n- Domain: {domain}\n- Figure Type: {ftype}\n- Figure Caption: {cap}"
        recs.append({"id": sid, "image": img, "table": table, "context": context, "title": title,
                     "figure_type": ftype, "subdomain": domain, "caption": cap})
        if (k + 1) % 50 == 0:
            print(f"{k + 1}/{len(plan)}")
    with open(os.path.join(args.out, "train_with_context.jsonl"), "w", encoding="utf-8") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"OK: {len(recs)} amostras em {args.out}")


if __name__ == "__main__":
    main()
