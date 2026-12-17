#!/usr/bin/env python3
"""
Gerador procedural de dados sintéticos v3 (com `context`), implementando as regras de
docs/guia_dados_sinteticos/PROMPT_GERACAO.md, incluindo a seção "Physical consistency":

- cotas por figure_type e painéis do guia (escaladas para --total), ~45% multi-painel;
- tabela construída a partir dos MESMOS valores plotados; espectros por picos;
- picos, bandas, espécies e propriedades coerentes com o material e o processo;
- OES/PEALD/plasma só em processos com plasma; nada de resistividade em dielétricos;
- uma unidade de energia por figura; estudos de simulação com títulos e legendas de simulação;
- painéis da mesma figura sem repetir técnica/grandeza; títulos e legendas únicos;
- legenda sem números da tabela e frases finais coerentes com o que foi desenhado.

Uso:
    python scripts/generate_synthetic_v3.py --out data/synthetic_v3_5000 --total 5000 --seed 2026
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ALD, ALE = "Atomic Layer Deposition", "Atomic Layer Etching"

# Cotas do guia (plano de 200): (painel único, multi-painel)
BASE_QUOTAS = {
    "stacked spectra chart": (18, 17),
    "multi spectra chart": (17, 18),
    "spectra chart": (12, 13),
    "multiple line chart": (18, 17),
    "multi-axis chart": (17, 8),
    "contour heatmap": (12, 8),
    "reaction energy profile diagram": (10, 5),
    "bar chart": (6, 4),
}
# Máximo de painéis do MESMO tipo numa figura (limitado pelas técnicas distintas disponíveis)
MAX_SAME = {"stacked spectra chart": 3, "multi spectra chart": 2, "spectra chart": 3, "multiple line chart": 3,
            "multi-axis chart": 3, "contour heatmap": 2, "reaction energy profile diagram": 3, "bar chart": 2}
COMPANIONS = {
    "stacked spectra chart": ["spectra chart", "multiple line chart", "multi-axis chart"],
    "multi spectra chart": ["multiple line chart", "spectra chart", "multi-axis chart"],
    "spectra chart": ["multiple line chart", "stacked spectra chart", "multi-axis chart", "bar chart"],
    "multiple line chart": ["spectra chart", "bar chart", "multi-axis chart", "stacked spectra chart"],
    "multi-axis chart": ["multiple line chart", "spectra chart", "bar chart"],
    "contour heatmap": ["multiple line chart", "multi-axis chart"],
    "reaction energy profile diagram": ["multi spectra chart", "multiple line chart"],
    "bar chart": ["multiple line chart", "spectra chart", "multi-axis chart"],
}
SIM_OK = {"reaction energy profile diagram", "multi spectra chart", "multiple line chart", "contour heatmap"}

# ---------------------------------------------------------------------------
# Base de conhecimento (por material)
# kind: dielectric | semiconductor | metal | conductor
# ---------------------------------------------------------------------------
M = dict
ALD_MATERIALS = [
    M(film="Al2O3", pre="TMA", co=["H2O", "O3", "O2 plasma"], subs=["Si(100)", "SiO2/Si", "GaN", "InP"], kind="dielectric",
      xps=("Al 2p", [("Al-O", 74.6), ("Al-OH", 75.8)]), xrd=[],
      ftir=[("Al-O stretch", 720), ("O-H stretch", 3350), ("C-H stretch", 2920), ("Al-OH bend", 1050)],
      qms=["CH4", "C2H6", "CO2", "H2O"], raman=[]),
    M(film="HfO2", pre="TEMAHf", co=["H2O", "O3", "O2 plasma"], subs=["Si(100)", "Ge", "TiN"], kind="dielectric",
      xps=("Hf 4f", [("Hf 4f7/2", 16.9), ("Hf 4f5/2", 18.6)]),
      xrd=[("(-111)", 28.3), ("(111)", 31.6), ("(002)", 34.4), ("(220)", 50.5)],
      ftir=[("Hf-O stretch", 520), ("O-H stretch", 3400), ("C-N stretch", 1100)],
      qms=["HNEtMe", "CO2", "H2O", "CH4"], raman=[("Ag", 132), ("Bg", 382), ("Ag'", 497)]),
    M(film="ZrO2", pre="TEMAZr", co=["H2O", "O3"], subs=["Si(100)", "TiN", "Pt"], kind="dielectric",
      xps=("Zr 3d", [("Zr 3d5/2", 182.2), ("Zr 3d3/2", 184.6)]),
      xrd=[("(101)", 30.2), ("(110)", 35.2), ("(112)", 50.4), ("(211)", 60.0)],
      ftir=[("Zr-O stretch", 480), ("O-H stretch", 3400), ("C-H stretch", 2950)],
      qms=["HNEtMe", "CO2", "H2O"], raman=[("Eg", 148), ("A1g", 265), ("Eg'", 474)]),
    M(film="TiO2", pre="TTIP", co=["H2O", "O3", "O2 plasma"], subs=["Si(100)", "glass", "FTO"], kind="semiconductor",
      xps=("Ti 2p", [("Ti 2p3/2", 458.8), ("Ti 2p1/2", 464.5)]),
      xrd=[("A(101)", 25.3), ("A(004)", 37.8), ("A(200)", 48.0), ("A(105)", 53.9)],
      ftir=[("Ti-O stretch", 450), ("O-H stretch", 3400), ("C-H stretch", 2970)],
      qms=["C3H6", "C3H7OH", "H2O", "CO2"], raman=[("Eg", 144), ("B1g", 397), ("A1g", 516), ("Eg'", 639)]),
    M(film="ZnO", pre="DEZ", co=["H2O", "O3"], subs=["Si(100)", "sapphire", "PET"], kind="semiconductor",
      xps=("Zn 2p", [("Zn 2p3/2", 1021.8), ("Zn 2p1/2", 1044.9)]),
      xrd=[("(100)", 31.8), ("(002)", 34.4), ("(101)", 36.3), ("(110)", 56.6)],
      ftir=[("Zn-O stretch", 430), ("O-H stretch", 3420), ("C-H stretch", 2960)],
      qms=["C2H6", "H2O", "C2H4"], raman=[("E2 low", 99), ("E2 high", 437), ("A1(LO)", 574)], tco=True),
    M(film="TiN", pre="TDMAT", co=["N2 plasma", "NH3", "N2/H2 plasma"], subs=["SiO2/Si", "Si(100)"], kind="conductor",
      xps=("Ti 2p", [("Ti-N", 455.1), ("Ti-O-N", 456.7), ("Ti-O", 458.6)]),
      xrd=[("(111)", 36.7), ("(200)", 42.6), ("(220)", 61.8)], ftir=[], qms=["HNMe2", "CH4", "H2"], raman=[]),
    M(film="SiO2", pre="BDEAS", co=["O2 plasma", "O3"], subs=["Si(100)", "GaN"], kind="dielectric",
      xps=("Si 2p", [("Si-Si", 99.3), ("Si-O", 103.4)]), xrd=[],
      ftir=[("Si-O-Si stretch", 1075), ("Si-O-Si rocking", 450), ("Si-OH", 940), ("O-H stretch", 3400)],
      qms=["HNEt2", "CO2", "H2O"], raman=[]),
    M(film="Ga2O3", pre="TMGa", co=["O2 plasma", "O3"], subs=["sapphire", "Si(100)"], kind="semiconductor",
      xps=("Ga 3d", [("Ga-O", 20.5), ("O 2s", 23.4)]),
      xrd=[("(-201)", 18.9), ("(-401)", 30.1), ("(002)", 31.7), ("(111)", 35.2)],
      ftir=[("Ga-O stretch", 680), ("O-H stretch", 3400), ("C-H stretch", 2950)], qms=["CH4", "CO2", "H2O"], raman=[]),
    M(film="In2O3", pre="TMIn", co=["H2O", "O3"], subs=["glass", "Si(100)"], kind="semiconductor",
      xps=("In 3d", [("In 3d5/2", 444.4), ("In 3d3/2", 452.0)]),
      xrd=[("(222)", 30.6), ("(400)", 35.5), ("(440)", 51.0), ("(622)", 60.7)],
      ftir=[("In-O stretch", 600), ("O-H stretch", 3380)], qms=["CH4", "H2O", "CO2"], raman=[], tco=True),
    M(film="Pt", pre="MeCpPtMe3", co=["O2", "O2 plasma"], subs=["Al2O3", "SiO2/Si"], kind="metal",
      xps=("Pt 4f", [("Pt 4f7/2", 71.2), ("Pt 4f5/2", 74.5)]),
      xrd=[("(111)", 39.8), ("(200)", 46.2), ("(220)", 67.5)], ftir=[], qms=["CO2", "H2O", "CH4"], raman=[]),
    M(film="Ru", pre="Ru(EtCp)2", co=["O2", "O2 plasma"], subs=["TiN", "SiO2/Si"], kind="metal",
      xps=("Ru 3d", [("Ru 3d5/2", 280.1), ("Ru 3d3/2", 284.3)]),
      xrd=[("(100)", 38.4), ("(002)", 42.2), ("(101)", 44.0)], ftir=[], qms=["CO2", "H2O"], raman=[]),
    M(film="AlN", pre="TMA", co=["NH3 plasma", "N2/H2 plasma"], subs=["Si(111)", "sapphire"], kind="dielectric",
      xps=("N 1s", [("Al-N", 396.9), ("N-O", 398.6)]),
      xrd=[("(100)", 33.2), ("(002)", 36.0), ("(101)", 37.9)],
      ftir=[("Al-N stretch", 680), ("N-H stretch", 3300), ("C-H stretch", 2920)], qms=["CH4", "NH3", "H2"],
      raman=[("E2 high", 657), ("A1(TO)", 611)]),
    M(film="MoS2", pre="Mo(CO)6", co=["H2S", "H2S plasma"], subs=["SiO2/Si", "sapphire"], kind="semiconductor",
      xps=("Mo 3d", [("Mo 3d5/2", 229.3), ("Mo 3d3/2", 232.5), ("S 2s", 226.6)]),
      xrd=[("(002)", 14.4), ("(100)", 32.7), ("(105)", 49.8)], ftir=[], qms=["CO", "H2"],
      raman=[("E12g", 383), ("A1g", 408)]),
    M(film="Co3O4", pre="CoCp2", co=["O3", "O2 plasma"], subs=["Si(100)", "SiO2/Si"], kind="semiconductor",
      xps=("Co 2p", [("Co3+", 779.6), ("Co2+", 781.0)]),
      xrd=[("(220)", 31.3), ("(311)", 36.8), ("(400)", 44.8), ("(511)", 59.4)],
      ftir=[("Co3+-O", 570), ("Co2+-O", 665)], qms=["CO2", "H2O", "C5H6"], raman=[("A1g", 691), ("F2g", 521), ("Eg", 482)]),
    M(film="SnO2", pre="TDMASn", co=["H2O2", "H2O", "O2 plasma"], subs=["glass", "Si(100)"], kind="semiconductor",
      xps=("Sn 3d", [("Sn 3d5/2", 486.6), ("Sn 3d3/2", 495.0)]),
      xrd=[("(110)", 26.6), ("(101)", 33.9), ("(211)", 51.8)],
      ftir=[("Sn-O stretch", 620), ("O-H stretch", 3400)], qms=["HNMe2", "H2O"], raman=[("A1g", 632), ("Eg", 476)], tco=True),
    M(film="Ta2O5", pre="PDMAT", co=["H2O", "O3"], subs=["Si(100)", "TiN"], kind="dielectric",
      xps=("Ta 4f", [("Ta 4f7/2", 26.5), ("Ta 4f5/2", 28.4)]), xrd=[],
      ftir=[("Ta-O stretch", 650), ("O-H stretch", 3400)], qms=["HNMe2", "H2O"], raman=[]),
    M(film="NiO", pre="Ni(dmamb)2", co=["O3", "H2O"], subs=["Si(100)", "ITO"], kind="semiconductor",
      xps=("Ni 2p", [("Ni2+", 854.0), ("Ni3+", 855.7)]),
      xrd=[("(111)", 37.3), ("(200)", 43.3), ("(220)", 62.9)], ftir=[("Ni-O stretch", 420)], qms=["CO2", "H2O"], raman=[]),
    M(film="W", pre="WF6", co=["Si2H6", "B2H6"], subs=["TiN", "SiO2/Si"], kind="metal",
      xps=("W 4f", [("W 4f7/2", 31.4), ("W 4f5/2", 33.6)]),
      xrd=[("(110)", 40.3), ("(200)", 58.3), ("(211)", 73.2)], ftir=[], qms=["SiF4", "HF", "H2"], raman=[]),
]
ALE_MATERIALS = [
    M(film="Al2O3", a="HF", b="TMA", plasma=False, kind="dielectric", xps=("Al 2p", [("Al-O", 74.6), ("Al-F", 76.4)]), xrd=[],
      ftir=[("Al-O stretch", 720), ("Al-F stretch", 650)], qms=["AlF(CH3)2", "CH4", "H2O"], raman=[]),
    M(film="HfO2", a="HF", b="DMAC", plasma=False, kind="dielectric", xps=("Hf 4f", [("Hf-O", 16.9), ("Hf-F", 18.3)]),
      xrd=[("(-111)", 28.3), ("(111)", 31.6)], ftir=[("Hf-O stretch", 520), ("Hf-F stretch", 610)],
      qms=["HfCl(CH3)", "H2O", "CH3F"], raman=[]),
    M(film="ZrO2", a="HF", b="SiCl4", plasma=False, kind="dielectric", xps=("Zr 3d", [("Zr-O", 182.2), ("Zr-F", 183.9)]),
      xrd=[("(101)", 30.2), ("(110)", 35.2)], ftir=[("Zr-O stretch", 480), ("Zr-F stretch", 600)], qms=["SiF4", "ZrCl4", "H2O"], raman=[]),
    M(film="Si", a="Cl2 plasma", b="Ar+ ions", plasma=True, kind="semiconductor",
      xps=("Si 2p", [("Si-Si", 99.3), ("SiClx", 100.6), ("Si-O", 103.2)]), xrd=[("(111)", 28.4), ("(220)", 47.3)],
      ftir=[], qms=["SiCl2", "SiCl4"], raman=[("TO", 520)], oes=["Cl I", "Ar I", "SiCl"]),
    M(film="SiO2", a="C4F8 plasma", b="Ar+ ions", plasma=True, kind="dielectric",
      xps=("C 1s", [("C-C", 284.8), ("CF", 287.3), ("CF2", 291.2)]), xrd=[],
      ftir=[("Si-O-Si stretch", 1075), ("C-F stretch", 1230)], qms=["SiF4", "CO", "COF2"], raman=[], oes=["CF2", "Ar I", "CO"]),
    M(film="GaN", a="Cl2 plasma", b="Ar+ ions", plasma=True, kind="semiconductor", xps=("Ga 3d", [("Ga-N", 19.8), ("Ga-Cl", 21.0)]),
      xrd=[("(002)", 34.6), ("(101)", 36.9)], ftir=[], qms=["GaCl3", "N2"], raman=[("E2 high", 568), ("A1(LO)", 735)],
      oes=["Cl I", "Ar I", "Ga I"]),
    M(film="TiN", a="O3", b="HF", plasma=False, kind="conductor", xps=("Ti 2p", [("Ti-N", 455.1), ("Ti-O", 458.6), ("Ti-F", 460.0)]),
      xrd=[("(111)", 36.7), ("(200)", 42.6)], ftir=[], qms=["TiF4", "H2O", "NO"], raman=[]),
    M(film="W", a="O3", b="WF6", plasma=False, kind="metal", xps=("W 4f", [("W0", 31.4), ("WO3", 35.8)]),
      xrd=[("(110)", 40.3), ("(200)", 58.3)], ftir=[], qms=["WO2F2", "O2"], raman=[]),
    M(film="ZnO", a="HF", b="TMA", plasma=False, kind="semiconductor", xps=("Zn 2p", [("Zn 2p3/2", 1021.8), ("Zn-F", 1022.9)]),
      xrd=[("(002)", 34.4), ("(101)", 36.3)], ftir=[("Zn-O stretch", 430), ("Zn-F stretch", 520)],
      qms=["Zn(CH3)2", "AlF(CH3)2", "H2O"], raman=[("E2 high", 437), ("A1(LO)", 574)]),
    M(film="Ge", a="Cl2 plasma", b="Ar+ ions", plasma=True, kind="semiconductor",
      xps=("Ge 3d", [("Ge-Ge", 29.4), ("GeClx", 30.6), ("GeO2", 32.5)]), xrd=[("(111)", 27.3), ("(220)", 45.3)],
      ftir=[], qms=["GeCl2", "GeCl4"], raman=[("TO", 300)], oes=["Cl I", "Ar I", "Ge I"]),
    M(film="MoS2", a="O2 plasma", b="Ar+ ions", plasma=True, kind="semiconductor", xps=("Mo 3d", [("Mo-S", 229.3), ("MoO3", 232.9)]),
      xrd=[("(002)", 14.4)], ftir=[], qms=["SO2", "MoO3"], raman=[("E12g", 383), ("A1g", 408)], oes=["O I", "Ar I", "SO"]),
    M(film="Cu", a="O2 plasma", b="hfacH", plasma=True, kind="metal", xps=("Cu 2p", [("Cu0", 932.6), ("Cu2+", 934.4)]),
      xrd=[("(111)", 43.3), ("(200)", 50.4)], ftir=[], qms=["Cu(hfac)2", "H2O"], raman=[], oes=["O I", "O2+", "Cu I"]),
    M(film="InGaAs", a="Cl2 plasma", b="Ar+ ions", plasma=True, kind="semiconductor", xps=("As 3d", [("As-Ga", 41.0), ("As-O", 44.2)]),
      xrd=[], ftir=[], qms=["AsCl3", "InCl3", "GaCl3"], raman=[], oes=["Cl I", "Ar I", "As I"]),
    M(film="Ru", a="O2 plasma", b="Ar+ ions", plasma=True, kind="metal", xps=("Ru 3d", [("Ru0", 280.1), ("RuO2", 280.8)]),
      xrd=[("(101)", 44.0)], ftir=[], qms=["RuO4", "O2"], raman=[], oes=["O I", "Ar I", "Ru I"]),
    M(film="Si3N4", a="CH3F plasma", b="Ar+ ions", plasma=True, kind="dielectric", xps=("N 1s", [("Si-N", 397.6), ("N-O", 399.2)]),
      xrd=[], ftir=[("Si-N stretch", 840), ("N-H stretch", 3340)], qms=["SiF4", "HCN"], raman=[], oes=["CF2", "H α", "CN"]),
]

JOURNAL_FIG = ["Fig. {n}.", "FIG. {n}.", "Figure {n}.", "Fig. {n}", "Figure {n}:"]


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def fmt(v: float, d: int) -> str:
    s = f"{v:.{d}f}"
    return s[1:] if s.startswith("-") and float(s) == 0 else s


def md_table(headers: List[str], rows: List[List[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    return "\n".join(out + ["| " + " | ".join(r) + " |" for r in rows])


def gauss(x, mu, a, w):
    return a * np.exp(-0.5 * ((x - mu) / w) ** 2)


def nums_of(rows) -> List[str]:
    out = []
    for r in rows:
        for c in r:
            out += re.findall(r"-?\d+(?:\.\d+)?", c)
    return out


def xfmt(xs):
    return 0 if all(float(x).is_integer() for x in xs) else 2


def side_axis(h: str, side: str) -> str:
    return h[:-1] + f", {side} axis)" if h.endswith(")") else f"{h} ({side} axis)"


class Retry(Exception):
    pass


@dataclass
class Ctx:
    rng: random.Random
    domain: str
    mat: dict
    sim: bool
    co: str = ""
    sub: str = ""
    energy_unit: str = "eV"
    used: Set[str] = field(default_factory=set)  # técnicas / grandezas já usadas na figura

    @property
    def film(self):
        return self.mat["film"]

    @property
    def ald(self):
        return self.domain == ALD

    @property
    def plasma(self):
        return ("plasma" in self.co) if self.ald else self.mat["plasma"]

    @property
    def process(self):
        if self.ald:
            return "PEALD" if self.plasma else "thermal ALD"
        return "plasma ALE" if self.plasma else "thermal ALE"

    @property
    def reactants(self):
        return (self.mat["pre"], self.co) if self.ald else (self.mat["a"], self.mat["b"])

    def claim(self, key: str):
        if key in self.used:
            raise Retry(key)
        self.used.add(key)


@dataclass
class Panel:
    table: str
    plot: Callable
    caption: str
    numbers: List[str]
    tails: List[str] = field(default_factory=list)


MARKERS = ["o", "s", "^", "D", "v", "p", "*", "h"]
LINES = ["-", "--", ":", "-."]


def style_ax(ax, r):
    if r.random() < 0.45:
        ax.grid(True, ls=r.choice(["-", "--", ":"]), alpha=0.35)
    ax.tick_params(direction=r.choice(["in", "out"]))


def series_colors(r, n):
    cmap = r.choice(["tab10", "Set1", "Dark2", "viridis", "plasma", "cividis"])
    cm = plt.get_cmap(cmap)
    if cmap in ("viridis", "plasma", "cividis"):
        return [cm(0.1 + 0.8 * i / max(1, n - 1)) for i in range(n)]
    return [cm(i) for i in range(n)]


# ---------------------------------------------------------------------------
# Parâmetros de processo e grandezas (coerentes com o material)
# ---------------------------------------------------------------------------

def proc_param(ctx: Ctx):
    r = ctx.rng
    p1, p2 = ctx.reactants
    if ctx.ald:
        opts = [
            ("Substrate Temperature (°C)", "deposition temperature", lambda: r.sample(range(100, 401, 25), r.randint(6, 8))),
            (f"{p1} Pulse Time (s)", f"{p1} pulse length", lambda: r.sample([0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0], r.randint(5, 7))),
            ("Number of ALD Cycles", "number of cycles", lambda: r.sample(range(25, 501, 25), r.randint(5, 8))),
            ("Purge Time (s)", "purge duration", lambda: r.sample([1, 2, 3, 5, 8, 10, 15, 20, 30], r.randint(5, 7))),
            (f"{p2} Exposure Time (s)", f"{p2} exposure", lambda: r.sample([0.1, 0.2, 0.5, 1, 2, 4, 6, 10], r.randint(5, 7))),
        ]
        if ctx.plasma:
            opts.append(("Plasma Power (W)", "plasma power", lambda: r.sample(range(50, 501, 50), r.randint(5, 7))))
    else:
        opts = [
            ("Etch Temperature (°C)", "etch temperature", lambda: r.sample(range(150, 351, 25), r.randint(5, 7))),
            ("Number of ALE Cycles", "number of cycles", lambda: r.sample(range(10, 301, 10), r.randint(5, 8))),
            (f"{p1} Exposure Time (s)", f"{p1} exposure", lambda: r.sample([0.1, 0.25, 0.5, 1, 2, 3, 5, 8], r.randint(5, 7))),
        ]
        if ctx.plasma:
            opts += [("Ion Energy (eV)", "ion energy", lambda: r.sample(range(10, 121, 10), r.randint(6, 8))),
                     ("RF Bias Power (W)", "RF bias power", lambda: r.sample(range(10, 151, 10), r.randint(5, 7)))]
    r.shuffle(opts)
    for name, phrase, gen in opts:
        if "x:" + name not in ctx.used:
            ctx.used.add("x:" + name)
            return name, phrase, [float(x) for x in sorted(gen())]
    raise Retry("no free x parameter")


def quantities(ctx: Ctx, secondary=False, xh: str = ""):
    k = ctx.mat["kind"]
    oxide_like = k in ("dielectric", "semiconductor")
    if ctx.ald:
        q = [("Growth Per Cycle (Å/cycle)", "growth per cycle", 0.6, 2, "grow"), ("Thickness (nm)", "film thickness", 40, 1, "grow")]
        sec = [("Carbon Content (at.%)", "carbon content", 5, 1, "dec"), ("Surface Roughness (nm)", "RMS roughness", 1.2, 2, "dec"),
               ("Density (g/cm³)", "film density", 5.0, 2, "prop")]
        if oxide_like:
            sec += [("Refractive Index", "refractive index", 2.0, 3, "prop")]
        if k in ("metal", "conductor") or ctx.mat.get("tco"):
            sec += [("Resistivity (µΩ·cm)", "resistivity", 300 if k != "semiconductor" else 2000, 0, "dec")]
        if k in ("semiconductor",):
            sec += [("Optical Band Gap (eV)", "optical band gap", 3.4, 2, "prop")]
        q += sec[:1]
    else:
        q = [("Etch Per Cycle (Å/cycle)", "etch per cycle", 1.2, 2, "grow"), ("Thickness Removed (nm)", "removed thickness", 15, 1, "grow"),
             ("Mass Change per Cycle (ng/cm²)", "mass change per cycle", 40, 1, "grow")]
        sec = [("Surface Roughness (nm)", "RMS roughness", 0.8, 2, "dec"), ("Residual Halogen (at.%)", "residual halogen content", 6, 1, "dec")]
        if ctx.plasma:
            sec.append(("Etch Selectivity", f"etch selectivity over the mask", 20, 1, "dec"))
        if k in ("metal", "conductor"):
            sec.append(("Resistivity (µΩ·cm)", "resistivity", 30, 1, "dec"))
    if "Cycles" in xh:  # grandezas "por ciclo" não variam com o número de ciclos
        q = [p for p in q if "per cycle" not in p[0].lower()]
    pool = [p for p in (sec if secondary else q) if "q:" + p[0] not in ctx.used]
    if not pool and not secondary:
        pool = [p for p in sec if "q:" + p[0] not in ctx.used]
    if not pool:
        raise Retry("no free quantity")
    p = ctx.rng.choice(pool)
    ctx.used.add("q:" + p[0])
    return p


def curve(r, xs, shape):
    x0, x1 = xs[0], xs[-1]
    L = (x1 - x0) or 1.0
    if shape == "sat":
        tau = L * r.uniform(0.1, 0.4)
        return lambda x: 1 - math.exp(-(x - x0 + L * 0.05) / tau)
    if shape == "lin":
        return lambda x: (x - x0 + L * 0.1) / L
    if shape == "window":
        a, b = x0 + L * 0.3, x0 + L * 0.65
        return lambda x: 0.75 - (0.25 * (a - x) / (a - x0) if x < a else 0) + (0.4 * (x - b) / (x1 - b) if x > b else 0)
    return lambda x: 1 - 0.6 * (x - x0) / L


def series_values(r, xs, scale, d, kind, shape):
    f = curve(r, xs, shape)
    if kind == "prop":
        k = r.uniform(0.88, 0.98)
        return [round(scale * (k + 0.1 * f(x)), d) for x in xs]
    if kind == "dec":
        g = curve(r, xs, "dec")
        k = r.uniform(0.7, 1.3)
        return [round(scale * k * (0.3 + g(x)), d) for x in xs]
    k = r.uniform(0.6, 1.2)
    return [round(scale * k * f(x) + scale * 0.03, d) for x in xs]


# ---------------------------------------------------------------------------
# Geradores de painel
# ---------------------------------------------------------------------------

def techniques(ctx: Ctx, stacked=False):
    m, t = ctx.mat, []
    if m["xps"]:
        t.append("XPS")
    if m["xrd"]:
        t.append("XRD")
    if m["ftir"]:
        t.append("FTIR")
    if m["raman"]:
        t.append("Raman")
    return [x for x in t if "t:" + x not in ctx.used]


def spectrum_spec(ctx: Ctx, tech: str):
    r, m = ctx.rng, ctx.mat
    if tech == "XPS":
        core, peaks = m["xps"]
        return dict(peaks=[(a, round(be + r.uniform(-0.3, 0.3), 1)) for a, be in peaks], d=1, w=0.7, rev=True,
                    xl="Binding Energy (eV)", xh="Binding Energy (eV)", label="Peak Assignment", core=core)
    if tech == "XRD":
        return dict(peaks=[(h, round(t + r.uniform(-0.2, 0.2), 1)) for h, t in m["xrd"]], d=1, w=0.35, rev=False,
                    xl="2θ (degree)", xh="2θ (°)", label="Reflection")
    if tech == "Raman":
        return dict(peaks=[(a, float(round(p + r.uniform(-3, 3)))) for a, p in m["raman"]], d=0, w=7, rev=False,
                    xl="Raman Shift (cm$^{-1}$)", xh="Raman Shift (cm⁻¹)", label="Raman Mode")
    bands = r.sample(m["ftir"], min(len(m["ftir"]), r.randint(2, 4)))
    return dict(peaks=[(b, float(round(p + r.uniform(-12, 12)))) for b, p in bands], d=0, w=35, rev=True,
                xl="Wavenumber (cm$^{-1}$)", xh="Wavenumber (cm⁻¹)", label="Band Assignment")


def tech_phrase(ctx: Ctx, tech: str, spec, plural=False):
    s = "s" if plural else ""
    return {"XPS": f"high-resolution {spec.get('core', '')} XPS spectr{'a' if plural else 'um'}",
            "XRD": f"GIXRD pattern{s}", "Raman": f"Raman spectr{'a' if plural else 'um'}",
            "FTIR": f"FTIR absorbance spectr{'a' if plural else 'um'}"}[tech]


def p_spectra(ctx: Ctx) -> Panel:
    if ctx.sim:
        raise Retry("spectra are experimental")
    r = ctx.rng
    opts = techniques(ctx)
    if not opts:
        raise Retry("no technique")
    tech = r.choice(opts)
    ctx.claim("t:" + tech)
    sp = spectrum_spec(ctx, tech)
    peaks = sorted(sp["peaks"], key=lambda p: p[1])
    big = tech == "XPS" and r.random() < 0.6
    yl = "Intensity (counts/s)" if big else ("Absorbance (a.u.)" if tech == "FTIR" else "Intensity (a.u.)")
    ints = [round(r.uniform(800, 9000), -1) if big else round(r.uniform(0.15, 1.0), 2) for _ in peaks]
    di = 0 if big else 2
    rows = [[a, fmt(p, sp["d"]), fmt(i, di)] for (a, p), i in zip(peaks, ints)]
    hdr = [sp["label"], sp["xh"], yl]
    pos = [p for _, p in peaks]
    w = sp["w"]
    lo, hi = min(pos) - 8 * w - 2, max(pos) + 8 * w + 2
    fitted = tech == "XPS" and len(peaks) > 1 and r.random() < 0.6
    where = "film" if ctx.ald else "surface after ALE"
    cap = f"{tech_phrase(ctx, tech, sp)} of the {ctx.film} {where}"
    if fitted:
        cap += " with the fitted components"

    def plot(ax):
        x = np.linspace(lo, hi, 1500)
        comps = [gauss(x, p, i, w) for p, i in zip(pos, ints)]
        ax.plot(x, np.sum(comps, axis=0), color=r.choice(["k", "C0", "navy", "darkred"]), lw=1.4)
        if fitted:
            for c in comps:
                ax.plot(x, c, ls="--", lw=0.9)
        for (a, p), i in zip(peaks, ints):
            ax.annotate(f"{a}\n{fmt(p, sp['d'])}", (p, i), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
        ax.set_xlim(lo, hi)
        if sp["rev"]:
            ax.invert_xaxis()
        ax.set_ylim(0, max(ints) * 1.35)
        ax.set_xlabel(sp["xl"])
        ax.set_ylabel(yl)
        style_ax(ax, r)

    tails = ["The dashed lines are the fitted components."] if fitted else []
    return Panel(md_table(hdr, rows), plot, cap, nums_of(rows), tails)


def p_stacked(ctx: Ctx) -> Panel:
    if ctx.sim:
        raise Retry("stacked spectra are experimental")
    r = ctx.rng
    opts = [t for t in techniques(ctx) if t != "XPS" or r.random() < 0.3]
    if not opts:
        raise Retry("no technique")
    tech = r.choice(opts)
    ctx.claim("t:" + tech)
    sp = spectrum_spec(ctx, tech)
    peaks = sorted(sp["peaks"], key=lambda p: p[1])
    kinds = ["temp", "cycles"] + (["anneal"] if ctx.ald else [])
    kind = r.choice([k for k in kinds if "c:" + k not in ctx.used] or kinds)
    ctx.used.add("c:" + kind)
    n = r.randint(2, 4)
    if kind == "temp":
        conds = sorted(r.sample(range(150, 401, 50), n))
        labels = [f"{c} °C" for c in conds]
        cphr = "deposited at different substrate temperatures" if ctx.ald else "etched at different temperatures"
    elif kind == "anneal":
        conds = sorted(r.sample(range(300, 901, 100), n - 1))
        labels = ["as-deposited"] + [f"{c} °C" for c in conds]
        cphr = "in the as-deposited state and after post-deposition annealing"
    else:
        conds = sorted(r.sample(range(50, 501, 50), n))
        labels = [f"{c} cycles" for c in conds]
        cphr = "after increasing numbers of cycles"
    up = ctx.ald
    inten = []
    for j in range(len(labels)):
        frac = (j + 1) / len(labels)
        fac = 0.4 + 0.6 * frac if up else 1.1 - 0.6 * frac
        inten.append([None if (j == 0 and up and r.random() < 0.25) else round(min(1.0, r.uniform(0.35, 1.0) * fac), 2) for _ in peaks])
    hdr = [sp["xh"], sp["label"]] + [f"Intensity {l} (a.u.)" for l in labels]
    rows = [[fmt(p, sp["d"]), a] + ["-" if inten[j][k] is None else fmt(inten[j][k], 2) for j in range(len(labels))]
            for k, (a, p) in enumerate(peaks)]
    pos = [p for _, p in peaks]
    w = sp["w"]
    lo, hi = min(pos) - 10 * w, max(pos) + 10 * w
    cols = series_colors(r, len(labels))
    off = r.uniform(1.15, 1.4)
    cap = f"{tech_phrase(ctx, tech, sp, plural=True)} of {ctx.film} {'films' if ctx.ald else 'samples'} {cphr}"

    def plot(ax):
        x = np.linspace(lo, hi, 1500)
        for j, l in enumerate(labels):
            y = sum(gauss(x, p, inten[j][k] or 0.0, w) for k, p in enumerate(pos)) + j * off
            ax.plot(x, y, color=cols[j], lw=1.2)
            ax.text(0.98, (j * off + 0.1) / (len(labels) * off + 0.3), l, transform=ax.transAxes, ha="right", fontsize=7, color=cols[j])
            if j == len(labels) - 1:
                for k, p in enumerate(pos):
                    if inten[j][k] is not None:
                        ax.text(p, j * off + inten[j][k] + 0.05, peaks[k][0], ha="center", fontsize=6.5)
        if sp["rev"]:
            ax.invert_xaxis()
        ax.set_ylim(-0.1, len(labels) * off + 0.3)
        ax.set_yticks([])
        ax.set_xlabel(sp["xl"])
        ax.set_ylabel("Intensity (a.u., offset)")
        style_ax(ax, r)

    rows_n = [[c for c in row if c != "-"] for row in rows]
    return Panel(md_table(hdr, rows), plot, cap, nums_of(rows_n), ["Curves are vertically offset for clarity."])


def p_multi_spectra(ctx: Ctx) -> Panel:
    r = ctx.rng
    p1, p2 = ctx.reactants
    if ctx.sim:
        kinds = ["pressure", "coverage"]
    else:
        kinds = ["qms"] + (["oes"] if ctx.plasma else []) + (["pl"] if ctx.mat["kind"] == "semiconductor" and ctx.ald else [])
    kinds = [k for k in kinds if "t:" + k not in ctx.used]
    if not kinds:
        raise Retry("no multi-spectra kind")
    kind = r.choice(kinds)
    ctx.claim("t:" + kind)
    proc = "ALD" if ctx.ald else "ALE"
    if kind == "qms":
        species = r.sample(ctx.mat["qms"], min(len(ctx.mat["qms"]), r.randint(2, 3)))
        span = (0.0, r.choice([10.0, 20.0, 30.0]))
        xh, yh = "Time (s)", "QMS Signal (a.u.)"
        cap = f"in situ QMS signals of the reaction by-products during one {proc} cycle of {ctx.film}"
    elif kind == "oes":
        oes = ctx.mat.get("oes") or ["O I", "Ar I", "H α"] if not ctx.ald else (["N2 SPS", "H α", "N I"] if "N" in ctx.co else ["O I", "O2+", "CO"])
        species = r.sample(oes, min(len(oes), r.randint(2, 3)))
        span = (0.0, r.choice([5.0, 10.0, 15.0]))
        xh, yh = "Time (s)", "Emission Intensity (a.u.)"
        cap = f"optical emission traces recorded during the plasma step of {ctx.film} {ctx.process}"
    elif kind == "pl":
        species = r.sample(["as-deposited", "annealed in N2", "annealed in O2", "annealed in forming gas"], r.randint(2, 3))
        span = (300.0, 800.0)
        xh, yh = "Wavelength (nm)", "PL Intensity (a.u.)"
        cap = f"room-temperature photoluminescence spectra of {ctx.film} films after different post-deposition treatments"
    elif kind == "pressure":
        species = [p1, "Reaction Product", p2][: r.randint(2, 3)]
        span = (0.0, r.choice([1.0, 2.0, 3.0]))
        xh, yh = "Time (s)", "Normalized Partial Pressure (p/p0)"
        cap = f"simulated normalized partial pressures at the reactor outlet for a single {p1} dose"
    else:
        species = ["Adsorbed Precursor", "Intermediate", "Ligand Fragments"][: r.randint(2, 3)]
        span = (0.0, r.choice([0.5, 1.0, 2.0]))
        xh, yh = "Time (s)", "Surface Coverage (ML)"
        cap = f"simulated surface coverages of the adsorbed species during the {p1} half-cycle"
    L = span[1] - span[0]
    d = 0 if L >= 100 else (1 if L >= 5 else 2)
    pk = [(span[0] + L * r.uniform(0.15, 0.85), round(r.uniform(0.3, 1.0), 2), L * r.uniform(0.04, 0.1)) for _ in species]
    cand = sorted([round(span[0], d), round(span[1], d)] + [round(m, d) for m, _, _ in pk])
    keyx = []
    for x in cand:
        if not keyx or x - keyx[-1] > 0.04 * L:
            keyx.append(x)
    rows = [[fmt(x, d)] + [fmt(gauss(x, m, a, w), 2) for m, a, w in pk] for x in keyx]
    base, unit = yh.rsplit(" (", 1)
    hdr = [xh] + [f"{base} {s} ({unit}" for s in species]
    cols = series_colors(r, len(species))
    ls_on = r.random() < 0.4

    def plot(ax):
        x = np.linspace(span[0], span[1], 800)
        for (m, a, w), s, c, ls in zip(pk, species, cols, LINES):
            ax.plot(x, gauss(x, m, a, w), color=c, ls=ls if ls_on else "-", label=s, lw=1.4)
        ax.set_xlabel(xh)
        ax.set_ylabel(yh)
        ax.set_ylim(0, 1.2)
        ax.legend(fontsize=7, loc="upper right")
        style_ax(ax, r)

    return Panel(md_table(hdr, rows), plot, cap, nums_of(rows))


def p_multiple_line(ctx: Ctx) -> Panel:
    r = ctx.rng
    xh, xphr, xs = proc_param(ctx)
    qh, qphr, scale, d, kind = quantities(ctx, xh=xh)
    n = r.randint(2, 4)
    if ctx.sim:
        labels = r.sample(["model A", "model B", "with steric hindrance", "without steric hindrance", "Langmuir kinetics"], n)
    elif ctx.ald:
        labels = r.sample([f"on {s}" for s in ctx.mat["subs"]] + ["thermal" if ctx.plasma else "plasma-assisted"], min(n, len(ctx.mat["subs"]) + 1))
        if not ctx.plasma:
            labels = [l for l in labels if l != "plasma-assisted"] or labels
    else:
        others = ["SiO2", "Si3N4", "Al2O3", "HfO2", "TiN", "W", "Si", "ZrO2"]
        labels = [ctx.film] + r.sample([o for o in others if o != ctx.film], n - 1)
    if len(labels) < 2:
        raise Retry("too few series")
    shape = "lin" if "Cycles" in xh else r.choice(["sat", "window", "lin"])
    ys = [series_values(r, xs, scale, d, kind, shape) for _ in labels]
    xd = xfmt(xs)
    rows = [[fmt(x, xd)] + [fmt(ys[j][i], d) for j in range(len(labels))] for i, x in enumerate(xs)]
    base, unit = (qh.rsplit(" (", 1) + [""])[:2]
    hdr = [xh] + [f"{base} {l} ({unit}" if unit else f"{qh} {l}" for l in labels]
    logx = xs[0] > 0 and xs[-1] / xs[0] >= 20 and r.random() < 0.5
    err = (not ctx.sim) and r.random() < 0.3
    cols = series_colors(r, len(labels))
    mk = r.sample(MARKERS, len(labels))
    lss = [r.choice(LINES) for _ in labels]
    who = f"{ctx.film} films" if ctx.ald else "the different materials"
    cap = f"{'simulated ' if ctx.sim else ''}{qphr} of {who} as a function of {xphr}"
    if ctx.sim:
        cap += " for different surface reaction models"

    def plot(ax):
        for j, l in enumerate(labels):
            kw = dict(color=cols[j], marker=mk[j], ls=lss[j], label=l, ms=5, lw=1.2)
            if err:
                ax.errorbar(xs, ys[j], yerr=[abs(v) * 0.04 for v in ys[j]], capsize=2, **kw)
            else:
                ax.plot(xs, ys[j], **kw)
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(xh)
        ax.set_ylabel(qh)
        ax.legend(fontsize=7, loc="best", frameon=r.random() < 0.6)
        style_ax(ax, r)

    tails = (["Error bars represent the standard deviation of three measurements."] if err else []) + \
            (["The lines are guides to the eye."] if not ctx.sim else [])
    return Panel(md_table(hdr, rows), plot, cap, nums_of(rows), tails)


def p_multi_axis(ctx: Ctx) -> Panel:
    if ctx.sim:
        raise Retry("multi-axis is experimental")
    r = ctx.rng
    xh, xphr, xs = proc_param(ctx)
    q1, p1, s1, d1, k1 = quantities(ctx, xh=xh)
    q2, p2, s2, d2, k2 = quantities(ctx, secondary=True)
    shape = r.choice(["sat", "window", "lin"])
    y1 = series_values(r, xs, s1, d1, k1, shape)
    y2 = series_values(r, xs, s2, d2, "dec" if k2 != "prop" else "prop", "dec")
    if k2 == "prop":
        y2 = series_values(r, xs, s2, d2, "prop", "sat")
    xd = xfmt(xs)
    rows = [[fmt(x, xd), fmt(a, d1), fmt(b, d2)] for x, a, b in zip(xs, y1, y2)]
    hdr = [xh, side_axis(q1, "left"), side_axis(q2, "right")] if r.random() < 0.5 else [xh, q1, q2]
    c1, c2 = r.choice([("C0", "C3"), ("k", "r"), ("navy", "darkorange"), ("C2", "C4")])
    m1, m2 = r.sample(MARKERS, 2)
    ls2 = r.choice(["--", "-", ":"])
    arrows = r.random() < 0.5
    cap = f"{p1} (left axis) and {p2} (right axis) of {ctx.film} {'films' if ctx.ald else 'layers'} as a function of {xphr}"

    def plot(ax):
        ax.plot(xs, y1, color=c1, marker=m1, ls="-")
        ax.set_xlabel(xh)
        ax.set_ylabel(q1, color=c1)
        ax.tick_params(axis="y", colors=c1)
        ax2 = ax.twinx()
        ax2.plot(xs, y2, color=c2, marker=m2, ls=ls2)
        ax2.set_ylabel(q2, color=c2)
        ax2.tick_params(axis="y", colors=c2)
        if arrows:
            i = max(1, len(xs) // 4)
            ax.annotate("", xy=(xs[0], y1[0]), xytext=(xs[i], y1[i]), arrowprops=dict(arrowstyle="->", color=c1))
            ax2.annotate("", xy=(xs[-1], y2[-1]), xytext=(xs[-1 - i], y2[-1 - i]), arrowprops=dict(arrowstyle="->", color=c2))
        style_ax(ax, r)

    return Panel(md_table(hdr, rows), plot, cap, nums_of(rows), ["The arrows indicate the corresponding axis."] if arrows else [])


def p_heatmap(ctx: Ctx) -> Panel:
    r = ctx.rng
    kinds = (["window"] if ctx.sim else ["wafer", "window"])
    kinds = [k for k in kinds if "t:map-" + k not in ctx.used]
    if not kinds:
        raise Retry("no heatmap kind")
    kind = r.choice(kinds)
    ctx.claim("t:map-" + kind)
    nx, ny = r.randint(3, 5), r.randint(3, 4)
    p1, _ = ctx.reactants
    if kind == "window":
        if ctx.ald:
            xh, xv = f"{p1} Pulse Time (s)", sorted(r.sample([0.1, 0.2, 0.5, 1.0, 2.0, 5.0], nx))
        elif ctx.plasma:
            xh, xv = "Ion Energy (eV)", [float(v) for v in sorted(r.sample([20, 30, 40, 50, 60, 80], nx))]
        else:
            xh, xv = f"{p1} Exposure Time (s)", sorted(r.sample([0.25, 0.5, 1.0, 2.0, 4.0], nx))
        yh, yv = "Temperature (°C)", [float(v) for v in sorted(r.sample([150, 200, 250, 300, 350], ny))]
        vh, vd, base = ("GPC (Å/cycle)", 2, 0.8) if ctx.ald else ("EPC (Å/cycle)", 2, 1.0)
        cap = f"{'simulated' if ctx.sim else 'measured'} {'growth' if ctx.ald else 'etch'} per cycle of {ctx.film} mapped over the process window"
    else:
        R = r.choice([60, 75, 100, 140])
        xh, xv = "X Position (mm)", [float(v) for v in np.linspace(-R, R, nx).round(0)]
        yh, yv = "Y Position (mm)", [float(v) for v in np.linspace(-R, R, ny).round(0)]
        vh, vd, base = ("Thickness (nm)", 1, r.uniform(15, 60)) if ctx.ald else ("Etched Depth (nm)", 1, r.uniform(5, 30))
        cap = f"wafer map of the {ctx.film} {'film thickness' if ctx.ald else 'etched depth'} measured by spectroscopic ellipsometry"
    vals = [[round(base * (1 + r.uniform(-0.1, 0.1) + 0.05 * (i - ny / 2) / ny), vd) for _ in xv] for i in range(len(yv))]
    rows = [[fmt(x, xfmt(xv)), fmt(y, xfmt(yv)), fmt(vals[i][j], vd)] for i, y in enumerate(yv) for j, x in enumerate(xv)]
    annot = r.random() < 0.6
    cmap = r.choice(["viridis", "plasma", "inferno", "coolwarm", "magma", "cividis"])

    def plot(ax):
        im = ax.imshow(vals, origin="lower", cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(xv)), [fmt(x, xfmt(xv)) for x in xv])
        ax.set_yticks(range(len(yv)), [fmt(y, xfmt(yv)) for y in yv])
        ax.set_xlabel(xh)
        ax.set_ylabel(yh)
        plt.colorbar(im, ax=ax).set_label(vh)
        if annot:
            for i in range(len(yv)):
                for j in range(len(xv)):
                    ax.text(j, i, fmt(vals[i][j], vd), ha="center", va="center", fontsize=7, color="w")

    return Panel(md_table([xh, yh, vh], rows), plot, cap, nums_of(rows))


def p_energy(ctx: Ctx) -> Panel:
    if not ctx.sim:
        raise Retry("energy profiles are simulations")
    r = ctx.rng
    p1, p2 = ctx.reactants
    kinds = [("pre", f"{p1} Adsorbed", f"the {p1} half-reaction"), ("co", f"{p2} Adsorbed", f"the {p2} half-reaction"),
             ("lig", "Ligand Complex", "ligand elimination")]
    kinds = [k for k in kinds if "t:e-" + k[0] not in ctx.used]
    if not kinds:
        raise Retry("no energy kind")
    key, ads, phr = r.choice(kinds)
    ctx.claim("t:e-" + key)
    unit = ctx.energy_unit
    sc, d = (1, 2) if unit == "eV" else (96.5, 1)
    steps = ["Initial State", ads, "Transition State"] + r.sample([["Intermediate", "Final State"], ["Final State"]], 1)[0]
    two = r.random() < 0.5
    routes = [r.choice(["on -OH site", "on bare site"]), r.choice(["on -NH2 site", "on bridging O"])] if two else ["Pathway"]
    E = []
    for _ in routes:
        e, vals = 0.0, []
        for s in steps:
            if s == "Initial State":
                e = 0.0
            elif s == "Transition State":
                e += r.uniform(0.3, 1.2)
            else:
                e += -r.uniform(0.2, 1.3) if r.random() < 0.7 else r.uniform(0.05, 0.4)
            vals.append(round(e * sc, d))
        E.append(vals)
    hdr = ["Reaction Step"] + ([f"Energy ({unit})"] if not two else [f"Energy {ro} ({unit})" for ro in routes])
    rows = [[s] + [fmt(E[k][i], d) for k in range(len(routes))] for i, s in enumerate(steps)]
    cols = series_colors(r, len(routes))
    surf = ctx.film + (" surface" if ctx.ald else " surface during etching")
    cap = f"DFT energy profile{'s' if two else ''} of {phr} on the {surf}" + (" for two adsorption sites" if two else "")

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
        lo = min(min(v) for v in E)
        hi = max(max(v) for v in E)
        ax.set_ylim(lo - 0.15 * (hi - lo + sc * 0.1), hi + 0.25 * (hi - lo + sc * 0.1))
        if two:
            ax.legend(fontsize=7, loc="lower left")
        style_ax(ax, r)

    return Panel(md_table(hdr, rows), plot, cap, nums_of(rows), ["Energies are referenced to the initial state."])


def p_bar(ctx: Ctx) -> Panel:
    if ctx.sim:
        raise Retry("bar is experimental")
    r = ctx.rng
    qh, qphr, scale, d, kind = quantities(ctx)
    if "t:bar" not in ctx.used:
        ctx.used.add("t:bar")
        if ctx.ald:
            cats = list(ctx.mat["subs"]) + r.sample(["Si(100)", "SiO2/Si", "TiN", "Pt", "Cu", "glass", "sapphire"], 2)
            cats = list(dict.fromkeys(cats))[: r.randint(3, 5)]
            first = "Substrate"
            cap = f"{qphr} of {ctx.film} on different substrates"
        else:
            others = ["SiO2", "Si3N4", "Al2O3", "HfO2", "TiN", "W", "Si", "ZrO2"]
            cats = [ctx.film] + r.sample([o for o in others if o != ctx.film], r.randint(2, 4))
            first = "Material"
            cap = f"{qphr} of {ctx.film} compared with other materials under identical ALE conditions"
        vals = [round(scale * (0.92 + 0.1 * r.random()) if kind == "prop" else scale * r.uniform(0.2, 1.3), d) for _ in cats]
        rows = [[c, fmt(v, d)] for c, v in zip(cats, vals)]
        color, hatch, lab = r.choice(["C0", "gray", "teal", "indianred"]), r.choice(["", "", "//"]), r.random() < 0.6

        def plot(ax):
            b = ax.bar(cats, vals, color=color, edgecolor="k", hatch=hatch)
            if lab:
                ax.bar_label(b, labels=[fmt(v, d) for v in vals], fontsize=7)
            ax.set_ylabel(qh)
            ax.tick_params(axis="x", labelsize=7)
            style_ax(ax, r)
        return Panel(md_table([first, qh], rows), plot, cap, nums_of(rows))
    xh, xphr, xs = proc_param(ctx)
    if "Cycles" in xh and "per cycle" in qh.lower():
        raise Retry("per-cycle quantity vs cycles")
    vals = series_values(r, xs, scale, d, kind, "lin")
    vals = [round(v * r.uniform(0.9, 1.1), d) for v in vals]
    rows = [[fmt(x, xfmt(xs)), fmt(v, d)] for x, v in zip(xs, vals)]
    m, c = r.choice(MARKERS), r.choice(["k", "C1", "C2"])

    def plot(ax):
        ax.scatter(xs, vals, marker=m, s=35, c=c)
        ax.set_xlabel(xh)
        ax.set_ylabel(qh)
        style_ax(ax, r)
    return Panel(md_table([xh, qh], rows), plot, f"{qphr} of individual {ctx.film} samples versus {xphr}", nums_of(rows),
                 ["Each point corresponds to one sample."])


GEN = {"stacked spectra chart": p_stacked, "multi spectra chart": p_multi_spectra, "spectra chart": p_spectra,
       "multiple line chart": p_multiple_line, "multi-axis chart": p_multi_axis, "contour heatmap": p_heatmap,
       "reaction energy profile diagram": p_energy, "bar chart": p_bar}

# ---------------------------------------------------------------------------
# Título e legenda
# ---------------------------------------------------------------------------
PURPOSE = ["for Gate Dielectric Applications", "for Diffusion Barrier Layers", "for Thin-Film Transistors",
           "for Surface Passivation", "for Catalytic Applications", "for Area-Selective Processing",
           "for Resistive Switching Memories", "for Gas Sensing", "for Microelectronic Interconnects",
           "for Energy Storage Electrodes", "for Optical Coatings", "for Flexible Electronics"]


ALE_APP = ["for Logic Devices", "for 3D NAND", "for Gate-All-Around Transistors", "for Photonic Devices",
           "for Advanced Patterning", "for Power Electronics", "for Quantum Devices", "for MEMS Fabrication",
           "for High-Aspect-Ratio Structures", "for Interconnect Scaling", "for FinFET Fabrication",
           "for Self-Aligned Patterning", "for 2D Material Devices", "for Optoelectronics",
           "for Nanoscale Device Fabrication"]
ETCH_MASKS = ["SiO2", "Si3N4", "Al2O3", "Photoresist", "TiN Hard Masks", "Si", "HfO2"]
ETCH_WAFERS = ["300 mm Wafers", "Patterned Trenches", "Fin Structures", "Nanowire Arrays", "Blanket Films"]


def make_title(ctx: Ctx, layout: List[str]) -> str:
    r, f = ctx.rng, ctx.film
    p1, p2 = ctx.reactants
    if ctx.sim:
        if "reaction energy profile diagram" in layout:
            pats = [f"First-Principles Study of {p1} and {p2} Surface Reactions in {f} {'Atomic Layer Deposition' if ctx.ald else 'Atomic Layer Etching'}",
                    f"Density Functional Theory Insights into the {'Growth' if ctx.ald else 'Etch'} Mechanism of {f} Using {p1}",
                    f"Reaction Pathways of {p1} on {f} Surfaces: A DFT and Kinetic Modeling Study",
                    f"Atomistic Simulation of {'Precursor Chemisorption' if ctx.ald else 'Surface Modification'} During {f} {'ALD' if ctx.ald else 'ALE'}",
                    f"Ab Initio Energetics of {p1} {'Adsorption' if ctx.ald else 'Surface Modification'} on {f} Surfaces",
                    f"Mechanistic Insights into {p2}-Driven {'Ligand Exchange' if ctx.ald else 'Volatile Product Formation'} on {f} from DFT",
                    f"Computational Study of the {'First Half-Cycle' if ctx.ald else 'Modification Step'} of {f} {'ALD' if ctx.ald else 'ALE'} with {p1}",
                    f"Energy Landscape of {p1}/{p2} Surface Chemistry in {f} {'Atomic Layer Deposition' if ctx.ald else 'Atomic Layer Etching'}",
                    f"DFT Investigation of Reaction Barriers for {p1} on {f} Grown on {ctx.sub}",
                    f"Thermodynamic and Kinetic Analysis of {f} {'ALD' if ctx.ald else 'ALE'} Reactions Using {p1} and {p2}",
                    f"Elementary Reaction Steps of {p1} on {f}: A Density Functional Theory Study",
                    f"Modeling Surface Intermediates in the {'Atomic Layer Deposition' if ctx.ald else 'Atomic Layer Etching'} of {f} with {p2}"]
        else:
            pats = [f"Reactor-Scale Modeling of {f} {'Atomic Layer Deposition' if ctx.ald else 'Atomic Layer Etching'} from {p1} and {p2}",
                    f"Kinetic Modeling of Self-Limiting {p1} Reactions in {f} {'ALD' if ctx.ald else 'ALE'}",
                    f"Simulation of Precursor Transport and Surface Kinetics for {f} {'Deposition' if ctx.ald else 'Etching'}",
                    f"Numerical Study of {p1} Dose and Purge Times in {f} {'Atomic Layer Deposition' if ctx.ald else 'Atomic Layer Etching'}",
                    f"Multiscale Modeling of {f} {'ALD' if ctx.ald else 'ALE'} on {ctx.sub} with {p1} and {p2}",
                    f"Predicting {'Growth per Cycle' if ctx.ald else 'Etch per Cycle'} of {f} with a Surface Kinetic Model for {p1}",
                    f"Computational Fluid Dynamics of {p1} Delivery in {f} {'Deposition' if ctx.ald else 'Etching'} Reactors"]
        return r.choice(pats)
    if ctx.ald:
        mode = {"PEALD": "Plasma-Enhanced Atomic Layer Deposition", "thermal ALD": r.choice(["Atomic Layer Deposition", "Thermal Atomic Layer Deposition"])}[ctx.process]
        pats = [f"{mode} of {f} Thin Films Using {p1} and {p2} {r.choice(PURPOSE)}",
                f"Growth Mechanism and Properties of {f} Films Deposited by {mode} on {ctx.sub}",
                f"Low-Temperature {mode} of {f} from {p1}: Composition and Electrical Properties",
                f"Effect of Process Parameters on the Microstructure of {mode} {f} {r.choice(PURPOSE)}",
                f"Conformal {f} Coatings by {mode} with {p1} and {p2}",
                f"In Situ Study of {f} Growth During {mode} on {ctx.sub}",
                f"{f} Films Grown by {mode}: Process Window, Impurities and Crystallinity",
                f"Tuning the Properties of {f} via {p2}-Based {mode} {r.choice(PURPOSE)}",
                f"{mode} of {f} on {ctx.sub} {r.choice(PURPOSE)}",
                f"Nucleation and Growth of {f} by {mode} with {p1} on {ctx.sub}",
                f"Impurity Content and Density of {mode} {f} from {p1} and {p2} {r.choice(PURPOSE)}",
                f"Growth per Cycle and Saturation Behavior of {f} {mode} Using {p1} on {ctx.sub}",
                f"Optical and Electrical Properties of {f} Films Grown by {mode} {r.choice(PURPOSE)}",
                f"Thickness-Dependent Properties of {mode} {f} on {ctx.sub} {r.choice(PURPOSE)}",
                f"Comparison of {p1} and {p2} Chemistry in {mode} of {f} {r.choice(PURPOSE)}",
                f"Interface Formation Between {f} and {ctx.sub} During {mode} with {p1}",
                f"Stoichiometry Control in {mode} {f} Films Using {p2} {r.choice(PURPOSE)}"]
    else:
        kind = "Plasma" if ctx.plasma else "Thermal"
        pats = [f"{kind} Atomic Layer Etching of {f} Using Sequential {p1} and {p2} Exposures",
                f"{kind} Atomic Layer Etching of {f}: Self-Limiting Behavior and Surface Chemistry",
                f"Selective {kind} Atomic Layer Etching of {f} for Sub-Nanometer Patterning",
                f"Isotropic and Anisotropic Etching of {f} by {p1}/{p2} Cycles",
                f"Surface Smoothing of {f} by {kind} Atomic Layer Etching",
                f"Mechanism of {f} Removal in {kind} Atomic Layer Etching Studied by In Situ Diagnostics",
                f"Controlling Etch Per Cycle in {kind} Atomic Layer Etching of {f} {r.choice(ALE_APP)}",
                f"Atomic-Scale Removal of {f} by {p1} Modification and {p2} Removal Steps {r.choice(ALE_APP)}",
                f"Temperature Dependence of {kind} Atomic Layer Etching of {f} with {p1} and {p2}",
                f"Self-Limiting Surface Reactions in the {kind} Atomic Layer Etching of {f} {r.choice(ALE_APP)}",
                f"Etch Selectivity of {f} Over {r.choice(ETCH_MASKS)} in {kind} Atomic Layer Etching",
                f"{kind} Atomic Layer Etching of {f} on {r.choice(ETCH_WAFERS)}: Uniformity and Surface Roughness",
                f"Precise Thickness Control of {f} Films by {kind} Atomic Layer Etching {r.choice(ALE_APP)}",
                f"Role of the {p2} Step in {kind} Atomic Layer Etching of {f}",
                f"Synergy and Etch Kinetics in {kind} Atomic Layer Etching of {f} {r.choice(ALE_APP)}",
                f"{kind} Atomic Layer Etching of {f} on {r.choice(ETCH_WAFERS)} {r.choice(ALE_APP)}",
                f"Etch Per Cycle and Surface Roughness of {f} in {kind} Atomic Layer Etching with {p1} and {p2}",
                f"Selective Removal of {f} Over {r.choice(ETCH_MASKS)} by {p1}/{p2} Atomic Layer Etching {r.choice(ALE_APP)}",
                f"Process Window of {kind} Atomic Layer Etching of {f} on {r.choice(ETCH_WAFERS)}",
                f"Surface Chemistry of {p1} Modification During {kind} Atomic Layer Etching of {f} {r.choice(ALE_APP)}",
                f"In Situ Monitoring of {f} {kind} Atomic Layer Etching on {r.choice(ETCH_WAFERS)}",
                f"Damage-Free {kind} Atomic Layer Etching of {f} {r.choice(ALE_APP)}",
                f"Anisotropic {kind} Atomic Layer Etching of {f} Masked by {r.choice(ETCH_MASKS)}",
                f"Etch Rate Saturation in {p1}-Based Atomic Layer Etching of {f} on {r.choice(ETCH_WAFERS)}",
                f"Effect of {p2} Exposure on the {kind} Atomic Layer Etching of {f} {r.choice(ALE_APP)}"]
    return r.choice(pats)


def make_caption(ctx: Ctx, panels: List[Panel], fig_n: int) -> str:
    r = ctx.rng
    head = r.choice(JOURNAL_FIG).format(n=fig_n)
    p1, p2 = ctx.reactants
    if ctx.sim:
        cond = r.choice(["", f"for the {p1}/{p2} chemistry", "computed with the PBE functional" if any("DFT" in p.caption for p in panels) else ""])
    elif ctx.ald:
        cond = r.choice(["", f"using {p1} and {p2}", f"grown on {ctx.sub} substrates", f"deposited by {ctx.process}"])
    else:
        cond = r.choice(["", f"using {p1} and {p2} half-cycles", f"by {ctx.process}"])
    caps = [p.caption for p in panels]
    k = r.randrange(len(caps))
    if cond:
        caps[k] = f"{caps[k]} {cond}"
    if len(caps) == 1:
        body = caps[0][0].upper() + caps[0][1:] + "."
    else:
        sep = r.choice(["; ", ". "])
        parts = [f"({chr(97 + i)}) {c[0].upper() + c[1:] if sep == '. ' else c}" for i, c in enumerate(caps)]
        body = sep.join(parts) + "."
    tails = sorted({t for p in panels for t in p.tails})
    tail = (" " + r.choice(tails)) if tails and r.random() < 0.6 else ""
    return f"{head} {body}{tail}"


def leaks(caption: str, numbers: List[str]) -> bool:
    nset = {n.lstrip("-") for n in numbers}
    body = caption.split(" ", 2)[-1]
    toks = re.findall(r"(?<![A-Za-z0-9.()])\d+(?:\.\d+)?(?![A-Za-z0-9])", body)
    return any(t in nset for t in toks)


# ---------------------------------------------------------------------------
# Figura
# ---------------------------------------------------------------------------

def render(path: str, panels: List[Panel], r: random.Random):
    n = len(panels)
    if n == 1:
        rows, cols = 1, 1
        w, h = r.choice([(600, 460), (700, 500), (800, 520), (650, 480)])
    elif n == 2:
        rows, cols = (1, 2) if r.random() < 0.7 else (2, 1)
        w, h = (r.randint(950, 1100), r.randint(420, 520)) if cols == 2 else (r.randint(600, 720), r.randint(820, 950))
    elif n == 3:
        rows, cols = (1, 3) if r.random() < 0.6 else (3, 1)
        w, h = (1100, r.randint(380, 460)) if cols == 3 else (650, 1100)
    else:
        rows, cols = 2, 2
        w, h = r.randint(900, 1100), r.randint(760, 900)
    plt.rcParams.update({"font.family": r.choice(["DejaVu Sans", "DejaVu Serif"]), "font.size": r.choice([8, 9, 10])})
    fig, axs = plt.subplots(rows, cols, figsize=(w / 100, h / 100), dpi=100, squeeze=False)
    lab_fmt = r.choice(["({})", "{}", "({})"])
    bold = r.random() < 0.7
    for i, (p, ax) in enumerate(zip(panels, axs.flat)):
        p.plot(ax)
        if n > 1:  # rótulo acima do painel: nunca sobrepõe legenda ou dados
            ax.set_title(lab_fmt.format(chr(97 + i)), loc="left", fontweight="bold" if bold else "normal")
    fig.tight_layout()
    fig.savefig(path, dpi=100, pil_kwargs={"quality": 92})
    plt.close(fig)
    plt.rcdefaults()


def build_plan(total: int, r: random.Random):
    base = sum(s + m for s, m in BASE_QUOTAS.values())
    plan = []
    for t, (s, m) in BASE_QUOTAS.items():
        plan += [(t, 1)] * round(s * total / base) + [(t, 2)] * round(m * total / base)
    while len(plan) > total:
        plan.pop(r.randrange(len(plan)))
    while len(plan) < total:
        plan.append(("multiple line chart", 1))
    r.shuffle(plan)
    out = []
    for t, multi in plan:
        if multi == 1:
            out.append([t])
            continue
        n = r.choices([2, 3, 4], weights=[0.6, 0.25, 0.15])[0]
        same = min(MAX_SAME[t], n) if r.random() < 0.6 else 1
        lay = [t] * same
        while len(lay) < max(n, 2):
            # respeita MAX_SAME também nos companheiros (ex.: no máximo 2 "multi spectra chart" por figura)
            opts = [c for c in COMPANIONS[t] if lay.count(c) < MAX_SAME[c]]
            if not opts:
                break
            lay.append(r.choice(opts))
        out.append(lay)
    return out


def make_ctx(r: random.Random, layout: List[str], domain: str) -> Ctx:
    sim = "reaction energy profile diagram" in layout or (set(layout) <= SIM_OK and r.random() < 0.15
                                                           and any(t in ("multi spectra chart", "contour heatmap") for t in layout))
    mat = r.choice(ALE_MATERIALS if domain == ALE else ALD_MATERIALS)
    ctx = Ctx(r, domain, mat, sim, energy_unit=r.choice(["eV", "eV", "kJ/mol"]))
    if domain == ALD:
        ctx.co = r.choice(mat["co"])
        ctx.sub = r.choice(mat["subs"])
    return ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic_v3_5000")
    ap.add_argument("--total", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--id-start", type=int, default=30001)
    ap.add_argument("--ale-frac", type=float, default=0.30)
    args = ap.parse_args()
    r = random.Random(args.seed)
    np.random.seed(args.seed)
    os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
    plan = build_plan(args.total, r)
    titles: Set[str] = set()
    captions: Set[str] = set()
    recs = []
    for k, layout in enumerate(plan):
        domain = ALE if r.random() < args.ale_frac else ALD  # fixo por amostra para manter a proporção
        for attempt in range(400):
            ctx = make_ctx(r, layout, domain if attempt < 300 else r.choice([ALD, ALE]))
            try:
                panels = [GEN[t](ctx) for t in layout]
            except Retry:
                continue
            table = "\n\n".join(p.table for p in panels)
            if len(table) > 2500 or re.search(r"~|≈|approx", table):
                continue
            fig_n = r.randint(1, 12)
            cap = make_caption(ctx, panels, fig_n)
            if leaks(cap, sum((p.numbers for p in panels), [])) or cap in captions:
                continue
            title = make_title(ctx, layout)
            if title in titles:
                continue
            break
        else:
            raise RuntimeError(f"Falha ao gerar amostra {k} ({layout})")
        titles.add(title)
        captions.add(cap)
        ftype = ", ".join(dict.fromkeys(layout))
        dsnake = ctx.domain.lower().replace(" ", "_")
        sid = f"synthetic__{dsnake}__{'simulation' if ctx.sim else 'experimental'}_usecase__{args.id_start + k}__fig_{fig_n}"
        img = f"images/{sid}.jpg"
        render(os.path.join(args.out, img), panels, r)
        context = f"- Paper Title: {title}\n- Domain: {ctx.domain}\n- Figure Type: {ftype}\n- Figure Caption: {cap}"
        recs.append({"id": sid, "image": img, "table": table, "context": context, "title": title,
                     "figure_type": ftype, "subdomain": ctx.domain, "caption": cap})
        if (k + 1) % 200 == 0:
            print(f"{k + 1}/{len(plan)}", flush=True)
    with open(os.path.join(args.out, "train_with_context.jsonl"), "w", encoding="utf-8") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"OK: {len(recs)} amostras em {args.out}")


if __name__ == "__main__":
    main()
