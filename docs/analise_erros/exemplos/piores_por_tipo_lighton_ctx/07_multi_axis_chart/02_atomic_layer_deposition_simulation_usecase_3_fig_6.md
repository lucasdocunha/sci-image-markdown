# Multi-Axis Chart — Exemplo 02

- **Sample ID**: `atomic-layer-deposition/simulation-usecase/3/fig_6`
- **Painel analisado (pior)**: `a` (de `4` painel(is) na figura)
- **Tipo (`figure_type`)**: `multi-axis chart`
- **Score Oficial**: **`0.00`** (`RMS = 0.00` | `TEDS = 0.00`)
- **Dimensões**: GT `(10 linhas × 4 cols)` vs Pred `(34 linhas × 4 cols)` | Válida: `False`
- **Categorias de erro**: `tabela_invalida`
- **Artigo**: On the physical and chemical details of alumina atomic layer deposition: A combined experimental and numerical approach ©
- **Legenda**: FIG. 6. (Color online) Correlations of surface deposition rate of  $\mathrm{O(s)}$  and TMA molar fraction with coverage of  $\mathrm{^*Al(CH_3)_2(s)}$  for TMA pulsing step at 100, 150, 200, and  $250^{\circ}\mathrm{C}$ , respectively. The gray dotted lines show the temperature effect on surface deposition. Surface deposition rate of  $\mathrm{O(s)}$  in mass per area per second is achieved by substituting Eq. (14) into Eq. (10).

## Imagem
![atomic-layer-deposition/simulation-usecase/3/fig_6](./02_atomic_layer_deposition_simulation_usecase_3_fig_6.jpg)

## Ground Truth Oficial — Painel `a`

| Flow time (ms) | Surface Deposition Rate of O ( kg/m2-s ) | *Al(Me)2 Surface Coverage | TMA Mole Fraction |
|---|---|---|---|
| 2 | 0.15e-04 | 0.10 | 0.00 |
| 3 | 0.60e-04 | 0.30 | 0.01 |
| 4 | 1.65e-04 | 0.50 | 0.05 |
| 5 | 0.10e-04 | 0.50 | 0.18 |
| 6 | 0.01e-04 | 0.50 | 0.30 |
| 8 | 0.00 | 0.50 | 0.50 |
| 10 | 0.00 | 0.50 | 0.65 |
| 12 | 0.00 | 0.50 | 0.75 |
| 14 | 0.00 | 0.50 | 0.80 |
| 20 | 0.00 | 0.50 | 0.90 |

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `a`

| Flow time (ms) | Surface Deposition Rate of O(s) (kg/m²·s) | *Al(Me)₂ Surface Coverage | TMA Mole Fraction |
|---|---|---|---|
| 0 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 5 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 10 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 15 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 20 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 25 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 30 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 35 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 40 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 45 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 50 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 55 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 60 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 65 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 70 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 75 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 80 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 85 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 90 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 95 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 100 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 105 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 110 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 115 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 120 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 125 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 130 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 135 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 140 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 145 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 150 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 155 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 160 | 0.0x10⁻²⁴ | 0.0 | 0.0 |
| 165 | 0

## Todos os Painéis desta Figura (GT Completo)

### Painel `a` (`multi-axis chart` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

| Flow time (ms) | Surface Deposition Rate of O ( kg/m2-s ) | *Al(Me)2 Surface Coverage | TMA Mole Fraction |
|---|---|---|---|
| 2 | 0.15e-04 | 0.10 | 0.00 |
| 3 | 0.60e-04 | 0.30 | 0.01 |
| 4 | 1.65e-04 | 0.50 | 0.05 |
| 5 | 0.10e-04 | 0.50 | 0.18 |
| 6 | 0.01e-04 | 0.50 | 0.30 |
| 8 | 0.00 | 0.50 | 0.50 |
| 10 | 0.00 | 0.50 | 0.65 |
| 12 | 0.00 | 0.50 | 0.75 |
| 14 | 0.00 | 0.50 | 0.80 |
| 20 | 0.00 | 0.50 | 0.90 |

### Painel `b` (`multi-axis chart` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

| Flow time (ms) | Surface Deposition Rate of O ( kg/m2-s ) | *Al(Me)2 Surface Coverage | TMA Mole Fraction |
|---|---|---|---|
| 2 | 0.05e-04 | 0.00 | 0.00 |
| 3 | 0.35e-04 | 0.10 | 0.02 |
| 4 | 1.05e-04 | 0.35 | 0.05 |
| 5 | 1.65e-04 | 0.50 | 0.15 |
| 6 | 0.10e-04 | 0.50 | 0.30 |
| 8 | 0.00 | 0.50 | 0.55 |
| 10 | 0.00 | 0.50 | 0.70 |
| 12 | 0.00 | 0.50 | 0.80 |
| 20 | 0.00 | 0.50 | 0.95 |

### Painel `c` (`multi-axis chart` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

| Flow time (ms) | Surface Deposition Rate of O ( kg/m2-s ) | *Al(Me)2 Surface Coverage | TMA Mole Fraction |
|---|---|---|---|
| 2 | 0.05e-04 | 0.00 | 0.00 |
| 3 | 0.55e-04 | 0.15 | 0.02 |
| 4 | 1.70e-04 | 0.50 | 0.10 |
| 5 | 0.15e-04 | 0.50 | 0.25 |
| 6 | 0.00 | 0.50 | 0.45 |
| 8 | 0.00 | 0.50 | 0.70 |
| 10 | 0.00 | 0.50 | 0.82 |
| 12 | 0.00 | 0.50 | 0.90 |
| 20 | 0.00 | 0.50 | 0.98 |

### Painel `d` (`multi-axis chart` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

| Flow time (ms) | Surface Deposition Rate of O ( kg/m2-s ) | *Al(Me)2 Surface Coverage | TMA Mole Fraction |
|---|---|---|---|
| 2 | 0.05e-04 | 0.00 | 0.00 |
| 3 | 0.75e-04 | 0.20 | 0.05 |
| 4 | 1.55e-04 | 0.50 | 0.25 |
| 5 | 0.10e-04 | 0.50 | 0.45 |
| 6 | 0.00 | 0.50 | 0.60 |
| 8 | 0.00 | 0.50 | 0.82 |
| 10 | 0.00 | 0.50 | 0.90 |
| 12 | 0.00 | 0.50 | 0.95 |
| 20 | 0.00 | 0.50 | 0.98 |
