# Multi-Axis Chart — Exemplo 03

- **Sample ID**: `atomic-layer-deposition/simulation-usecase/3/fig_7`
- **Painel analisado (pior)**: `a` (de `4` painel(is) na figura)
- **Tipo (`figure_type`)**: `multi-axis chart`
- **Score Oficial**: **`0.00`** (`RMS = 0.00` | `TEDS = 0.00`)
- **Dimensões**: GT `(7 linhas × 4 cols)` vs Pred `(36 linhas × 4 cols)` | Válida: `False`
- **Categorias de erro**: `tabela_invalida`
- **Artigo**: On the physical and chemical details of alumina atomic layer deposition: A combined experimental and numerical approach ©
- **Legenda**: FIG. 7. (Color online) Relation of surface deposition rate of  $\mathrm{Al}(\mathrm{s})$ ,  $\mathrm{H}_2\mathrm{O}$  molar fraction and coverage of species  $\mathrm{^*OH}$  for water pulsing step at 100, 150, 200, and  $250^{\circ}\mathrm{C}$ , respectively. The gray dotted lines show the process temperature effect on surface deposition. Surface deposition rate of  $\mathrm{Al}(\mathrm{s})$  in mass per area per second is achieved by substituting Eq. (14) into Eq. (10).

## Imagem
![atomic-layer-deposition/simulation-usecase/3/fig_7](./03_atomic_layer_deposition_simulation_usecase_3_fig_7.jpg)

## Ground Truth Oficial — Painel `a`

| Flow time (ms) | Surface Deposition Rate ( kg/m2-s ) | *OH Surface Coverage | H2O Mole Fraction |
|---|---|---|---|
| 1 | 0.55e-04 | 0.15 | 0.02 |
| 2 | 1.05e-04 | 0.70 | 0.05 |
| 3 | 0.45e-04 | 0.92 | 0.20 |
| 4 | 0.15e-04 | 0.98 | 0.55 |
| 5 | 0.02e-04 | 1.00 | 0.85 |
| 6 | 0.00 | 1.00 | 0.95 |
| 7 | 0.00 | 1.00 | 1.00 |

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `a`

| Flow time (ms) | Surface Deposition Rate of Al(s) (kg/m²·s) | *OH Surface Coverage | H2O Mole Fraction |
|---|---|---|---|
| 0 | 0.0x10^-04 | 0.0 | 0.0 |
| 5 | 1.0x10^-04 | 0.8 | 0.2 |
| 10 | 1.5x10^-04 | 1.0 | 0.4 |
| 15 | 1.5x10^-04 | 1.0 | 0.6 |
| 20 | 1.5x10^-04 | 1.0 | 0.8 |
| 25 | 1.5x10^-04 | 1.0 | 1.0 |
| 30 | 1.5x10^-04 | 1.0 | 1.0 |
| 35 | 1.5x10^-04 | 1.0 | 1.0 |
| 40 | 1.5x10^-04 | 1.0 | 1.0 |
| 45 | 1.5x10^-04 | 1.0 | 1.0 |
| 50 | 1.5x10^-04 | 1.0 | 1.0 |
| 55 | 1.5x10^-04 | 1.0 | 1.0 |
| 60 | 1.5x10^-04 | 1.0 | 1.0 |
| 65 | 1.5x10^-04 | 1.0 | 1.0 |
| 70 | 1.5x10^-04 | 1.0 | 1.0 |
| 75 | 1.5x10^-04 | 1.0 | 1.0 |
| 80 | 1.5x10^-04 | 1.0 | 1.0 |
| 85 | 1.5x10^-04 | 1.0 | 1.0 |
| 90 | 1.5x10^-04 | 1.0 | 1.0 |
| 95 | 1.5x10^-04 | 1.0 | 1.0 |
| 100 | 1.5x10^-04 | 1.0 | 1.0 |
| 105 | 1.5x10^-04 | 1.0 | 1.0 |
| 110 | 1.5x10^-04 | 1.0 | 1.0 |
| 115 | 1.5x10^-04 | 1.0 | 1.0 |
| 120 | 1.5x10^-04 | 1.0 | 1.0 |
| 125 | 1.5x10^-04 | 1.0 | 1.0 |
| 130 | 1.5x10^-04 | 1.0 | 1.0 |
| 135 | 1.5x10^-04 | 1.0 | 1.0 |
| 140 | 1.5x10^-04 | 1.0 | 1.0 |
| 145 | 1.5x10^-04 | 1.0 | 1.0 |
| 150 | 1.5x10^-04 | 1.0 | 1.0 |
| 155 | 1.5x10^-04 | 1.0 | 1.0 |
| 160 | 1.5x10^-04 | 1.0 | 1.0 |
| 165 | 1.5x10^-04 | 1.0 | 1.0 |
| 170 | 1.5x10^-04 | 1.0 | 1.0 |
| 175 | 1.5x10^-04 | 1.

## Todos os Painéis desta Figura (GT Completo)

### Painel `a` (`multi-axis chart` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

| Flow time (ms) | Surface Deposition Rate ( kg/m2-s ) | *OH Surface Coverage | H2O Mole Fraction |
|---|---|---|---|
| 1 | 0.55e-04 | 0.15 | 0.02 |
| 2 | 1.05e-04 | 0.70 | 0.05 |
| 3 | 0.45e-04 | 0.92 | 0.20 |
| 4 | 0.15e-04 | 0.98 | 0.55 |
| 5 | 0.02e-04 | 1.00 | 0.85 |
| 6 | 0.00 | 1.00 | 0.95 |
| 7 | 0.00 | 1.00 | 1.00 |

### Painel `b` (`multi-axis chart` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

| Flow time (ms) | Surface Deposition Rate ( kg/m2-s ) | *OH Surface Coverage | H2O Mole Fraction |
|---|---|---|---|
| 1 | 0.70e-04 | 0.35 | 0.02 |
| 2 | 1.15e-04 | 0.90 | 0.10 |
| 3 | 0.35e-04 | 0.99 | 0.38 |
| 4 | 0.05e-04 | 1.00 | 0.78 |
| 5 | 0.00 | 1.00 | 0.95 |
| 6 | 0.00 | 1.00 | 1.00 |

### Painel `c` (`multi-axis chart` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

| Flow time (ms) | Surface Deposition Rate ( kg/m2-s ) | *OH Surface Coverage | H2O Mole Fraction |
|---|---|---|---|
| 1 | 0.85e-04 | 0.55 | 0.02 |
| 2 | 1.20e-04 | 0.95 | 0.20 |
| 3 | 0.25e-04 | 1.00 | 0.60 |
| 4 | 0.02e-04 | 1.00 | 0.90 |
| 5 | 0.00 | 1.00 | 0.98 |
| 6 | 0.00 | 1.00 | 1.00 |

### Painel `d` (`multi-axis chart` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

| Flow time (ms) | Surface Deposition Rate ( kg/m2-s ) | *OH Surface Coverage | H2O Mole Fraction |
|---|---|---|---|
| 1 | 1.30e-04 | 0.50 | 0.05 |
| 2 | 0.40e-04 | 0.95 | 0.30 |
| 3 | 0.05e-04 | 1.00 | 0.80 |
| 4 | 0.00 | 1.00 | 0.98 |
| 5 | 0.00 | 1.00 | 1.00 |
