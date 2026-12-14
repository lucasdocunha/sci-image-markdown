# Heatmap & Contour Heatmap — Exemplo 01

- **Sample ID**: `atomic-layer-etching/simulation-usecase/11/fig_9`
- **Painel analisado (pior)**: `c` (de `4` painel(is) na figura)
- **Tipo (`figure_type`)**: `contour heatmap`
- **Score Oficial**: **`0.00`** (`RMS = 0.00` | `TEDS = 0.00`)
- **Dimensões**: GT `(7 linhas × 4 cols)` vs Pred `(17 linhas × 3 cols)` | Válida: `False`
- **Categorias de erro**: `tabela_invalida`
- **Artigo**: Microscopic and data-driven modeling and operation of thermal atomic layer etching of aluminum oxide thin films
- **Legenda**: Fig. 9 - Comparison of the projected half-cycle time zones at differing operating conditions for temperature and pressure of the reagents. For Step A, a time contour plot (a) and an operational feasibility plot (b) with a feasible time range of  $1.5\mathrm{s}$  are shown. For Step B, a time contour plot (c) and an operational feasibility plot (d) with a feasible time range of  $2.5\mathrm{s}$  are shown.

## Imagem
![atomic-layer-etching/simulation-usecase/11/fig_9](./01_atomic_layer_etching_simulation_usecase_11_fig_9.jpg)

## Ground Truth Oficial — Painel `c`

| Temperature (K) | Time at P=10 Pa (s) | Time at P=50 Pa (s) | Time at P=90 Pa (s) |
|---|---|---|---|
| 525 | 38 | 36 | 35 |
| 530 | 32 | 30 | 28 |
| 540 | 22 | 18 | 16 |
| 550 | 15 | 10 | 8 |
| 560 | 10 | 6 | 5 |
| 570 | 5 | 3 | 2.5 |
| 580 | 3 | 1 | < 1 |

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `c`

| Pressure (Pa) | Temperature (K) | Time (s) |
|---|---|---|
| 0 | 530 | 0 |
| 20 | 530 | 5 |
| 40 | 530 | 10 |
| 60 | 530 | 15 |
| 80 | 530 | 20 |
| 100 | 530 | 25 |
| 0 | 550 | 5 |
| 20 | 550 | 10 |
| 40 | 550 | 15 |
| 60 | 550 | 20 |
| 80 | 550 | 25 |
| 100 | 550 | 30 |
| 0 | 570 | 10 |
| 20 | 570 | 15 |
| 40 | 570 | 20 |
| 60 | 570 | 25 |
| 80 | 570 |

## Todos os Painéis desta Figura (GT Completo)

### Painel `a` (`contour heatmap` — Score `18.89` | RMS `0.00` | TEDS `37.79`)

| Temperature (K) | Time (s) [Approximate, Independent of Pressure] |
|---|---|
| 525 | 20 |
| 530 | 15 |
| 540 | 9 |
| 550 | 6 |
| 560 | 3 |
| 570 | 1.5 |
| > 575 | < 1 |

### Painel `b` (`heatmap` — Score `12.71` | RMS `7.64` | TEDS `17.78`)

| Pressure (Pa) | Boundary Temperature (K) | Status Below Boundary | Status Above Boundary |
|---|---|---|---|
| 0 - 100 | 570 | Inoperable | Operable |

### Painel `c` (`contour heatmap` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

| Temperature (K) | Time at P=10 Pa (s) | Time at P=50 Pa (s) | Time at P=90 Pa (s) |
|---|---|---|---|
| 525 | 38 | 36 | 35 |
| 530 | 32 | 30 | 28 |
| 540 | 22 | 18 | 16 |
| 550 | 15 | 10 | 8 |
| 560 | 10 | 6 | 5 |
| 570 | 5 | 3 | 2.5 |
| 580 | 3 | 1 | < 1 |

### Painel `d` (`heatmap` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

| Pressure (Pa) | Transition Temperature (K) [Boundary between Inoperable/Operable] |
|---|---|
| 20 | ~595 |
| 25 | 590 |
| 30 | 582 |
| 40 | 576 |
| 50 | 574 |
| 60 | 573 |
| 80 | 572 |
| 100 | 572 |
