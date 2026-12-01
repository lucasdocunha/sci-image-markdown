# Stacked Spectra Chart — Exemplo 02

- **Sample ID**: `atomic-layer-deposition/simulation-usecase/34/figure_1`
- **Painel analisado (pior)**: `b` (de `2` painel(is) na figura)
- **Tipo (`figure_type`)**: `stacked spectra chart`
- **Score Oficial**: **`17.69`** (`RMS = 0.00` | `TEDS = 35.39`)
- **Dimensões**: GT `(5 linhas × 2 cols)` vs Pred `(21 linhas × 2 cols)` | Válida: `True`
- **Categorias de erro**: `amostragem_linhas;cabecalho_desalinhado;grade_regular_inventada`
- **Artigo**: Pt-Graphene Contacts Fabricated by Plasma Functionalization and Atomic Layer Deposition
- **Legenda**: Figure 1. XPS spectra of the core level C 1s of a) pristine graphene, b) graphene after 5 min of  $\mathsf{H}_{2}$  plasma treatment, and c) graphene after 5 min  $\Omega_2$  plasma treatment. Both plasma treatments were performed at a pressure of  $50~\mathrm{mTorr}$  and power of  $100W$

## Imagem
![atomic-layer-deposition/simulation-usecase/34/figure_1](./02_atomic_layer_deposition_simulation_usecase_34_figure_1.jpg)

## Ground Truth Oficial — Painel `b`

| Sample | Raman Shift (cm⁻¹) |
|---|---|
| Pristine | Peaks at 1600, 2450, 2700 |
| 1 min | Peaks at 1350, 1600, 1650, 2700, 2950 |
| 2 min | Peaks at 1350, 1600, 1650, 2700, 2950 |
| 3 min | Peaks at 1350, 1600, 1650, 2700, 2950 |
| 5 min | Peaks at 1350, 1600, 2700, 2950 |

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `b`

| Raman Shift (cm⁻¹) | Normalized Intensity (a.u.) |
|---|---|
| 1200 | 0.0 |
| 1300 | 0.0 |
| 1400 | 0.0 |
| 1500 | 0.0 |
| 1600 | 0.0 |
| 1700 | 0.0 |
| 1800 | 0.0 |
| 1900 | 0.0 |
| 2000 | 0.0 |
| 2100 | 0.0 |
| 2200 | 0.0 |
| 2300 | 0.0 |
| 2400 | 0.0 |
| 2500 | 0.0 |
| 2600 | 0.0 |
| 2700 | 0.0 |
| 2800 | 0.0 |
| 2900 | 0.0 |
| 3000 | 0.0 |
| 3100 | 0.0 |
| 3200 | 0.0 |

## Todos os Painéis desta Figura (GT Completo)

### Painel `a` (`stacked spectra chart` — Score `21.07` | RMS `0.00` | TEDS `42.13`)

| Sample | Raman Shift (cm⁻¹) |
|---|---|
| Pristine | Peaks at 1600, 2450, 2700 |
| 2 min | Peaks at 1350, 1600, 1650, 2450, 2700, 2950 |
| 3 min | Peaks at 1350, 1600, 1650, 2700, 2950 |
| 4 min | Peaks at 1350, 1600, 1650, 2450, 2700, 2950 |
| 5 min | Peaks at 1350, 1600, 1650, 2700, 2950 |
| 6 min | Peaks at 1350, 1600, 1650, 2700, 2950 |
| 8 min | Peaks at 1350, 1600, 1650, 2700, 2950 |

### Painel `b` (`stacked spectra chart` — Score `17.69` | RMS `0.00` | TEDS `35.39`)

| Sample | Raman Shift (cm⁻¹) |
|---|---|
| Pristine | Peaks at 1600, 2450, 2700 |
| 1 min | Peaks at 1350, 1600, 1650, 2700, 2950 |
| 2 min | Peaks at 1350, 1600, 1650, 2700, 2950 |
| 3 min | Peaks at 1350, 1600, 1650, 2700, 2950 |
| 5 min | Peaks at 1350, 1600, 2700, 2950 |
