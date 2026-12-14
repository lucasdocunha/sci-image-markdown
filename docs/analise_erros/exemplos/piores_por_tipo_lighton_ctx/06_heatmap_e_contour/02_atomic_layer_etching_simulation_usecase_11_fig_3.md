# Heatmap & Contour Heatmap — Exemplo 02

- **Sample ID**: `atomic-layer-etching/simulation-usecase/11/fig_3`
- **Painel analisado (pior)**: `a` (de `2` painel(is) na figura)
- **Tipo (`figure_type`)**: `heatmap`
- **Score Oficial**: **`25.72`** (`RMS = 16.67` | `TEDS = 34.78`)
- **Dimensões**: GT `(6 linhas × 2 cols)` vs Pred `(36 linhas × 2 cols)` | Válida: `True`
- **Categorias de erro**: `amostragem_linhas`
- **Artigo**: Microscopic and data-driven modeling and operation of thermal atomic layer etching of aluminum oxide thin films
- **Legenda**: Fig. 3 - Film structure from the kMC simulations for Step A. The simulation begins with blue colors (unetched film). When the simulation progresses, a reaction site that is etched turns yellow. The left map shows the lattice at 0.111 s and the right one shows the lattice at 1.305 s. (For interpretation of the references to color in this figure legend, the reader is referred to the web version of this article.)

## Imagem
![atomic-layer-etching/simulation-usecase/11/fig_3](./02_atomic_layer_etching_simulation_usecase_11_fig_3.jpg)

## Ground Truth Oficial — Painel `a`

| x | y |
|---|---|
| 0 | 0 |
| 50 | 50 |
| 100 | 100 |
| 150 | 150 |
| 200 | 200 |
| 250 | 250 |

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `a`

| x | y |
|---|---|
| 0 | 0 |
| 50 | 0 |
| 100 | 0 |
| 150 | 0 |
| 200 | 0 |
| 250 | 0 |
| 0 | 50 |
| 50 | 50 |
| 100 | 50 |
| 150 | 50 |
| 200 | 50 |
| 250 | 50 |
| 0 | 100 |
| 50 | 100 |
| 100 | 100 |
| 150 | 100 |
| 200 | 100 |
| 250 | 100 |
| 0 | 150 |
| 50 | 150 |
| 100 | 150 |
| 150 | 150 |
| 200 | 150 |
| 250 | 150 |
| 0 | 200 |
| 50 | 200 |
| 100 | 200 |
| 150 | 200 |
| 200 | 200 |
| 250 | 200 |
| 0 | 250 |
| 50 | 250 |
| 100 | 250 |
| 150 | 250 |
| 200 | 250 |
| 250 | 250 |

## Todos os Painéis desta Figura (GT Completo)

### Painel `a` (`heatmap` — Score `25.72` | RMS `16.67` | TEDS `34.78`)

| x | y |
|---|---|
| 0 | 0 |
| 50 | 50 |
| 100 | 100 |
| 150 | 150 |
| 200 | 200 |
| 250 | 250 |

### Painel `b` (`scatter plot` — Score `25.72` | RMS `16.67` | TEDS `34.78`)

| x | y |
|---|---|
| 0 | 0 |
| 50 | 50 |
| 100 | 100 |
| 150 | 150 |
| 200 | 200 |
| 250 | 250 |
