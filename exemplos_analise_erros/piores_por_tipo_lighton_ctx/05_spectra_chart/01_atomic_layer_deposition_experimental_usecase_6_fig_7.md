# Spectra Chart — Exemplo 01

- **Sample ID**: `atomic-layer-deposition/experimental-usecase/6/fig_7`
- **Painel analisado (pior)**: `a` (de `1` painel(is) na figura)
- **Tipo (`figure_type`)**: `spectra chart`
- **Score Oficial**: **`10.75`** (`RMS = 0.00` | `TEDS = 21.51`)
- **Dimensões**: GT `(5 linhas × 4 cols)` vs Pred `(36 linhas × 3 cols)` | Válida: `True`
- **Categorias de erro**: `colunas_divergentes;amostragem_linhas;grade_regular_inventada`
- **Artigo**: Tin oxide atomic layer deposition from tetrakis(dimethylamino)tin and water  $\checkmark$
- **Legenda**: FIG. 7. (Color online) XRD patterns for a  $130\mathrm{nm}$  film of  $\mathrm{SnO_x}$  deposited on  $\mathrm{Si(100)}$  at  $150^{\circ}\mathrm{C}$  as function of annealing temperature under flow of  $\mathrm{N}_2$ , as-deposited (featureless black curve) and after  $600^{\circ}\mathrm{C}$  anneal (upper curve, with diffraction peaks).

## Imagem
![atomic-layer-deposition/experimental-usecase/6/fig_7](./01_atomic_layer_deposition_experimental_usecase_6_fig_7.jpg)

## Ground Truth Oficial — Painel `a`

| 2θ(°) Peak Positions | As-Deposited | 600 °C Anneal | Reference |
|---------------------|--------------|----------------|-----------|
| ~26–27              | No peak      | Peak present   | SnO₂      |
| ~33                 | No peak      | Peak present   | SnO₂      |
| ~37                 | No peak      | Peak present   | SnO₂      |
| ~51                 | No peak      | Peak present   | SnO₂      |
| ~29, ~39            | No peak      | No peak        | SnO (reference only) |

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `a`

| 2θ (°) | SnO | SnO₂ |
|---|---|---|
| 25 | - | - |
| 26 | - | - |
| 27 | - | - |
| 28 | - | - |
| 29 | - | - |
| 30 | - | - |
| 31 | - | - |
| 32 | - | - |
| 33 | - | - |
| 34 | - | - |
| 35 | - | - |
| 36 | - | - |
| 37 | - | - |
| 38 | - | - |
| 39 | - | - |
| 40 | - | - |
| 41 | - | - |
| 42 | - | - |
| 43 | - | - |
| 44 | - | - |
| 45 | - | - |
| 46 | - | - |
| 47 | - | - |
| 48 | - | - |
| 49 | - | - |
| 50 | - | - |
| 51 | - | - |
| 52 | - | - |
| 53 | - | - |
| 54 | - | - |
| 55 | - | - |
| 56 | - | - |
| 57 | - | - |
| 58 | - | - |
| 59 | - | - |
| 60 | - | - |
