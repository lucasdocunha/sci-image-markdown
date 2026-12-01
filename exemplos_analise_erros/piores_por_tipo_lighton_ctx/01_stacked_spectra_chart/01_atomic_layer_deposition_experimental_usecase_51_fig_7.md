# Stacked Spectra Chart — Exemplo 01

- **Sample ID**: `atomic-layer-deposition/experimental-usecase/51/fig_7`
- **Painel analisado (pior)**: `a` (de `1` painel(is) na figura)
- **Tipo (`figure_type`)**: `stacked spectra chart`
- **Score Oficial**: **`10.59`** (`RMS = 0.00` | `TEDS = 21.18`)
- **Dimensões**: GT `(3 linhas × 2 cols)` vs Pred `(27 linhas × 3 cols)` | Válida: `True`
- **Categorias de erro**: `colunas_divergentes;amostragem_linhas`
- **Artigo**: Plasma-enhanced atomic-layer-deposited  $\mathbf{MoO}_x$  emitters for silicon heterojunction solar cells
- **Legenda**: Fig. 7 XPS spectra of O 1s energy region of  $\mathrm{MoO}_x$  films grown in PE-ALD processes with varying plasma step

## Imagem
![atomic-layer-deposition/experimental-usecase/51/fig_7](./01_atomic_layer_deposition_experimental_usecase_51_fig_7.jpg)

## Ground Truth Oficial — Painel `a`

| Sample | Binding energy (eV) |
|---|---|
| 2 second O2 | Peaks at 530.2 and 531.8 |
| 2 second O2 & Ar | Peaks at 530.2 and 531.8 |
| 1 second O2 | Peaks at 530.2 and 531.2 |

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `a`

| Sample | Binding Energy (eV) | Intensity (arb. units) |
|---|---|---|
| 2 second O₂ | 529.5 | 25000 |
| 2 second O₂ | 530.0 | 30000 |
| 2 second O₂ | 530.5 | 45000 |
| 2 second O₂ | 531.0 | 60000 |
| 2 second O₂ | 531.5 | 65000 |
| 2 second O₂ | 532.0 | 55000 |
| 2 second O₂ | 532.5 | 40000 |
| 2 second O₂ | 533.0 | 30000 |
| 2 second O₂ | 533.5 | 25000 |
| 2 second O₂ & Ar | 529.5 | 50000 |
| 2 second O₂ & Ar | 530.0 | 55000 |
| 2 second O₂ & Ar | 530.5 | 65000 |
| 2 second O₂ & Ar | 531.0 | 70000 |
| 2 second O₂ & Ar | 531.5 | 65000 |
| 2 second O₂ & Ar | 532.0 | 55000 |
| 2 second O₂ & Ar | 532.5 | 40000 |
| 2 second O₂ & Ar | 533.0 | 30000 |
| 2 second O₂ & Ar | 533.5 | 25000 |
| 1 second O₂ | 529.5 | 5000 |
| 1 second O₂ | 530.0 | 10000 |
| 1 second O₂ | 530.5 | 20000 |
| 1 second O₂ | 531.0 | 25000 |
| 1 second O₂ | 531.5 | 20000 |
| 1 second O₂ | 532.0 | 10000 |
| 1 second O₂ | 532.5 | 5000 |
| 1 second O₂ | 533.0 | 5000 |
| 1 second O₂ | 533.5 | 5000 |
