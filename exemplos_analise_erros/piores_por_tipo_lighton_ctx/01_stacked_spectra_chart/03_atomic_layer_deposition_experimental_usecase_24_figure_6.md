# Stacked Spectra Chart — Exemplo 03

- **Sample ID**: `atomic-layer-deposition/experimental-usecase/24/figure_6`
- **Painel analisado (pior)**: `a` (de `1` painel(is) na figura)
- **Tipo (`figure_type`)**: `stacked spectra chart`
- **Score Oficial**: **`17.90`** (`RMS = 0.00` | `TEDS = 35.79`)
- **Dimensões**: GT `(6 linhas × 4 cols)` vs Pred `(21 linhas × 2 cols)` | Válida: `True`
- **Categorias de erro**: `colunas_divergentes;amostragem_linhas;grade_regular_inventada`
- **Artigo**: Atomic Layer Deposition of Titanium Dioxide Thin Films from  $\mathrm{Cp^{*}Ti(OMe)_{3}}$  and Ozone
- **Legenda**: Figure 6. GI-XRD spectra of  $\mathrm{TiO_2}$  films on ruthenium and titanium nitride at different temperatures. The films have an anatase crystal structure when deposited on TiN, and the crystal structure does not change with increasing temperature. Films deposited on ruthenium are amorphous. With increasing temperature the films crystallize in the rutile structure.

## Imagem
![atomic-layer-deposition/experimental-usecase/24/figure_6](./03_atomic_layer_deposition_experimental_usecase_24_figure_6.jpg)

## Ground Truth Oficial — Painel `a`

| Substrate        | Anneal temperature (°C) | 2θ (°) | Phase / peak assignment    |
|------------------|-------------------------:|-------:|----------------------------|
| TiN              | 100                      | 24     | TiO₂ anatase               |
| TiN              | 100                      | 27     | TiO₂ rutile                |
| TiN              | 600                      | 24     | TiO₂ anatase               |
| TiN              | 600                      | 27     | TiO₂ rutile                |
| Ru (ruthenium)   | 100–900                  | 38–44  | Ru substrate peaks (set)   |
| TiO₂ on Ru       | 100–900                  | 24–27  | Mixed anatase / rutile TiO₂|

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `a`

| 2θ (degree) | Intensity (a.u.) |
|---|---|
| 25 | 0 |
| 26 | 0 |
| 27 | 0 |
| 28 | 0 |
| 29 | 0 |
| 30 | 0 |
| 31 | 0 |
| 32 | 0 |
| 33 | 0 |
| 34 | 0 |
| 35 | 0 |
| 36 | 0 |
| 37 | 0 |
| 38 | 0 |
| 39 | 0 |
| 40 | 0 |
| 41 | 0 |
| 42 | 0 |
| 43 | 0 |
| 44 | 0 |
| 45 | 0 |
