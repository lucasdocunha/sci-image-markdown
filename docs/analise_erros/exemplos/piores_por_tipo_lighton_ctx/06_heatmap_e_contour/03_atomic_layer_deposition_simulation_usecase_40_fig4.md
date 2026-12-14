# Heatmap & Contour Heatmap — Exemplo 03

- **Sample ID**: `atomic-layer-deposition/simulation-usecase/40/fig4`
- **Painel analisado (pior)**: `a` (de `3` painel(is) na figura)
- **Tipo (`figure_type`)**: `contour heatmap`
- **Score Oficial**: **`25.84`** (`RMS = 0.00` | `TEDS = 51.68`)
- **Dimensões**: GT `(4 linhas × 6 cols)` vs Pred `(5 linhas × 2 cols)` | Válida: `True`
- **Categorias de erro**: `colunas_divergentes`
- **Artigo**: Impact of precursor exposure on process efficiency and film properties in spatial atomic layer deposition
- **Legenda**: Fig.4. a) DEZ 2D concentration profile at its injection channel for different values of substrate velocity, b) the corresponding DEZ concentration profiles projected at the substrate surface level. In this case, the substrate temperature and the gap between the substrate and the injection head were fixed at  $200^{\circ}C$  and  $180~\mu \mathrm{m}$  respectively, c) schematic illustration of the variation of [DEZ] as a function of position for a substrate velocity of  $8cm / s$  as implemented in the proposed model. The data shown here were simulated with Comsol Multiphysics.

## Imagem
![atomic-layer-deposition/simulation-usecase/40/fig4](./03_atomic_layer_deposition_simulation_usecase_40_fig4.jpg)

## Ground Truth Oficial — Painel `a`

| Gas injector | N₂ | Exhaust | DEZ | Exhaust | N₂ |
|---|---|---|---|---|---|
| 0 cm/s | | | | | |
| 4 cm/s | | | | | |
| 12 cm/s | | | | | |
| 16 cm/s | | | | | |

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `a`

| Substrate velocity (v) | DEZ concentration (mol/m³) |
|---|---|
| 0 cm/s | Peak at 10 mm |
| 4 cm/s | Peak at 10 mm |
| 8 cm/s | Peak at 10 mm |
| 12 cm/s | Peak at 10 mm |
| 16 cm/s | Peak at 10 mm |

## Todos os Painéis desta Figura (GT Completo)

### Painel `a` (`contour heatmap` — Score `25.84` | RMS `0.00` | TEDS `51.68`)

| Gas injector | N₂ | Exhaust | DEZ | Exhaust | N₂ |
|---|---|---|---|---|---|
| 0 cm/s | | | | | |
| 4 cm/s | | | | | |
| 12 cm/s | | | | | |
| 16 cm/s | | | | | |

### Painel `b` (`multi spectra chart` — Score `40.41` | RMS `0.00` | TEDS `80.82`)

| Substrate velocity (cm/s) | [DEZ] at substrate surface (mol/m³) |
|---|---|
| 0 | 1.0 |
| 4 | 0.95 |
| 8 | 0.9 |
| 12 | 0.85 |
| 16 | 0.8 |

### Painel `c` (`multi spectra chart` — Score `40.38` | RMS `0.00` | TEDS `80.77`)

| Substrate velocity (cm/s) | [DEZ] at substrate surface (mol/m³) |
|---|---|
| 8 | 1.0 |
| 8 | 0.9 |
| 8 | 0.8 |
| 8 | 0.7 |
| 8 | 0.6 |
