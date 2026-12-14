# Reaction Scheme — Exemplo 03

- **Sample ID**: `atomic-layer-deposition/simulation-usecase/37/fig_5`
- **Painel analisado (pior)**: `a` (de `2` painel(is) na figura)
- **Tipo (`figure_type`)**: `reaction scheme`
- **Score Oficial**: **`26.32`** (`RMS = 0.00` | `TEDS = 52.64`)
- **Dimensões**: GT `(2 linhas × 4 cols)` vs Pred `(5 linhas × 2 cols)` | Válida: `True`
- **Categorias de erro**: `colunas_divergentes;amostragem_linhas`
- **Artigo**: Predictive process design: a theoretical model of atomic layer deposition
- **Legenda**: Fig. 5. ALD reaction portraits showing the effect of lower coverage: (a)  $\mathrm{CH}_3$  coverage at half the optimum level; (b)  $\mathrm{H}$  (or  $\mathrm{OH}$ ) coverage at half the optimum level.

## Imagem
![atomic-layer-deposition/simulation-usecase/37/fig_5](./03_atomic_layer_deposition_simulation_usecase_37_fig_5.jpg)

## Ground Truth Oficial — Painel `a`

| Species | Coverage | Growth Rate (Å/cycle) | Notes |
|---|---|---|---|
| [CH₃] | 0.5 × optimum | 0.8 | Reduced TMA adsorption lowers growth rate |
| OH | optimum | – | Hydroxyl coverage unchanged |

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `a`

| [CH₃] | [H] |
|---|---|
| 0 | 0 |
| 1 | 0 |
| 1 | 1 |
| 2 | 1 |
| 2 | 2 |

## Todos os Painéis desta Figura (GT Completo)

### Painel `a` (`reaction scheme` — Score `26.32` | RMS `0.00` | TEDS `52.64`)

| Species | Coverage | Growth Rate (Å/cycle) | Notes |
|---|---|---|---|
| [CH₃] | 0.5 × optimum | 0.8 | Reduced TMA adsorption lowers growth rate |
| OH | optimum | – | Hydroxyl coverage unchanged |

### Painel `b` (`reaction scheme` — Score `26.32` | RMS `0.00` | TEDS `52.64`)

| Species | Coverage | Growth Rate (Å/cycle) | Notes |
|---|---|---|---|
| H | 0.5 × optimum | 1.1 | Partial dehydroxylation affects growth rate non-linearly |
| Al(CH₃)/Al(CH₃)₂ | mixed | – | Surface saturated mixture at end of TMA pulse |
