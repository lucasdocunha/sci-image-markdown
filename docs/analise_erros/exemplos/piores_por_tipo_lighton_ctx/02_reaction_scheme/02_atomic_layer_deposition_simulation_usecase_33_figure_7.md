# Reaction Scheme — Exemplo 02

- **Sample ID**: `atomic-layer-deposition/simulation-usecase/33/figure_7`
- **Painel analisado (pior)**: `a` (de `1` painel(is) na figura)
- **Tipo (`figure_type`)**: `reaction scheme`
- **Score Oficial**: **`24.31`** (`RMS = 0.00` | `TEDS = 48.61`)
- **Dimensões**: GT `(6 linhas × 3 cols)` vs Pred `(2 linhas × 2 cols)` | Válida: `True`
- **Categorias de erro**: `colunas_divergentes;amostragem_linhas`
- **Artigo**: Uniform Atomic Layer Deposition of  $\mathrm{Al}_2\mathrm{O}_3$  on Graphene by Reversible Hydrogen Plasma Functionalization
- **Legenda**: Figure 7. DFT-predicted structures of the lowest-energy (left) physisorbed and (right) chemisorbed species and their relative energies from the TMA adsorption on pristine graphene, oxygenated graphene (i.e., graphene oxide, GO), and hydrogenated graphene (HG).

## Imagem
![atomic-layer-deposition/simulation-usecase/33/figure_7](./02_atomic_layer_deposition_simulation_usecase_33_figure_7.jpg)

## Ground Truth Oficial — Painel `a`

| Surface Type | E_ads before (eV) | E_ads after (eV) |
|---|---|---|
| Pristine Graphene | -0.53 | 1.84 |
| Epoxydized GO | -1.70 | -7.37 |
| Hydroxylated GO | -0.45 | -2.67 |
| GO Mixture | -0.61 | -5.33 |
| HG Stirrup Conformation | -0.54 | -2.23 |
| HG Honeycomb Conformation | -0.44 | -1.39 |

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `a`

| Description | Energy (eV) |
|---|---|
| Physisorbed species | -0.53 |
| Chemisorbed species | 1.84 |
