# Reaction Energy Profile Diagram — Exemplo 02

- **Sample ID**: `atomic-layer-deposition/simulation-usecase/1/figure_7`
- **Painel analisado (pior)**: `a` (de `1` painel(is) na figura)
- **Tipo (`figure_type`)**: `reaction energy profile diagram`
- **Score Oficial**: **`34.52`** (`RMS = 0.00` | `TEDS = 69.03`)
- **Dimensões**: GT `(10 linhas × 4 cols)` vs Pred `(10 linhas × 2 cols)` | Válida: `True`
- **Categorias de erro**: `colunas_divergentes`
- **Artigo**: JACS
- **Legenda**: Figure 7. ZPE-corrected PES for the three consecutive hydroxylation reactions on the surface  $-\mathrm{TiI}_3$  intermediate. The three hydroxylation reactions are denoted by different colors:  $\mathrm{RC} =$  reactant complex;  $\mathrm{TS} =$  transition state;  $\mathrm{PC} =$  product complex.

## Imagem
![atomic-layer-deposition/simulation-usecase/1/figure_7](./02_atomic_layer_deposition_simulation_usecase_1_figure_7.jpg)

## Ground Truth Oficial — Painel `a`

|Hydroxylation Step|State|Description|Relative Energy (kcal/mol, ZPE-corrected)|
|------------------|-----|-----------|-----------------------------------------|
|1st hydroxylation|RC1|−TiI₃ + H₂O (reactant complex)|−6.2|
||TS1|Transition state|20.3|
||PC1|−Ti(OH)I₂ + HI (product complex)|−0.2|
|2nd hydroxylation|RC2|−Ti(OH)I₂ + H₂O|−7.5|
||TS2|Transition state|17.7|
||PC2|−Ti(OH)₂I + HI|3.2|
|3rd hydroxylation|RC3|−Ti(OH)₂I + H₂O|−8.8|
||TS3|Transition state|19.4|
||PC3|−Ti(OH)₃ + HI|1.5|
|Overall reaction|—|−TiI₃ → −Ti(OH)₃ + 3HI|4.5|

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `a`

| Reaction Coordinate | Relative Energy (kcal/mol) |
|---|---|
| RC1 + 2 H₂O | -6.2 |
| TS1 + 2 H₂O | 14.1 |
| PC1 + 2 H₂O | -4.4 |
| RC2 + H₂O + HI | -7.7 |
| TS2 | 10.0 |
| PC2 + H₂O + HI | -0.8 |
| RC3 + 2 HI | -5.8 |
| TS3 | 13.6 |
| PC3 + 2 HI | -0.1 |
| 3HI | 4.5 |
