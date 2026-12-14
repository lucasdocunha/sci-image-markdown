# Molecular Structure Diagram — Exemplo 03

- **Sample ID**: `atomic-layer-deposition/simulation-usecase/1/figure_14`
- **Painel analisado (pior)**: `b` (de `4` painel(is) na figura)
- **Tipo (`figure_type`)**: `molecular structure diagram`
- **Score Oficial**: **`0.00`** (`RMS = 0.00` | `TEDS = 0.00`)
- **Dimensões**: GT `(3 linhas × 2 cols)` vs Pred `(0 linhas × 0 cols)` | Válida: `False`
- **Categorias de erro**: `painel_faltando`
- **Artigo**: JACS
- **Legenda**: Figure 14. ZPE-corrected PES for the iodine release reaction: (a) reactant, (b) transition state, and (c) product-like adsorption equilibrium state. Distances are shown in angstroms.

## Imagem
![atomic-layer-deposition/simulation-usecase/1/figure_14](./03_atomic_layer_deposition_simulation_usecase_1_figure_14.jpg)

## Ground Truth Oficial — Painel `b`

|Atom Pair|Bond Length (Å)|
|---------|---------------|
|Ti1−Ti2|3.28|
|Ti1−I2|3.14|
|Ti2−I4|2.80|

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `b`

_(sem tabela predita / tabela inválida)_

## Todos os Painéis desta Figura (GT Completo)

### Painel `a` (`molecular structure diagram` — Score `36.46` | RMS `0.00` | TEDS `72.93`)

|Atom Pair|Bond Length (Å)|
|---------|---------------|
|Ti1−Ti2|3.28|
|Ti1−I2|3.14|
|Ti2−I4|2.80|

### Painel `b` (`molecular structure diagram` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

|Atom Pair|Bond Length (Å)|
|---------|---------------|
|Ti1−Ti2|3.28|
|Ti1−I2|3.14|
|Ti2−I4|2.80|

### Painel `c` (`molecular structure diagram` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

|Atom Pair|Bond Length (Å)|
|---------|---------------|
|Ti−I bonds|All longer than in reactant|
|I2−I4|Formed as I2 molecule|

### Painel `d` (`reaction energy profile diagram` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

|Reaction Coordinate|Relative Energy (kcal/mol)|
|-------------------|--------------------------|
|Reactant|0.0|
|Transition State|61.9|
|Product|57.8|
