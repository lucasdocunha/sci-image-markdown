# Molecular Structure Diagram — Exemplo 02

- **Sample ID**: `atomic-layer-deposition/simulation-usecase/1/figure_13`
- **Painel analisado (pior)**: `b` (de `4` painel(is) na figura)
- **Tipo (`figure_type`)**: `molecular structure diagram`
- **Score Oficial**: **`0.00`** (`RMS = 0.00` | `TEDS = 0.00`)
- **Dimensões**: GT `(2 linhas × 2 cols)` vs Pred `(0 linhas × 0 cols)` | Válida: `False`
- **Categorias de erro**: `painel_faltando`
- **Artigo**: JACS
- **Legenda**: Figure 13. ZPE-corrected PES for the reaction of  $\mathrm{TiI_4}$  with surface iodine species: (a) adsorption equilibrium state, (b) first transition state, (c) reaction intermediate, and (d) second transition state. Distances are shown in angstroms.

## Imagem
![atomic-layer-deposition/simulation-usecase/1/figure_13](./02_atomic_layer_deposition_simulation_usecase_1_figure_13.jpg)

## Ground Truth Oficial — Painel `b`

|Atom|Bond Length (Å)|
|----|---------------|
|Ti|O1: 2.26|
|H|O2: 1.90|

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `b`

_(sem tabela predita / tabela inválida)_

## Todos os Painéis desta Figura (GT Completo)

### Painel `a` (`reaction energy profile diagram` — Score `40.38` | RMS `0.00` | TEDS `80.77`)

|Reaction Coordinates|Relative Energy (kcal/mol)|
|--------------------|--------------------------|
|H₂O + (HO)₂SiO(OH)₂|0.0|
|Adsorbed H₂O on Ti−O1/H−O2|-5.8|
|Metastable Intermediate (M)|8.5|
|Product (HI + SiO2)|-13.0|

### Painel `b` (`molecular structure diagram` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

|Atom|Bond Length (Å)|
|----|---------------|
|Ti|O1: 2.26|
|H|O2: 1.90|

### Painel `c` (`molecular structure diagram` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

|Atom|Bond Length (Å)|
|----|---------------|
|Si|O: 1.85|
|H|O: 1.90|

### Painel `d` (`molecular structure diagram` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

|Atom|Bond Length (Å)|
|----|---------------|
|Si|O: 1.64|
|H|O: 1.90|
