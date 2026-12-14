# Molecular Structure Diagram — Exemplo 01

- **Sample ID**: `atomic-layer-deposition/simulation-usecase/1/figure_1`
- **Painel analisado (pior)**: `b` (de `3` painel(is) na figura)
- **Tipo (`figure_type`)**: `molecular structure diagram`
- **Score Oficial**: **`0.00`** (`RMS = 0.00` | `TEDS = 0.00`)
- **Dimensões**: GT `(1 linhas × 3 cols)` vs Pred `(0 linhas × 0 cols)` | Válida: `False`
- **Categorias de erro**: `painel_faltando`
- **Artigo**: JACS
- **Legenda**: Figure 1. Cluster models used to represent the active functional groups on the  $\mathrm{SiO_2}$  substrate: (a)  $\mathrm{(SiH_3O)_3Si - OH}$  cluster used to represent isolated surface  $-\mathrm{OH}$  groups, (b)  $\mathrm{Si_6O_7H_{14}}$  cluster used to represent adjacent hydrogen-bonded  $-\mathrm{OH}$  groups, and (c) the  $\mathrm{Si_2O_6H_4}$  cluster used to represent oxygen bridges on the  $\mathrm{SiO_2}$  substrate.

## Imagem
![atomic-layer-deposition/simulation-usecase/1/figure_1](./01_atomic_layer_deposition_simulation_usecase_1_figure_1.jpg)

## Ground Truth Oficial — Painel `b`

| Surface Functional Group | Cluster Model | Notes |
|--------------------------|---------------|-------|
| Adjacent hydrogen-bonded –OH groups | Small cluster | Representative of –OH groups with hydrogen bonding |

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `b`

_(sem tabela predita / tabela inválida)_

## Todos os Painéis desta Figura (GT Completo)

### Painel `a` (`molecular structure diagram` — Score `28.96` | RMS `0.00` | TEDS `57.93`)

| Surface Functional Group | Cluster Model | Notes |
|--------------------------|---------------|-------|
| Isolated –OH groups      | Small cluster | Representative of single hydroxyl sites on SiO₂ |

### Painel `b` (`molecular structure diagram` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

| Surface Functional Group | Cluster Model | Notes |
|--------------------------|---------------|-------|
| Adjacent hydrogen-bonded –OH groups | Small cluster | Representative of –OH groups with hydrogen bonding |

### Painel `c` (`molecular structure diagram` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

| Surface Functional Group | Cluster Model | Notes |
|--------------------------|---------------|-------|
| Oxygen bridges           | Small cluster | Represents Si–O–Si bridge sites on the surface |
