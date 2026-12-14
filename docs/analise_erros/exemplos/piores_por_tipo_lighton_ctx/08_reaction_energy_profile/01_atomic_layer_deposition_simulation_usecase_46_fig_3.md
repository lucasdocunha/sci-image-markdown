# Reaction Energy Profile Diagram — Exemplo 01

- **Sample ID**: `atomic-layer-deposition/simulation-usecase/46/fig_3`
- **Painel analisado (pior)**: `a` (de `2` painel(is) na figura)
- **Tipo (`figure_type`)**: `reaction energy profile diagram`
- **Score Oficial**: **`24.72`** (`RMS = 0.00` | `TEDS = 49.44`)
- **Dimensões**: GT `(8 linhas × 2 cols)` vs Pred `(3 linhas × 2 cols)` | Válida: `True`
- **Categorias de erro**: `amostragem_linhas;cabecalho_desalinhado`
- **Artigo**: Initial reaction of silicon precursors with a varying number of dimethylamino ligands on a hydroxyl-terminated silicon (0 0 1) surface
- **Legenda**: Fig. 3. Energy variations for the (a) BDMAS and (b) TeDMAS reaction with  $-\mathrm{OH}$  on the surface. The unit values are shown in Å.

## Imagem
![atomic-layer-deposition/simulation-usecase/46/fig_3](./01_atomic_layer_deposition_simulation_usecase_46_fig_3.jpg)

## Ground Truth Oficial — Painel `a`

| State | Energy (eV) |
|---|---|
| Adsorption state | 0.69 |
| Transition state | 1.10 |
| Reaction state | 1.49 |
| Adsorption state | 2.53 |
| Transition state | 1.90 |
| Reaction state | 1.49 |
| Adsorption state | 0.28 |
| Reaction state | -1.69 |

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `a`

| Energy (eV) | State |
|---|---|
| 0.69 | Adsorption state |
| 0.28 | Transition state |
| -1.0 | Reaction state |

## Todos os Painéis desta Figura (GT Completo)

### Painel `a` (`reaction energy profile diagram` — Score `24.72` | RMS `0.00` | TEDS `49.44`)

| State | Energy (eV) |
|---|---|
| Adsorption state | 0.69 |
| Transition state | 1.10 |
| Reaction state | 1.49 |
| Adsorption state | 2.53 |
| Transition state | 1.90 |
| Reaction state | 1.49 |
| Adsorption state | 0.28 |
| Reaction state | -1.69 |

### Painel `b` (`reaction energy profile diagram` — Score `24.72` | RMS `0.00` | TEDS `49.44`)

| State | Energy (eV) |
|---|---|
| Adsorption state | 0.84 |
| Transition state | 1.03 |
| Reaction state | 1.83 |
| Adsorption state | 2.23 |
| Transition state | 2.02 |
| Reaction state | 1.81 |
| Adsorption state | 1.67 |
| Reaction state | -1.69 |
