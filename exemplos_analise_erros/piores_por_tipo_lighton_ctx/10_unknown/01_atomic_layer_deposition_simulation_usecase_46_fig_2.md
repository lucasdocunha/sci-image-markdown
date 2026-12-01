# Unknown — Exemplo 01

- **Sample ID**: `atomic-layer-deposition/simulation-usecase/46/fig_2`
- **Painel analisado (pior)**: `b` (de `6` painel(is) na figura)
- **Tipo (`figure_type`)**: `unknown`
- **Score Oficial**: **`0.00`** (`RMS = 0.00` | `TEDS = 0.00`)
- **Dimensões**: GT `(3 linhas × 2 cols)` vs Pred `(0 linhas × 0 cols)` | Válida: `False`
- **Categorias de erro**: `painel_faltando`
- **Artigo**: Initial reaction of silicon precursors with a varying number of dimethylamino ligands on a hydroxyl-terminated silicon (0 0 1) surface
- **Legenda**: Fig. 2. Adsorption configurations and energies  $(E_{\mathrm{ad}},\mathrm{eV})$  of silane, DMAS, BDMAS, TDMAS, and TeDMAS on the surface. BDMAS has two favorable adsorption configurations: BDMAS1Si81N and BDMAS2N. In the BDMAS1Si81N configuration, the  $\mathrm{Si}_{\mathrm{BDMS}}$  and  $\mathrm{N}_{\mathrm{BDMS}}$  atoms were located on the  $\mathrm{O - OH}$  and  $\mathrm{H - OH}$  atoms, respectively. In the BDMAS2N configuration, the two  $\mathrm{N}_{\mathrm{BDMS}}$  atoms were located on the two  $\mathrm{H - OH}$  atoms. The unit values are shown in  $\mathrm{\AA}$

## Imagem
![atomic-layer-deposition/simulation-usecase/46/fig_2](./01_atomic_layer_deposition_simulation_usecase_46_fig_2.jpg)

## Ground Truth Oficial — Painel `b`

| Interaction                         | Distance (Å) |
|------------------------------------|--------------|
| Si – surface O                     | 1.74         |
| Si – surface H                     | 3.03         |
| Internal ligand bond               | 1.76         |

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `b`

_(sem tabela predita / tabela inválida)_

## Todos os Painéis desta Figura (GT Completo)

### Painel `a` (`molecular structure diagram` — Score `26.88` | RMS `0.00` | TEDS `53.76`)

| Interaction                | Distance (Å) |
|---------------------------|--------------|
| H(surface) – Si           | 2.33         |
| O(surface) – H(silane)    | 2.89         |
| Internal Si–H reference   | 1.49         |

### Painel `b` (`unknown` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

| Interaction                         | Distance (Å) |
|------------------------------------|--------------|
| Si – surface O                     | 1.74         |
| Si – surface H                     | 3.03         |
| Internal ligand bond               | 1.76         |

### Painel `c` (`unknown` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

| Interaction              | Distance (Å) |
|--------------------------|--------------|
| Si – O(surface)          | 1.69         |
| N – H(surface)           | 1.76         |
| Secondary Si – surface   | 3.12         |

### Painel `d` (`unknown` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

| Interaction              | Distance (Å) |
|--------------------------|--------------|
| N – H(surface)           | 1.75         |
| N – H(surface)           | 1.83         |
| Internal ligand bond     | 1.84         |

### Painel `e` (`unknown` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

| Interaction              | Distance (Å) |
|--------------------------|--------------|
| Si – O(surface)          | 1.77         |
| N – H(surface)           | 1.76         |
| Secondary Si – surface   | 3.20         |

### Painel `f` (`unknown` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

| Interaction              | Distance (Å) |
|--------------------------|--------------|
| Si – O(surface)          | 1.75         |
| N – H(surface)           | 1.77         |
| Secondary Si – surface   | 3.44         |
