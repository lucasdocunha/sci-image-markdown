# Reaction Energy Profile Diagram — Exemplo 03

- **Sample ID**: `atomic-layer-deposition/simulation-usecase/51/fig_4`
- **Painel analisado (pior)**: `a` (de `1` painel(is) na figura)
- **Tipo (`figure_type`)**: `reaction energy profile diagram`
- **Score Oficial**: **`35.10`** (`RMS = 0.00` | `TEDS = 70.19`)
- **Dimensões**: GT `(3 linhas × 2 cols)` vs Pred `(3 linhas × 3 cols)` | Válida: `True`
- **Categorias de erro**: `colunas_divergentes`
- **Artigo**: Effects of  $\mathsf{H}_2$  and  $\mathsf{N}_2$  treatment for  $\mathsf{B}_2\mathsf{H}_6$  dosing process on TiN surfaces during atomic layer deposition: an ab initio study†
- **Legenda**: Fig. 4 Calculated energy diagram of  $\mathsf{H}_{2}$  and  $\mathsf{N}_2$  decomposition on the TiN (001), the Ti-terminated TiN (111), and N-terminated TiN (111) surface.

## Imagem
![atomic-layer-deposition/simulation-usecase/51/fig_4](./03_atomic_layer_deposition_simulation_usecase_51_fig_4.jpg)

## Ground Truth Oficial — Painel `a`

| Figure | Energy (eV) |
| --- | --- |
| TiN (001) | E_a = 4.92, E_s = 1.68, 3.25, 1.00, -0.04, 0.01 |
| N-terminated TiN (111) | E_a = 1.45, E_s = 0.26, 1.23, -0.01, -0.01, -4.67 |
| Ti-terminated TiN (111) | E_a = 0.11, E_s = 0.92, -2.60, -3.44, -5.50 |

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `a`

| Reaction Step | Energy (eV) H₂ | Energy (eV) N₂ |
|---|---|---|
| IS | -0.04 | 0.01 |
| TS | 1.68 | 4.92 |
| FS | 1.00 | 3.25 |
