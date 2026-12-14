# Unknown — Exemplo 03

- **Sample ID**: `atomic-layer-deposition/experimental-usecase/67/FIG7_b`
- **Painel analisado (pior)**: `a` (de `1` painel(is) na figura)
- **Tipo (`figure_type`)**: `unknown`
- **Score Oficial**: **`34.63`** (`RMS = 4.65` | `TEDS = 64.61`)
- **Dimensões**: GT `(14 linhas × 3 cols)` vs Pred `(9 linhas × 3 cols)` | Válida: `True`
- **Categorias de erro**: `—`
- **Artigo**: Effect of plasma parameters on the properties of  $\mathbf{V}_2\mathbf{O}_5$  deposited by plasma-enhanced atomic layer deposition

## Imagem
![atomic-layer-deposition/experimental-usecase/67/FIG7_b](./03_atomic_layer_deposition_experimental_usecase_67_FIG7_b.jpg)

## Ground Truth Oficial — Painel `a`

| Raman shift (cm⁻¹) | Intensity - Inductive (a.u.) | Intensity - Capacitive (a.u.) |
|-------------------|------------------------------|-------------------------------|
| 100               | 0.00                         | 0.00                          |
| 150               | 0.05                         | 0.30                          |
| 200               | 0.08                         | 0.60                          |
| 250               | 0.06                         | 0.45                          |
| 300               | 0.05                         | 0.40                          |
| 350               | 0.04                         | 0.38                          |
| 400               | 0.03                         | 0.35                          |
| 450               | 0.03                         | 0.32                          |
| 500               | 0.02                         | 0.28                          |
| 600               | 0.02                         | 0.24                          |
| 700               | 0.01                         | 0.20                          |
| 800               | 0.01                         | 0.15                          |
| 900               | 0.00                         | 0.10                          |
| 1000              | 0.00                         | 0.05                          |

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `a`

| Raman shift (cm⁻¹) | Intensity (a.u.) | Assignment |
|---|---|---|
| 150 | 0.05 | Ag |
| 165 | 0.12 | B₂g |
| 285 | 0.25 | B₃g |
| 355 | 0.18 | B₂g |
| 395 | 0.08 | Al₂O₃ |
| 455 | 0.22 | Ag |
| 525 | 0.15 | Al₂O₃ |
| 655 | 0.10 | B₁g |
| 950 | 0.30 | Ag |
