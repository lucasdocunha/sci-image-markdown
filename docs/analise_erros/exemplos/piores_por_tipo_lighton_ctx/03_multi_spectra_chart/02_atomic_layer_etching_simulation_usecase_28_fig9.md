# Multi Spectra Chart — Exemplo 02

- **Sample ID**: `atomic-layer-etching/simulation-usecase/28/fig9`
- **Painel analisado (pior)**: `a` (de `1` painel(is) na figura)
- **Tipo (`figure_type`)**: `multi spectra chart`
- **Score Oficial**: **`7.03`** (`RMS = 0.00` | `TEDS = 14.06`)
- **Dimensões**: GT `(5 linhas × 4 cols)` vs Pred `(66 linhas × 2 cols)` | Válida: `True`
- **Categorias de erro**: `colunas_divergentes;amostragem_linhas;grade_regular_inventada`
- **Artigo**: Spontaneous etching of  $\mathsf{B}_2\mathsf{O}_3$  by HF gas studied using infrared spectroscopy, mass spectrometry, and density functional theory
- **Legenda**: FIG.9. Mass spectrum of products monitored in the range of  $m / z = 70-140$  amu during spontaneous etching of  $\mathrm{B}_2\mathrm{O}_3$  by HF at  $150^{\circ}C$  during the a first HF exposure and (b) fifth HF exposure. Observed products are  $\mathrm{B}_3\mathrm{O}_3\mathrm{F}_3$ ,  $\mathrm{B}_3\mathrm{O}_3\mathrm{F}_2\mathrm{OH}$ , and  $\mathrm{B}_3\mathrm{O}_3\mathrm{F}(\mathrm{OH})_2$  boroxine rings.

## Imagem
![atomic-layer-etching/simulation-usecase/28/fig9](./02_atomic_layer_etching_simulation_usecase_28_fig9.jpg)

## Ground Truth Oficial — Painel `a`

| m/z range | Assigned ion | Relative intensity | HF exposure |
|-----------|--------------|--------------------|-------------|
| ~78–80    | B2F3⁺ / B2F2(OH)⁺     | High         |   1st HF  |
| ~90–95    | B2OF3⁺ / B2OF2(OH)⁺   | Moderate     |   1st HF  |
| ~115–120  | B3O3F2⁺ / B3O3F(OH)⁺  | Low–moderate |   1st HF  |
| ~135–140  | B3O3F3⁺ / B3O3F2(OH)⁺ | Low          |   1st HF  |
| 70–140    |     -                | Near zero    |   5th HF  |

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `a`

| m/z | Intensity (mV) |
|---|---|
| 75 | 0 |
| 76 | 0 |
| 77 | 0 |
| 78 | 0 |
| 79 | 0 |
| 80 | 6.5 |
| 81 | 0 |
| 82 | 0 |
| 83 | 0 |
| 84 | 0 |
| 85 | 0 |
| 86 | 0 |
| 87 | 0 |
| 88 | 0 |
| 89 | 0 |
| 90 | 0 |
| 91 | 0 |
| 92 | 0 |
| 93 | 0 |
| 94 | 0 |
| 95 | 0 |
| 96 | 0 |
| 97 | 0 |
| 98 | 0 |
| 99 | 0 |
| 100 | 0 |
| 101 | 0 |
| 102 | 0 |
| 103 | 0 |
| 104 | 0 |
| 105 | 0 |
| 106 | 0 |
| 107 | 0 |
| 108 | 0 |
| 109 | 0 |
| 110 | 0 |
| 111 | 0 |
| 112 | 0 |
| 113 | 0 |
| 114 | 0 |
| 115 | 0 |
| 116 | 0 |
| 117 | 0 |
| 118 | 0 |
| 119 | 0 |
| 120 | 0 |
| 121 | 0 |
| 122 | 0 |
| 123 | 0 |
| 124 | 0 |
| 125 | 0 |
| 126 | 0 |
| 127 | 0 |
| 128 | 0 |
| 129 | 0 |
| 130 | 0 |
| 131 | 0 |
| 132 | 0 |
| 133 | 0 |
| 134 | 0 |
| 135 | 0 |
| 136 | 0 |
| 137 | 0 |
| 138 | 0 |
| 139 | 0 |
| 140 | 0 |
