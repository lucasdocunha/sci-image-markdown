# Multiple Line Chart — Exemplo 03

- **Sample ID**: `atomic-layer-deposition/experimental-usecase/20/fig_6`
- **Painel analisado (pior)**: `a` (de `1` painel(is) na figura)
- **Tipo (`figure_type`)**: `multiple line chart`
- **Score Oficial**: **`10.61`** (`RMS = 0.00` | `TEDS = 21.22`)
- **Dimensões**: GT `(48 linhas × 4 cols)` vs Pred `(7 linhas × 4 cols)` | Válida: `True`
- **Categorias de erro**: `amostragem_linhas;cabecalho_desalinhado;grade_regular_inventada;numero_nao_numerico`
- **Artigo**: Lanthanum titanate and lithium lanthanum titanate thin films grown by atomic layer deposition†
- **Legenda**: Fig. 6 SIMS depth profiles of LLT films grown with  $\mathrm{LiO}^{\prime}\mathrm{Bu}$  pulse times of 2, 8, and  $12\mathrm{s}$ .

## Imagem
![atomic-layer-deposition/experimental-usecase/20/fig_6](./03_atomic_layer_deposition_experimental_usecase_20_fig_6.jpg)

## Ground Truth Oficial — Painel `a`

| Species | Pulse time (s) | Depth (nm) | Intensity (counts/second) |
|---|---|---|---|
| La-138 | 12 | 2.85 | 240 |
| La-138 | 12 | 20.4| 369 |
| La-138 | 12 | 95.1| 376 |
| La-138 | 12 | 111.45| 779 |
| La-138 | 12 | 128.7 | 87 |
| La-138  | 8 | 2.85 | 241 | 
| La-138  | 8 | 18.9 | 362 | 
| La-138  | 8 | 83.7 |376 | 
| La-138  | 8 | 96.3 | 867 | 
| La-138  | 8 | 115.05 | 72 | 
| La-138  | 2 | 2.85 | 241 | 
| La-138  | 2 | 18.9  | 362 | 
| La-138  | 2 | 71.85 | 389 | 
| La-138  | 2 | 79.8  | 499 | 
| La-138  | 2 | 95.85 | 71 | 
| Li-6  | 12 | 0.89  |   3869268  | 
| Li-6  | 12 | 5.7 |  448809  | 
| Li-6  | 12 | 91.35 |  490593  | 
| Li-6  | 12 | 94.95 |  851946  | 
| Li-6  | 12 | 102.3 |  349796  | 
| Li-6  | 12 | 108.45 |  481936  | 
| Li-6  | 12 | 127.2 |  42045  | 
| Li-6  | 8 | 3.15 |  481936 | 
| Li-6  | 8 | 79.35 | 481936 | 
| Li-6  | 8 | 84.75 | 882828 | 
| Li-6  | 8 | 89.4 | 282508 | 
| Li-6  | 8 | 95.4 | 481936 | 
| Li-6  | 8 | 123.15 | 7748 | 
| Li-6  | 2 | 0.75 |  1402514 | 
| Li-6  | 2 | 8.25 |  228164 | 
| Li-6  | 2 | 60.75 |  382362 | 
| Li-6  | 2 | 68.4 |  675923 | 
| Li-6  | 2 | 75 |  362475 | 
| Li-6  | 2 | 123.159 |  7748 | 
| Li-6  | 2 | 79.2 |  490593 | 
| Li-6  | 2 | 103 |  14448 | 
| Ti-48  | 12 | 2.1 | 7215184 |
| Ti-48  | 12 | 5.25 | 8933691 |
| Ti-48  | 12 | 104.1 | 5931928 |
| Ti-48  | 12 | 128.7 | 75659.94 |
| Ti-48  | 8 | 2.1 | 8621186 |
| Ti-48  | 8 | 4.95 | 9940831 |
| Ti-48  | 8 | 90.6 | 4876905 |
| Ti-48  | 8 | 123.6 | 8029 |
| Ti-48  | 2 | 2.1 |8621186 |
| Ti-48  | 2 | 4.95 | 9940831 |
| Ti-48  | 2 | 74.55 | 5524183 |
| Ti-48  | 2 | 103.95 | 14971 |

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `a`

| Depth (nm) | 12 s | 8 s | 2 s |
|---|---|---|---|
| 0 | 10^7 | 10^7 | 10^7 |
| 20 | 10^6 | 10^6 | 10^6 |
| 40 | 10^6 | 10^6 | 10^6 |
| 60 | 10^6 | 10^6 | 10^6 |
| 80 | 10^6 | 10^6 | 10^6 |
| 100 | 10^6 | 10^6 | 10^6 |
| 120 | 10^6 | 10^6 | 10^6 |
