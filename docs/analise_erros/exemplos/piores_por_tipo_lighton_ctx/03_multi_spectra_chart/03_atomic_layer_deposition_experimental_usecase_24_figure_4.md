# Multi Spectra Chart — Exemplo 03

- **Sample ID**: `atomic-layer-deposition/experimental-usecase/24/figure_4`
- **Painel analisado (pior)**: `b` (de `2` painel(is) na figura)
- **Tipo (`figure_type`)**: `multi spectra chart`
- **Score Oficial**: **`9.73`** (`RMS = 0.00` | `TEDS = 19.46`)
- **Dimensões**: GT `(48 linhas × 4 cols)` vs Pred `(6 linhas × 5 cols)` | Válida: `True`
- **Categorias de erro**: `colunas_divergentes;amostragem_linhas;grade_regular_inventada`
- **Artigo**: Atomic Layer Deposition of Titanium Dioxide Thin Films from  $\mathrm{Cp^{*}Ti(OMe)_{3}}$  and Ozone
- **Legenda**: Figure 4. XPS core energy spectra for (a) titanium  $2\mathrm{p}$  orbital and (b) oxygen 1s orbital.

## Imagem
![atomic-layer-deposition/experimental-usecase/24/figure_4](./03_atomic_layer_deposition_experimental_usecase_24_figure_4.jpg)

## Ground Truth Oficial — Painel `b`

| Binding Energy (eV) | Intensity (10³ counts/s) | Condition        | Remark        |
|-------------------:|--------------------:|------------------|---------------|
| 525                | 2.26                | O 1s measured   |               |
| 525                | 2.26                | O 1s TiOx       |               |
| 525                | 2.26                | O 1s            |               |
| 525                |                     | Background      |               |
| 526                | 2.26                | O 1s measured   |               |
| 526                | 2.26                | O 1s TiOx       |               |
| 526                | 2.26                | O 1s            |               |
| 526                |                     | Background      |               |
| 527                | 2.26                | O 1s measured   |               |
| 527                | 2.26                | O 1s TiOx       |               |
| 527                | 2.26                | O 1s            |               |
| 527                |                     | Background      |               |
| 528                | 2.39                | O 1s measured   |               |
| 528                | 2.39                | O 1s TiOx       |               |
| 528                | 2.39                | O 1s            |               |
| 528                |                     | Background      |               |
| 529                | 2.78                | O 1s measured   |               |
| 529                | 2.71                | O 1s TiOx       |               |
| 529                | 2.45                | O 1s            |               |
| 529                | 2.39                | Background      |               |
| 530                | 22.20               | O 1s measured   | Primary peak  |
| 530                | 21.70               | O 1s TiOx       |               |
| 530                | 2.71                | O 1s            |               |
| 530                | 2.45                | Background      |               |
| 531                | 16.40               | O 1s measured   |               |
| 531                | 15.11               | O 1s TiOx       |               |
| 531                | 3.88                | O 1s            |               |
| 531                | 2.65                | Background      |               |
| 532                | 5.03                | O 1s measured   |               |
| 532                | 3.22                | O 1s TiOx       |               |
| 532                | 4.71                | O 1s            |               |
| 532                | 2.84                | Background      |               |
| 533                | 3.48                | O 1s measured   |               |
| 533                | 2.84                | O 1s TiOx       |               |
| 533                | 3.55                | O 1s            |               |
| 533                | 2.78                | Background      |               |
| 534                | 2.78                | O 1s measured   |               |
| 534                | 2.78                | O 1s TiOx       |               |
| 534                | 2.84                | O 1s            |               |
| 534                | 2.71                | Background      |               |
| 535                | 2.90                | O 1s measured   |               |
| 535                | 2.90                | O 1s TiOx       |               |
| 535                |                     | O 1s            |               |
| 535                |                     | Background      |               |
| 536                | 3.16                | O 1s measured   |               |
| 536                | 3.16                | O 1s TiOx       |               |
| 536                |                     | O 1s            |               |
| 536                |                     | Background      |               |

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `b`

| Binding energy (eV) | O 1s measured (10^3 counts/s) | O 1s TiOx (10^3 counts/s) | O 1s (10^3 counts/s) | Background (10^3 counts/s) |
|---|---|---|---|---|
| 526 | 0 | 0 | 0 | 0 |
| 528 | 0 | 0 | 0 | 0 |
| 530 | 22 | 0 | 0 | 0 |
| 532 | 0 | 4 | 0 | 0 |
| 534 | 0 | 0 | 0 | 0 |
| 536 | 0 | 0 | 0 | 0 |

## Todos os Painéis desta Figura (GT Completo)

### Painel `a` (`multi spectra chart` — Score `15.67` | RMS `0.00` | TEDS `31.33`)

| Binding Energy (eV) | Intensity (10³ counts/s) | Condition         | Remark          |
|-------------------:|--------------------:|-------------------|-----------------|
| 454                | 0.49                | Ti 2p measured    |                 |
| 454                | 0.49                | Background        |                 |
| 455                | 0.55                | Ti 2p measured    |                 |
| 455                | 0.55                | Background        |                 |
| 456                | 0.60                | Ti 2p measured    |                 |
| 456                | 0.60                | Background        |                 |
| 457                | 0.71                | Ti 2p measured    |                 |
| 457                | 0.49                | Background        |                 |
| 458                | 1.61                | Ti 2p measured    |                 |
| 458                | 0.49                | Background        |                 |
| 459                | 17.23               | Ti 2p measured    | Primary peak    |
| 459                | 0.91                | Background        |                 |
| 460                | 8.48                | Ti 2p measured    |                 |
| 460                | 1.34                | Background        |                 |
| 461                | 2.08                | Ti 2p measured    |                 |
| 461                | 1.50                | Background        |                 |
| 462                | 1.76                | Ti 2p measured    |                 |
| 462                | 1.50                | Background        |                 |
| 463                | 2.13                | Ti 2p measured    |                 |
| 463                | 1.50                | Background        |                 |
| 464                | 3.77                | Ti 2p measured    |                 |
| 464                | 1.55                | Background        |                 |
| 465                | 6.20                | Ti 2p measured    | Secondary peak  |
| 465                | 1.76                | Background        |                 |
| 466                | 4.04                | Ti 2p measured    |                 |
| 466                | 1.87                | Background        |                 |
| 467                | 2.45                | Ti 2p measured    |                 |
| 467                | 2.03                | Background        |                 |
| 468                | 2.13                | Ti 2p measured    |                 |
| 468                | 2.03                | Background        |                 |
| 469                | 2.03                | Ti 2p measured    |                 |
| 469                |                     | Background        |                 |
| 470                | 2.24                | Ti 2p measured    |                 |
| 470                |                     | Background        |                 |

### Painel `b` (`multi spectra chart` — Score `9.73` | RMS `0.00` | TEDS `19.46`)

| Binding Energy (eV) | Intensity (10³ counts/s) | Condition        | Remark        |
|-------------------:|--------------------:|------------------|---------------|
| 525                | 2.26                | O 1s measured   |               |
| 525                | 2.26                | O 1s TiOx       |               |
| 525                | 2.26                | O 1s            |               |
| 525                |                     | Background      |               |
| 526                | 2.26                | O 1s measured   |               |
| 526                | 2.26                | O 1s TiOx       |               |
| 526                | 2.26                | O 1s            |               |
| 526                |                     | Background      |               |
| 527                | 2.26                | O 1s measured   |               |
| 527                | 2.26                | O 1s TiOx       |               |
| 527                | 2.26                | O 1s            |               |
| 527                |                     | Background      |               |
| 528                | 2.39                | O 1s measured   |               |
| 528                | 2.39                | O 1s TiOx       |               |
| 528                | 2.39                | O 1s            |               |
| 528                |                     | Background      |               |
| 529                | 2.78                | O 1s measured   |               |
| 529                | 2.71                | O 1s TiOx       |               |
| 529                | 2.45                | O 1s            |               |
| 529                | 2.39                | Background      |               |
| 530                | 22.20               | O 1s measured   | Primary peak  |
| 530                | 21.70               | O 1s TiOx       |               |
| 530                | 2.71                | O 1s            |               |
| 530                | 2.45                | Background      |               |
| 531                | 16.40               | O 1s measured   |               |
| 531                | 15.11               | O 1s TiOx       |               |
| 531                | 3.88                | O 1s            |               |
| 531                | 2.65                | Background      |               |
| 532                | 5.03                | O 1s measured   |               |
| 532                | 3.22                | O 1s TiOx       |               |
| 532                | 4.71                | O 1s            |               |
| 532                | 2.84                | Background      |               |
| 533                | 3.48                | O 1s measured   |               |
| 533                | 2.84                | O 1s TiOx       |               |
| 533                | 3.55                | O 1s            |               |
| 533                | 2.78                | Background      |               |
| 534                | 2.78                | O 1s measured   |               |
| 534                | 2.78                | O 1s TiOx       |               |
| 534                | 2.84                | O 1s            |               |
| 534                | 2.71                | Background      |               |
| 535                | 2.90                | O 1s measured   |               |
| 535                | 2.90                | O 1s TiOx       |               |
| 535                |                     | O 1s            |               |
| 535                |                     | Background      |               |
| 536                | 3.16                | O 1s measured   |               |
| 536                | 3.16                | O 1s TiOx       |               |
| 536                |                     | O 1s            |               |
| 536                |                     | Background      |               |
