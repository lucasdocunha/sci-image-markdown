# Spectra Chart — Exemplo 03

- **Sample ID**: `atomic-layer-etching/experimental-usecase/31/fig_4`
- **Painel analisado (pior)**: `b` (de `2` painel(is) na figura)
- **Tipo (`figure_type`)**: `spectra chart`
- **Score Oficial**: **`21.56`** (`RMS = 0.00` | `TEDS = 43.12`)
- **Dimensões**: GT `(6 linhas × 5 cols)` vs Pred `(3 linhas × 2 cols)` | Válida: `True`
- **Categorias de erro**: `colunas_divergentes;amostragem_linhas`
- **Artigo**: Atomic layer etching of high-k oxide thin films using hexafluoroacetylacetone and oxygen radicals
- **Legenda**: Fig. 4. AR-XPS analysis of as-deposited  $\mathrm{HfO_2}$  and  $\mathrm{HfO_2}$  treated with Hhfac at  $100^{\circ}\mathrm{C}$  and  $300^{\circ}\mathrm{C}$ , focusing on (a) Hf 4f, (b) O 1 s, (c) C 1 s, and (d) F 1 s spectra. (e) XPS atomic composition of as-deposited  $\mathrm{HfO_2}$ ,  $\mathrm{HfO_2}$  after O radical treatment,  $\mathrm{HfO_2}$  after Hhfac exposure at  $100^{\circ}\mathrm{C}$  and  $300^{\circ}\mathrm{C}$ , and  $\mathrm{HfO_2}$  following 30 ALE cycles at the same temperatures. The atomic composition for  $\mathrm{HfO_2}$  after Hhfac exposure was obtained from the XPS spectra in (a)-(d), while the data for 30 ALE cycles was obtained from Fig. S5.

## Imagem
![atomic-layer-etching/experimental-usecase/31/fig_4](./03_atomic_layer_etching_experimental_usecase_31_fig_4.jpg)

## Ground Truth Oficial — Painel `b`

| Treatment                     | Hf 4f (%) | O 1s (%) | C 1s (%) | F 1s (%) |
|------------------------------|-----------|----------|----------|----------|
| As-dep                       | 25        | 60       | 15       | 10       |
| O radical treatment          | 60        | 65       | 15       | 5        |
| Hhfac exposure @ 100 °C      | 22        | 55       | 33       | 12       |
| Hhfac exposure @ 300 °C      | 20        | 55       | 40       | 10       |
| ALE @ 100 °C                 | 22        | 55       | 20       | 5        |
| ALE @ 300 °C                 | 20        | 55       | 20       | 5        |

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `b`

| Sample | Binding energy (eV) |
|---|---|
| As-dep | Peak at 532 |
| Hhfac exposure @ 100 °C | Peaks at 532, 533 |
| Hhfac exposure @ 300 °C | Peaks at 532, 533 |

## Todos os Painéis desta Figura (GT Completo)

### Painel `a` (`spectra chart` — Score `35.08` | RMS `0.00` | TEDS `70.17`)

| Treatment                  | Hf-O (%) | O-O, C-O, C=O, O-CF (%) |
|---------------------------|----------|--------------------------|
| Hhfac exposure @ 100 °C   | 87.63    | 12.37                    |
| Hhfac exposure @ 300 °C   | 73.78    | 26.22                    |

### Painel `b` (`spectra chart` — Score `21.56` | RMS `0.00` | TEDS `43.12`)

| Treatment                     | Hf 4f (%) | O 1s (%) | C 1s (%) | F 1s (%) |
|------------------------------|-----------|----------|----------|----------|
| As-dep                       | 25        | 60       | 15       | 10       |
| O radical treatment          | 60        | 65       | 15       | 5        |
| Hhfac exposure @ 100 °C      | 22        | 55       | 33       | 12       |
| Hhfac exposure @ 300 °C      | 20        | 55       | 40       | 10       |
| ALE @ 100 °C                 | 22        | 55       | 20       | 5        |
| ALE @ 300 °C                 | 20        | 55       | 20       | 5        |
