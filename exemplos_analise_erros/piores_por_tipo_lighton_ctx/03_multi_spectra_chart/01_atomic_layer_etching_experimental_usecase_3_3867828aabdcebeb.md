# Multi Spectra Chart — Exemplo 01

- **Sample ID**: `atomic-layer-etching/experimental-usecase/3/3867828aabdcebeb2d14ad2a2fb95a1a072eb6ee61ceaf985a0a438c2fdc01d5`
- **Painel analisado (pior)**: `c` (de `3` painel(is) na figura)
- **Tipo (`figure_type`)**: `multi spectra chart`
- **Score Oficial**: **`0.00`** (`RMS = 0.00` | `TEDS = 0.00`)
- **Dimensões**: GT `(4 linhas × 7 cols)` vs Pred `(0 linhas × 0 cols)` | Válida: `False`
- **Categorias de erro**: `painel_faltando`
- **Artigo**: Atomic Layer Etching Mechanism of  $\mathrm{MoS}_2$  for Nanodevices

## Imagem
![atomic-layer-etching/experimental-usecase/3/3867828aabdcebeb2d14ad2a2fb95a1a072eb6ee61ceaf985a0a438c2fdc01d5](./01_atomic_layer_etching_experimental_usecase_3_3867828aabdcebeb.jpg)

## Ground Truth Oficial — Painel `c`

| Wavenumber (cm⁻¹) | Intensity (a.u.) Pristine Bi|Intensity (a.u.) Cl ads|Intensity (a.u.) 30s Ar|Intensity (a.u.) 60s Ar|Intensity (a.u.) 120s Ar|Intensity (a.u.) Pristine Mono|
|---|---|---|---|---|---|---|
| 580 | - |- |- |- |- |- |
| 620 | Peak 0.6*I |Peak 0.6*I |Peak 0.8*I |Peak 0.9*I |Peak 1*I |Peak 1*I |
| 665 | Peak 0.6*I |Peak 0.6*I |Peak 0.8*I |Peak 0.9*I |Peak 1*I |Peak 1*I |
| 720 | - |- |- |- |- |- |

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `c`

_(sem tabela predita / tabela inválida)_

## Todos os Painéis desta Figura (GT Completo)

### Painel `a` (`reaction scheme` — Score `34.97` | RMS `0.00` | TEDS `69.94`)

| Reaction Step | Description |
|---|---|
| Pristine (bilayer) | Initial state with bilayer structure |
| Cl adsorption | Chlorine atoms adsorb onto the surface |
| Ar 30 s | Argon gas exposure for 30 seconds |
| Ar 60 s | Argon gas exposure for 60 seconds |
| Ar 120 s | Argon gas exposure for 120 seconds |
| Pristine (monolayer) | Final state with monolayer structure |

### Painel `b` (`stacked spectra chart` — Score `20.68` | RMS `0.00` | TEDS `41.36`)

| Wavenumber (cm⁻¹) | Intensity (a.u.) Pristine Bi|Intensity (a.u.) Cl ads|Intensity (a.u.) 30s Ar|Intensity (a.u.) 60s Ar|Intensity (a.u.) 120s Ar|Intensity (a.u.) Pristine Mono|
|---|---|---|---|---|---|---|
| 370 | - |- |- |- |- |- |
| 383 | Peak 1*I |Peak 1*I |Peak 0.9*I |Peak 0.6*I |Peak 0.5*I |Peak 0.4*I |
| 390 | - |- |- |- |- |- |
| 405 | Peak 1*I |Peak 1*I |Peak 0.9*I |Peak 0.6*I |Peak 0.5*I |Peak 0.4*I |
| 420 | - |- |- |- |- |- |

### Painel `c` (`multi spectra chart` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

| Wavenumber (cm⁻¹) | Intensity (a.u.) Pristine Bi|Intensity (a.u.) Cl ads|Intensity (a.u.) 30s Ar|Intensity (a.u.) 60s Ar|Intensity (a.u.) 120s Ar|Intensity (a.u.) Pristine Mono|
|---|---|---|---|---|---|---|
| 580 | - |- |- |- |- |- |
| 620 | Peak 0.6*I |Peak 0.6*I |Peak 0.8*I |Peak 0.9*I |Peak 1*I |Peak 1*I |
| 665 | Peak 0.6*I |Peak 0.6*I |Peak 0.8*I |Peak 0.9*I |Peak 1*I |Peak 1*I |
| 720 | - |- |- |- |- |- |
