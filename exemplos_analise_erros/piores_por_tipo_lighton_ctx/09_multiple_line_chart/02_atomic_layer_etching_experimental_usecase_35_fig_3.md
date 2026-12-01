# Multiple Line Chart — Exemplo 02

- **Sample ID**: `atomic-layer-etching/experimental-usecase/35/fig_3`
- **Painel analisado (pior)**: `g` (de `8` painel(is) na figura)
- **Tipo (`figure_type`)**: `multiple line chart`
- **Score Oficial**: **`0.00`** (`RMS = 0.00` | `TEDS = 0.00`)
- **Dimensões**: GT `(1 linhas × 4 cols)` vs Pred `(0 linhas × 0 cols)` | Válida: `False`
- **Categorias de erro**: `painel_faltando`
- **Artigo**: RESEARCH ARTICLE | JUNE 20 2023
- **Legenda**: FIG. 3. Thickness change of  $\mathrm{TiO_2}$  and  $\mathrm{ZrO_2}$  thin films when exposed to  $\mathrm{WF_6}$  [(a) and (e)],  $\mathrm{BCl_3}$  [(b) and (f)],  $\mathrm{SOCl_2}$  [(c) and (g)], or  $\mathrm{TiCl_4}$  [(d) and (h)] doses at various temperatures as measured by in situ ellipsometry.

## Imagem
![atomic-layer-etching/experimental-usecase/35/fig_3](./02_atomic_layer_etching_experimental_usecase_35_fig_3.jpg)

## Ground Truth Oficial — Painel `g`

| Chemistry|Substrate|Temperatures (°C)|Trend Summary|
|----------|---------|-----------------|-------------|
|SOCl2|ZrO2|250–325|Poor etching; sulfate formation|

## Predição do Modelo (`LightOnOCR-3-4B + Context`) — Painel `g`

_(sem tabela predita / tabela inválida)_

## Todos os Painéis desta Figura (GT Completo)

### Painel `a` (`multiple line chart` — Score `18.97` | RMS `0.00` | TEDS `37.94`)

| Chemistry|Substrate|Temperatures (°C)|Trend Summary|
|----------|---------|-----------------|-------------|
|WF6|TiO2|160, 180, 200, 220, 240|Initial swelling → etching at high T|

### Painel `b` (`multiple line chart` — Score `19.11` | RMS `0.00` | TEDS `38.21`)

| Chemistry|Substrate|Temperatures (°C)|Trend Summary|
|----------|---------|-----------------|-------------|
|BCl3|TiO2|200–280|Mild etch; self-limiting behavior|

### Painel `c` (`multiple line chart` — Score `18.83` | RMS `0.00` | TEDS `37.66`)

| Chemistry|Substrate|Temperatures (°C)|Trend Summary|
|----------|---------|-----------------|-------------|
|SOCl2|TiO2|160–240|Clean etching; strong self-limiting|

### Painel `d` (`multiple line chart` — Score `18.55` | RMS `0.00` | TEDS `37.10`)

| Chemistry|Substrate|Temperatures (°C)|Trend Summary|
|----------|---------|-----------------|-------------|
|TiCl4|TiO2|160–240|Weak reaction; minimal change|

### Painel `e` (`multiple line chart` — Score `19.01` | RMS `0.00` | TEDS `38.01`)

| Chemistry|Substrate|Temperatures (°C)|Trend Summary|
|----------|---------|-----------------|-------------|
|WF6|ZrO2|250, 275, 300, 325|Immediate shrinkage → stronger at high T|

### Painel `f` (`multiple line chart` — Score `23.37` | RMS `0.00` | TEDS `46.75`)

| Chemistry|Substrate|Temperatures (°C)|Trend Summary|
|----------|---------|-----------------|-------------|
|BCl3|ZrO2|250–325|Best etching at high T|

### Painel `g` (`multiple line chart` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

| Chemistry|Substrate|Temperatures (°C)|Trend Summary|
|----------|---------|-----------------|-------------|
|SOCl2|ZrO2|250–325|Poor etching; sulfate formation|

### Painel `h` (`multiple line chart` — Score `0.00` | RMS `0.00` | TEDS `0.00`)

| Chemistry|Substrate|Temperatures (°C)|Trend Summary|
|----------|---------|-----------------|-------------|
|TiCl4|ZrO2|250–325|Slight etching at high T|
