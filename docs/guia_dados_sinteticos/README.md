# 🧪 Guia Prático de Dados Sintéticos — Melhor Versão (`LightOnOCR-3-4B + Context` + `Hybrid`)

Este guia reúne **o que gerar, quanto gerar, o formato exato esperado pelo pipeline** e **exemplos visuais completos** (sintéticos modelo + referências reais do treino) para criar dados sintéticos compatíveis com a nossa melhor receita (**`42.59`** pico / **`42.36 ± 0.34`** em 3 seeds — acima do 1º lugar do leaderboard `41.81`).

---

## 1. Por que os sintéticos anteriores caíram (e o que corrigir agora)

| Experimento anterior | Score `Hybrid` (3 seeds) | O que atrapalhou |
| :--- | :---: | :--- |
| **`LightOnOCR-3-4B + Context` (atual recorde)** | **`42.36 ± 0.34`** | Referência (723 reais com contexto, 42.7% multi-painel, recorte híbrido só na inferência) |
| `+ Synth270` | `40.89 ± 0.36` | Sintéticos **sem `context`** e **100% single-panel** (derrubou o `Whole`) |
| `+ HybridBBox + Context + Synth324` | `40.10 ± 0.57` | Mistura com 843 recortes single-panel diluiu multi-painel (`16.3%`) + overfitting após época 1 (`eval_loss: 0.372 → 0.395 → 0.421`) + contexto de template muito repetitivo |

**Regra de ouro para a nova leva:**
1. **Sempre incluir `context` realista e variado** (`Paper Title`, `Domain`, `Figure Type`, `Figure Caption`), **sem vazar os números da tabela na legenda**.
2. **Manter ~40%–45% de figuras multi-painel** (`(a), (b)` ou `(a), (b), (c)`), refletindo os **42.7%** (309/723) do treino real.
3. **Focar nos tipos de gráfico onde o nosso modelo mais perde RMS** (espectros, multi-eixo, múltiplas linhas, mapas de calor e perfis de energia).
4. **Usar proporção controlada no treino** (começar testando **100 a 200 figuras sintéticas**, ~15%–27% das 723 reais, **sem** `train_panel_crops` no treino; manter o `Hybrid` apenas na inferência).

---

## 2. O que gerar e quanto gerar (Plano para um lote de 200 figuras)

Meta baseada na análise de erros da versão `+ Context` ([`exemplos_analise_erros/piores_por_tipo_lighton_ctx/`](../../exemplos_analise_erros/piores_por_tipo_lighton_ctx/README.md)) e na distribuição real do treino:

| Prioridade | Tipo de Gráfico (`figure_type`) | RMS atual no teste | Meta (de 200) | Single-panel | Multi-panel (`2–4` painéis) | O que enfatizar na geração |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 🔴 1 | **`stacked spectra chart`** (XRD, FTIR, Raman empilhados) | `2.02` | **35** | 18 | 17 | Curvas empilhadas com offset vertical, picos rotulados (`2θ`, `cm⁻¹`) e extração por **picos/extremos** (nunca grade fixa) |
| 🔴 1 | **`multi spectra chart`** (XPS, EL, pressão/tempo sobrepostos) | `5.20` | **35** | 17 | 18 | 2–4 curvas sobrepostas com legendas; incluir painéis `(a)-(d)` com picos deconvoluídos |
| 🔴 1 | **`spectra chart`** (espectro único por painel: XPS, FTIR, XRD) | `1.89` | **25** | 12 | 13 | Eixo X invertido em XPS (`Binding Energy`), picos nomeados + coordenadas exatas |
| 🟠 2 | **`multiple line chart`** (curvas ALD/ALE, escala log/linear) | `11.29` | **35** | 18 | 17 | 2–5 séries com marcadores distintos, notação científica (`1e-7`), janelas térmicas, barras de erro |
| 🟠 2 | **`multi-axis chart`** (duplo eixo Y: esquerda + direita) | `16.29` | **25** | 17 | 8 | Duas escalas Y bem distintas com cores/setas ligando cada curva ao seu eixo |
| 🟡 3 | **`contour heatmap` / `heatmap`** | `9.90` | **20** | 12 | 8 | Grade `(X, Y, valor)` com barra de cores legível (valores exatos ou faixas) |
| 🟡 3 | **`reaction energy profile diagram`** (DFT) | `8.46` | **15** | 10 | 5 | Patamares de energia (`Initial`, `Ads`, `TS`, `Final`) em `eV` ou `kJ/mol`, com 1–2 rotas |
| 🟢 4 | **`bar chart` / `scatter plot`** (reforço estrutural) | `>20` | **10** | 6 | 4 | Variedade de layouts, fontes, escalas e domínios (ALD + ALE, experimental + simulação) |
| — | **TOTAL** | — | **200** | **110 (55%)** | **90 (45%)** | — |

> **Dica de variação visual:** alterne fontes, tamanhos de imagem (`600×460` até `1100×520`), posições de legenda, presença/ausência de grade (`grid`), cores/marcadores, estilos de linha (`-`, `--`, `:`), escalas logarítmicas e rótulos `(a)`, `(b)`, `(c)` dentro ou acima dos painéis.

---

## 3. Formato exato do dataset (`train_with_context.jsonl`)

### Estrutura de pastas
```text
data/meu_sintetico/
├── images/
│   ├── synthetic__atomic_layer_deposition__experimental_usecase__9001__fig_1.jpg
│   └── ...
└── train_with_context.jsonl
```

### Schema JSONL (1 objeto JSON por linha)
```json
{
  "id": "synthetic__atomic_layer_deposition__experimental_usecase__9001__fig_1",
  "image": "images/synthetic__atomic_layer_deposition__experimental_usecase__9001__fig_1.jpg",
  "table": "| Coluna X (unid) | Coluna Y1 (unid) | Coluna Y2 (unid) |\n|---|---|---|\n| 100 | 0.50 | 210 |\n| 200 | 0.94 | 165 |",
  "context": "- Paper Title: ...\n- Domain: Atomic Layer Deposition\n- Figure Type: multi-axis chart\n- Figure Caption: Fig. 1. ...",
  "title": "...",
  "figure_type": "multi-axis chart",
  "subdomain": "Atomic Layer Deposition",
  "caption": "Fig. 1. ..."
}
```

### Regras obrigatórias de qualidade
1. **Multi-painel (`table`):** coloque **uma tabela Markdown por painel**, na ordem de leitura `(a), (b), (c), ...`, separadas estritamente por **uma linha em branco (`\n\n`)**.
2. **Sem símbolos de aproximação:** nunca use `~`, `≈` ou `approx` nas células numéricas (nosso `system_prompt` proíbe explicitamente).
3. **Sem progressões artificiais (dummy grid) em espectros:** em gráficos contínuos (XPS, XRD, FTIR, Raman), extraia os **picos físicos e pontos-chave reais**, não uma grade uniforme de 20 linhas cheias de zero.
4. **Valores da tabela = valores plotados:** se você gera a imagem via código (`matplotlib`), monte a tabela Markdown diretamente a partir dos arrays usados no plot.
5. **Contexto rico, mas SEM vazamento numérico:**
   - ❌ **Ruim (repetitivo / template robótico):**
     `Fig. 1. Multi-axis chart illustrating Growth Per Cycle and Resistivity versus Temperature in atomic layer deposition.`
   - ❌ **Ruim (vaza a resposta):**
     `Fig. 1. GPC is 0.62 at 150 °C, 0.85 at 175 °C, 0.94 at 200 °C...`
   - ✅ **Bom (realista, ajuda o modelo a entender eixos, materiais e painéis sem dar os valores):**
     `Fig. 1. Growth per cycle (left axis) and electrical resistivity (right axis) of PEALD TiN films deposited on SiO2 substrates as a function of substrate temperature, showing the ALD window between 200 and 250 °C.`
6. **Cabeçalhos com unidades:** inclua a unidade no cabeçalho exatamente como aparece no eixo (`Substrate Temperature (°C)`, `Binding Energy (eV)`, `Intensity (counts/s)`).
7. **Limite de tamanho:** mantenha cada `table` abaixo de `2500` caracteres (`max_table_chars: 2500`).

---

## 4. Exemplos Sintéticos Modelo (Padrão Ouro)

Os 2 exemplos abaixo já estão prontos em [`exemplos_sinteticos/train_with_context.jsonl`](./exemplos_sinteticos/train_with_context.jsonl) e servem de gabarito direto para a sua geração.

### Exemplo Sintético A — Single-Panel (`multi-axis chart`)

![Exemplo Sintético A - Multi-Axis Chart](./exemplos_sinteticos/images/synthetic__atomic_layer_deposition__experimental_usecase__9001__fig_1.jpg)

**Context (`context`):**
```text
- Paper Title: Thermal Atomic Layer Deposition of Conductive TiN Thin Films Using TDMAT and NH3 Plasma
- Domain: Atomic Layer Deposition
- Figure Type: multi-axis chart
- Figure Caption: Fig. 1. Growth per cycle (left axis) and electrical resistivity (right axis) of PEALD TiN films deposited on SiO2 substrates as a function of substrate temperature, showing the ALD window between 200 and 250 °C.
```

**Tabela Ground Truth (`table`):**

| Substrate Temperature (°C) | Growth Per Cycle (Å/cycle) | Electrical Resistivity (µΩ·cm) |
|---|---|---|
| 150 | 0.62 | 410 |
| 175 | 0.85 | 285 |
| 200 | 0.94 | 195 |
| 225 | 0.95 | 165 |
| 250 | 0.93 | 158 |
| 275 | 1.08 | 172 |
| 300 | 1.34 | 220 |

---

### Exemplo Sintético B — Multi-Panel (`spectra chart, multiple line chart`)

![Exemplo Sintético B - Multi-Panel XPS + Multiple Line](./exemplos_sinteticos/images/synthetic__atomic_layer_etching__experimental_usecase__9002__fig_2.jpg)

**Context (`context`):**
```text
- Paper Title: Selective Atomic Layer Etching of HfO2 Over Al2O3 Using BCl3 and Ar Plasma Pulses
- Domain: Atomic Layer Etching
- Figure Type: spectra chart, multiple line chart
- Figure Caption: Fig. 2. (a) High-resolution O 1s XPS spectrum of the HfO2 surface after ALE showing lattice Hf-O and surface hydroxyl components. (b) Etch per cycle (EPC) of HfO2 and Al2O3 films as a function of RF plasma power during the Ar sputter step.
```

**Tabela Ground Truth (`table` — 2 tabelas separadas por `\n\n`):**

Painel `(a)`:

| Peak Assignment | Binding Energy (eV) | Peak Intensity (counts/s) |
|---|---|---|
| Lattice O (Hf-O) | 530.2 | 4320 |
| Surface -OH | 532.1 | 1780 |

Painel `(b)`:

| RF Plasma Power (W) | HfO2 EPC (Å/cycle) | Al2O3 EPC (Å/cycle) |
|---|---|---|
| 50 | 0.25 | 0.18 |
| 100 | 0.52 | 0.35 |
| 150 | 0.78 | 0.49 |
| 200 | 0.84 | 0.55 |
| 250 | 0.86 | 0.57 |
| 300 | 0.88 | 0.59 |

---

## 5. Referências Reais do Dataset de Treino (por Tipo Prioritário)

Todos os exemplos abaixo foram extraídos exclusivamente do **split de treino** (`data/processed/train_with_context.jsonl`) para mostrar o estilo real das figuras e tabelas de cada categoria prioritária.

### 5.1 `spectra chart` (Multi-painel — 2 painéis XPS)
![Spectra Chart Multi-Panel](./exemplos_reais/01_spectra_chart_multipanel.jpg)

```text
- Paper Title: Atomic Layer Deposition of Gallium Oxide Films as Gate Dielectrics in AlGaN/GaN Metal-Oxide-Semiconductor High-Electron-Mobility Transistors
- Domain: Atomic Layer Deposition
- Figure Type: spectra chart
- Figure Caption: Fig. 4 a Ga 3d and b O 1 s XPS spectra of the $\mathrm{Ga}_{2}\mathrm{O}_{3}$ thin film
```

```markdown
| Binding Energy (eV) | Intensity (counts/s) |
|---|---|
| 14 | 0 |
| 16 | 0 |
| 18 | 0 |
| 20 | 4500 |
| 22 | 0 |
| 24 | 0 |
| 26 | 0 |

| Binding Energy (eV) | Intensity (counts/s) |
|---|---|
| 526 | 0 |
| 528 | 0 |
| 530 | 0 |
| 531 | 22000 |
| 534 | 0 |
| 536 | 0 |
```

---

### 5.2 `stacked spectra chart` (XRD empilhado com picos)
![Stacked Spectra Chart](./exemplos_reais/02_stacked_spectra_chart.jpg)

```text
- Paper Title: JACIS COMMUNICATIONS
- Domain: Atomic Layer Deposition
- Figure Type: stacked spectra chart
- Figure Caption: Figure 3. Gracing incidence X-ray diffractograms of a $\mathrm{Sb}_2\mathrm{Te}_3$ film deposited at $60^{\circ}\mathrm{C}$ and a GeTe film deposited at $90^{\circ}\mathrm{C}$.
```

```markdown
| 2θ | Intensity (au) GeTe | Intensity (au) Sb2Te3 |
|---|---|---|
| 20 | - | - |
| 27 | 021 peak | 009 peak |
| 28 | - | 015 peak |
| 30 | 202 peak | - |
| 38 | - | 1 0 10 peak |
| 43 | 024 peak | 110 peak |
| 45 | 220 peak | 0015 peak |
| 52 | Si peak | 205 peak |
| 63 | - | 1 0 19 peak |
```

---

### 5.3 `multi spectra chart` (Multi-painel — 4 painéis)
![Multi Spectra Chart Multi-Panel](./exemplos_reais/03_multi_spectra_chart_multipanel.jpg)

```text
- Paper Title: Reactor scale simulations of ALD and ALE: Ideal and non-ideal self-limited processes in a cylindrical and a 300 mm wafer cross-flow reactor
- Domain: Atomic Layer Deposition
- Figure Type: multi spectra chart
- Figure Caption: FIG. 9. Normalized pressure of precursors and ligand species at the downstream position of the tubular reactor: (a) Single dose, t_d = 0.2 s, beta_1 = 10^-2 and (b) Single dose, t_d = 0.4 s, beta_2 = 10^-3...
```

*(4 tabelas separadas por `\n\n` — 1 por painel `(a)`, `(b)`, `(c)`, `(d)`):*
```markdown
| Time (s) | Norm. pressure (p/p0) Ligand | Norm. pressure (p/p0) Precursor |
|---|---|---|
| 0.0 | 0.0 | 0.0 |
| 0.2 | 0.0 | 0.0 |
| 0.4 | 0.4 | 0.0 |
| 0.6 | 0.2 | 0.2 |
| 0.8 | 0.1 | 0.1 |
| 1.0 | 0.0 | 0.0 |
| 1.2 | 0.0 | 0.0 |

| Time (s) | Norm. pressure (p/p0) Precursor | Norm. pressure (p/p0) Ligand |
|---|---|---|
| 0.0 | 0.0 | 0.0 |
| 0.5 | 0.35 | 0.25 |
| 1.0 | 0.75 | 0.1 |
| 1.5 | 0.0 | 0.0 |
```
*(seguido pelos painéis `(c)` e `(d)` no mesmo padrão).*

---

### 5.4 `multi-axis chart` (Duplo eixo Y)
![Multi-Axis Chart](./exemplos_reais/04_multi_axis_chart.jpg)

```text
- Paper Title: Metal-organic atomic-layer deposition of titanium-silicon-nitride films
- Domain: Atomic Layer Deposition
- Figure Type: multi-axis chart
- Figure Caption: FIG. 1. Dependence of the Si content in the Ti-Si-N films and deposition thickness per cycle on the SiH4 partial pressure for the films grown on SiO2 at the substrate temperature of 180 °C...
```

```markdown
| Partial pressure of SiH₄ [Pa] | Si contents [at.%] | Film thickness per cycle [nm/cycle] |
|---|---|---|
| 0.1 | 17 | 0.25 |
| 1 | 15 | 0.23 |
| 10 | 18 | 0.21 |
| 100 | 19 | 0.19 |
```

---

### 5.5 `contour heatmap` (Mapa 2D com barra de cores)
![Contour Heatmap](./exemplos_reais/05_contour_heatmap.jpg)

```text
- Paper Title: Magneto-Optical and Muliferroic Properties of Transition-Metal (Fe, Co, or Ni)-Doped ZnO Layers Deposited by ALD
- Domain: Atomic Layer Deposition
- Figure Type: contour heatmap
- Figure Caption: Figure 3. Maps of the Kerr angle variations for (a) ZnO (oxygen deficient) and (b) ZnO / Fe ALD layers.
```

```markdown
| X (µm) | Y (µm) | θ_Kerr (mdeg) |
|---|---|---|
| 0–50 | 0–50 | 0–40 |
| 50–100 | 0–50 | 40–80 |
| 100–150 | 0–50 | 80–120 |
| 150–200 | 0–50 | 120–160 |
| 200–250 | 0–50 | 160–200 |
| 250–300 | 0–50 | 200–220 |
| 300–350 | 0–50 | 160–200 |
| 350–400 | 0–50 | 160–200 |
```

---

### 5.6 `reaction energy profile diagram` (Multi-painel — 2 painéis DFT)
![Reaction Energy Profile Multi-Panel](./exemplos_reais/06_reaction_energy_profile_multipanel.jpg)

```text
- Paper Title: Area-Selective Atomic Layer Deposition of In2O3:H Using a mu-Plasma Printer for Local Area Activation
- Domain: Atomic Layer Deposition
- Figure Type: reaction energy profile diagram
- Figure Caption: Figure 5. Energy profiles computed by DFT method (PBE-D3) for the chemisorption of InCp on (a) hydrogenated silicon (Si-H termination) and (b) on hydroxylated silicon oxide (Si-OH termination).
```

```markdown
| Reaction Step | Energy (eV) |
|---|---|
| Initial State | 0.00 |
| Transition State | 0.36 |
| Final State | 0.31 |

| Reaction Step | Energy (eV) |
|---|---|
| Initial State | 0.00 |
| Transition State | 0.28 |
| Final State | -0.30 |
```

---

### 5.7 `multiple line chart` (Multi-painel — 2 painéis)
![Multiple Line Chart Multi-Panel](./exemplos_reais/07_multiple_line_chart_multipanel.jpg)

```text
- Paper Title: Deposition of Copper by Plasma-Enhanced Atomic Layer Deposition Using a Novel N-Heterocyclic Carbene Precursor
- Domain: Atomic Layer Deposition
- Figure Type: multiple line chart
- Figure Caption: Figure 1. Thermogravimetric analyses and evaporation rates of 1 (black) and 2 (gray) run at 10 °C/min ramp rate...
```

```markdown
| temperature (°C) | mass loss (%) | material |
|---|---|---|
| 50 | 100 | 1 |
| 50 | 100 | 2 |
| 100 | 98 | 1 |
| 100 | 98 | 2 |
| 150 | 92 | 1 |
| 150 | 92 | 2 |
| 200 | 0 | 1 |
| 200 | 20 | 2 |

| temperature (1/K x10^3) | evaporation rate (nmol/min) | material |
|---|---|---|
| 2.25 | 1200 | 1 |
| 2.25 | 1100 | 2 |
| 2.3 | 1050 | 1 |
| 2.3 | 1030 | 2 |
| 2.35 | 1000 | 1 |
| 2.35 | 800 | 2 |
```

---

## 6. Como validar e rodar o treino com os novos sintéticos

### 6.1 Validar seu JSONL antes de treinar
Rode o validador incluso nesta pasta ([`validar_sintetico.py`](./validar_sintetico.py)):
```bash
.venv/bin/python docs/guia_dados_sinteticos/validar_sintetico.py \
  --jsonl data/meu_sintetico/train_with_context.jsonl
```
Ele verifica automaticamente:
- Existência e abertura de todas as imagens;
- Presença dos 4 campos de contexto (`Paper Title`, `Domain`, `Figure Type`, `Figure Caption`);
- Validade sintática das tabelas Markdown e tamanho (`<= 2500` chars);
- Ausência de símbolos proibidos (`~`, `approx`);
- Proporção de figuras multi-painel e distribuição por `figure_type`;
- Carregamento real via `SciImageTableDataset`.

### 6.2 Configurar e treinar
1. Copie [`template_config_treino.yaml`](./template_config_treino.yaml) para `configs/training/train_lightonocr_3_4b_context_meu_sintetico.yaml` e ajuste o caminho do seu JSONL e `output_dir`.
2. Rode treino + avaliação oficial (`Whole` + `Hybrid` + `Crop`), preferencialmente em **3 seeds (`42`, `123`, `2026`)**, seguindo o roteiro de [`scripts/slurm_train_lightonocr_context_ce_multiseed.sh`](../../scripts/slurm_train_lightonocr_context_ce_multiseed.sh):
```bash
python -u train.py \
  --config configs/training/train_lightonocr_3_4b_context_meu_sintetico.yaml \
  --seed 42
```
3. Compare sempre no modo **`Hybrid`** contra a nossa média de referência **`42.36 ± 0.34`** (e verifique se o `eval_loss` não divergiu após a época 1).

---

## 7. Prompt de geração e lote `synthetic_v2_500`

- **Prompt padrão (LLM):** [`PROMPT_GERACAO.md`](./PROMPT_GERACAO.md). Recebe a quantidade `{N}` e o layout exato dos painéis `{PANEL_SPEC}` e gera o `context` completo (título, domínio, tipo e legenda sem vazamento numérico).
- **Gerador procedural:** [`scripts/generate_synthetic_v2.py`](../../scripts/generate_synthetic_v2.py). Aplica as mesmas regras do prompt, com tabela e figura construídas a partir dos mesmos arrays.
- **Lote gerado:** `data/synthetic_v2_500/train_with_context.jsonl`, 500 figuras (seed `2026`, ids `10001–10500`):
  - 223 figuras multi-painel (44,6%), de 2 a 4 painéis, 30% delas com tipos mistos;
  - 347 ALD / 153 ALE; 450 experimental / 50 simulação (DFT e reator);
  - cotas da seção 2 multiplicadas por 2,5; 500 legendas únicas, sem números da tabela.

```bash
python scripts/generate_synthetic_v2.py --out data/synthetic_v2_500 --total 500 --seed 2026
```

Para treinar, use a **Opção B** do template (`extra_train_files`). A Opção A (`synthetic_sample_ratio`) prioriza as amostras multi-tabela e distorce a proporção de 45%.
