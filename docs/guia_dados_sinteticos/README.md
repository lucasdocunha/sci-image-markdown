# Guia de Dados Sintéticos

Como gerar sintéticos compatíveis com a melhor receita (`LightOnOCR-3-4B + Context`, `Hybrid`: **42,36 ± 0,34**).

| Arquivo | Para quê |
| :--- | :--- |
| [`PROMPT_GERACAO.md`](PROMPT_GERACAO.md) | Prompt para gerar com LLM (quantidade e layout de painéis fixos por chamada) |
| [`scripts/generate_synthetic_v3.py`](../../scripts/generate_synthetic_v3.py) | Gerador procedural com as mesmas regras (gerou `data/synthetic_v3_2000` e `data/synthetic_v3_5000`) |
| [`validar_sintetico.py`](validar_sintetico.py) | Valida o JSONL antes do treino |
| [`template_config_treino.yaml`](template_config_treino.yaml) | Config de treino base |
| [`exemplos_sinteticos/`](exemplos_sinteticos/) | 2 amostras padrão-ouro |
| [`exemplos_reais/`](exemplos_reais/) | Figuras reais do treino por tipo prioritário |
| [`AMOSTRAS.md`](AMOSTRAS.md) | 6 amostras do lote `synthetic_v3_2000` |

---

## 1. Por que os sintéticos anteriores pioraram

| Experimento | `Hybrid` (3 seeds) | Problema |
| :--- | :---: | :--- |
| **Só dados reais + Context** | **42,36 ± 0,34** | Referência (42,7% multi-painel) |
| + Synth270 | 40,89 ± 0,36 | Sem `context` e 100% painel único |
| + HybridBBox + Synth324 | 40,10 ± 0,57 | Recortes diluíram o multi-painel (16,3%), contexto repetitivo, overfitting após a época 1 |

**Regras:**
1. Sempre gerar `context` realista e variado, sem números da tabela na legenda.
2. Manter de 40% a 45% de figuras multi-painel.
3. Priorizar os tipos em que o modelo mais perde RMS.
4. Adicionar de 100 a 200 sintéticas ao treino (15% a 27% das 723 reais), sem recortes de painel; recorte só na inferência.

## 2. Cotas (lote de 200)

| Prioridade | `figure_type` | RMS no teste | Total | Painel único | Multi-painel | Ênfase |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | `stacked spectra chart` | 2,02 | 35 | 18 | 17 | XRD/FTIR/Raman com offset, picos rotulados |
| 1 | `multi spectra chart` | 5,20 | 35 | 17 | 18 | 2–4 curvas sobrepostas com legenda |
| 1 | `spectra chart` | 1,89 | 25 | 12 | 13 | XPS com eixo invertido, picos nomeados |
| 2 | `multiple line chart` | 11,29 | 35 | 18 | 17 | 2–5 séries, marcadores, escala log, barras de erro |
| 2 | `multi-axis chart` | 16,29 | 25 | 17 | 8 | Duas escalas Y distintas |
| 3 | `contour heatmap` | 9,90 | 20 | 12 | 8 | Grade `(X, Y, valor)` com barra de cores |
| 3 | `reaction energy profile diagram` | 8,46 | 15 | 10 | 5 | Patamares DFT em eV ou kJ/mol, 1–2 rotas |
| 4 | `bar chart` / `scatter plot` | >20 | 10 | 6 | 4 | Variedade estrutural |
| | **Total** | | **200** | **110** | **90 (45%)** | |

Varie o estilo visual: tamanho (600×460 a 1100×520), fontes, legenda, grade, cores, marcadores, estilos de linha, escala log, posição dos rótulos `(a)`, `(b)`.

## 3. Formato

```text
data/meu_sintetico/
├── images/<id>.jpg
└── train_with_context.jsonl
```

Uma linha JSON por figura:

```json
{
  "id": "synthetic__atomic_layer_deposition__experimental_usecase__9001__fig_1",
  "image": "images/synthetic__atomic_layer_deposition__experimental_usecase__9001__fig_1.jpg",
  "table": "| Substrate Temperature (°C) | Growth Per Cycle (Å/cycle) |\n|---|---|\n| 150 | 0.62 |",
  "context": "- Paper Title: ...\n- Domain: Atomic Layer Deposition\n- Figure Type: multi-axis chart\n- Figure Caption: Fig. 1. ...",
  "title": "...",
  "figure_type": "multi-axis chart",
  "subdomain": "Atomic Layer Deposition",
  "caption": "Fig. 1. ..."
}
```

**Regras da tabela e do contexto:**
1. Multi-painel: uma tabela por painel, na ordem `(a), (b), ...`, separadas por uma linha em branco (`\n\n`).
2. Sem `~`, `≈` ou `approx` e sem anotações como `(Peak)` nas células.
3. Espectros: picos e extremos físicos, nunca uma grade uniforme cheia de zeros.
4. Tabela = valores plotados (gere a figura a partir dos mesmos arrays).
5. Cabeçalhos com a unidade do eixo, por exemplo `Binding Energy (eV)`.
6. Tabela com no máximo 2500 caracteres.
7. Legenda realista, sem números da tabela:
   - ❌ `Multi-axis chart illustrating Growth Per Cycle and Resistivity versus Temperature.` (template robótico)
   - ❌ `GPC is 0.62 at 150 °C, 0.85 at 175 °C...` (vaza a resposta)
   - ✅ `Growth per cycle (left axis) and electrical resistivity (right axis) of PEALD TiN films on SiO2 as a function of substrate temperature, showing the ALD window.`

## 4. Exemplos padrão-ouro

Prontos em [`exemplos_sinteticos/train_with_context.jsonl`](exemplos_sinteticos/train_with_context.jsonl).

**A. Painel único (`multi-axis chart`)**

![Exemplo A](exemplos_sinteticos/images/synthetic__atomic_layer_deposition__experimental_usecase__9001__fig_1.jpg)

| Substrate Temperature (°C) | Growth Per Cycle (Å/cycle) | Electrical Resistivity (µΩ·cm) |
|---|---|---|
| 150 | 0.62 | 410 |
| 175 | 0.85 | 285 |
| 200 | 0.94 | 195 |
| 225 | 0.95 | 165 |
| 250 | 0.93 | 158 |
| 275 | 1.08 | 172 |
| 300 | 1.34 | 220 |

**B. Multi-painel (`spectra chart, multiple line chart`)**

![Exemplo B](exemplos_sinteticos/images/synthetic__atomic_layer_etching__experimental_usecase__9002__fig_2.jpg)

Painel (a):

| Peak Assignment | Binding Energy (eV) | Peak Intensity (counts/s) |
|---|---|---|
| Lattice O (Hf-O) | 530.2 | 4320 |
| Surface -OH | 532.1 | 1780 |

Painel (b):

| RF Plasma Power (W) | HfO2 EPC (Å/cycle) | Al2O3 EPC (Å/cycle) |
|---|---|---|
| 50 | 0.25 | 0.18 |
| 100 | 0.52 | 0.35 |
| 150 | 0.78 | 0.49 |
| 200 | 0.84 | 0.55 |
| 250 | 0.86 | 0.57 |
| 300 | 0.88 | 0.59 |

## 5. Referências reais do treino

Figuras reais por tipo prioritário, extraídas de `data/processed/train_with_context.jsonl`. Úteis como `{EXEMPLOS}` no prompt e como referência de estilo.

| Tipo | Figura |
| :--- | :--- |
| `spectra chart` (2 painéis XPS) | [01](exemplos_reais/01_spectra_chart_multipanel.jpg) |
| `stacked spectra chart` (XRD) | [02](exemplos_reais/02_stacked_spectra_chart.jpg) |
| `multi spectra chart` (4 painéis) | [03](exemplos_reais/03_multi_spectra_chart_multipanel.jpg) |
| `multi-axis chart` | [04](exemplos_reais/04_multi_axis_chart.jpg) |
| `contour heatmap` | [05](exemplos_reais/05_contour_heatmap.jpg) |
| `reaction energy profile diagram` (2 painéis) | [06](exemplos_reais/06_reaction_energy_profile_multipanel.jpg) |
| `multiple line chart` (2 painéis) | [07](exemplos_reais/07_multiple_line_chart_multipanel.jpg) |

Vários gabaritos reais têm problemas (grade fictícia com zeros, `~`, texto nas células). Não os copie como padrão de tabela: siga as regras da seção 3.

## 6. Gerar

**Com LLM:** use o [`PROMPT_GERACAO.md`](PROMPT_GERACAO.md), uma chamada por layout, com `{N}` entre 3 e 5.

**Procedural:**

```bash
python scripts/generate_synthetic_v3.py --out data/synthetic_v3_5000 --total 5000 --seed 2026 --id-start 30001
```

Lote atual, `data/synthetic_v3_5000` (ids `30001` a `35000`, gerado em cerca de 16 min):
- 5000 figuras, das quais 2250 multi-painel (45%);
- 3515 ALD e 1485 ALE; 4438 experimentais e 562 de simulação;
- cotas da seção 2 multiplicadas por 25;
- 5000 títulos e 5000 legendas únicos, sem números da tabela na legenda;
- mesmas regras de coerência física do lote de 2000.

Para chegar a 5000 o gerador ganhou duas mudanças: o planejador de layouts respeita o limite de painéis iguais também nos painéis companheiros (antes podia pedir, por exemplo, 3 "multi spectra chart" numa figura de simulação, que não tem como gerar), e há mais modelos de título, porque com 5000 figuras os títulos únicos de ALE se esgotavam.

5000 sintéticas é bem mais que as 100 a 200 recomendadas na seção 2 para as 723 reais. Use o lote como reservatório e sorteie um subconjunto para cada experimento, mantendo os 45% de multi-painel.

Lote anterior, `data/synthetic_v3_2000` (ids `20001` a `22000`, gerado em cerca de 5 min):
- 2000 figuras, das quais 900 multi-painel (45%);
- 1373 ALD e 627 ALE; 1762 experimentais e 238 de simulação;
- cotas da seção 2 multiplicadas por 10;
- 2000 títulos e 2000 legendas únicos, sem números da tabela na legenda;
- picos, espécies, propriedades e unidades coerentes com o material e o processo (seção "Physical consistency" do prompt).

Exemplos com figura, contexto e tabela: [`AMOSTRAS.md`](AMOSTRAS.md).

## 7. Validar e treinar

```bash
python docs/guia_dados_sinteticos/validar_sintetico.py --jsonl data/synthetic_v3_5000/train_with_context.jsonl
```

1. Copie o `template_config_treino.yaml` para `configs/training/` e ajuste os caminhos.
2. Use `extra_train_files` (Opção B do template). A amostragem por `synthetic_sample_ratio` prioriza as figuras multi-tabela e distorce a proporção de 45%.
3. Treine em 3 seeds (`42`, `123`, `2026`) e compare no `Hybrid` com **42,36 ± 0,34**.
4. Acompanhe o `eval_loss` por época; se subir depois da época 1, teste 2 épocas.
