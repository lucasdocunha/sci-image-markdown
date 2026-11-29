# 🔬 sci-image-markdown

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Model](https://img.shields.io/badge/Model-Qwen2.5--VL--3B-blueviolet.svg?logo=huggingface&logoColor=white)](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)
[![PEFT](https://img.shields.io/badge/Fine--Tuning-4--bit%20QLoRA%20(NF4)-success.svg)](https://github.com/huggingface/peft)
[![Benchmark](https://img.shields.io/badge/Benchmark-ICDAR%202026%20Task%202-orange.svg)](https://arxiv.org/abs/2607.26848)
[![Tests](https://img.shields.io/badge/Tests-60%2F60%20Passing-brightgreen.svg)]()
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Framework de Pesquisa e Engenharia para Extração de Tabelas Numéricas a partir de Figuras Científicas em Markdown Estruturado.**  
*Avaliado no benchmark oficial ICDAR 2026 / Sci-ImageMiner (Task 2: Scientific Figure to Data Table Extraction).*

[📘 Detalhamento Técnico Completo](docs/detalhamento.md) • [📊 Resultados de Benchmark](docs/BENCHMARK_RESULTS.md) • [📓 Caderno Interativo (Jupyter)](detalhamento.ipynb) • [🌐 Modelo de Domínio](docs/CONTEXT.md)

</div>

---

## 📌 Sumário
- [1. Visão Geral e Contexto de Domínio](#1-visão-geral-e-contexto-de-domínio)
- [2. Arquitetura Multimodal (Qwen2.5-VL)](#2-arquitetura-multimodal-qwen25-vl)
- [3. Fundamentação Matemática: LoRA e QLoRA](#3-fundamentação-matemática-lora-e-qlora)
- [4. Mecânica da Função de Perda (Loss) & Otimização de VRAM](#4-mecânica-da-função-de-perda-loss--otimização-de-vram)
- [5. Censo Oficial do Dataset Científico (1.200 Figuras)](#5-censo-oficial-do-dataset-científico-1200-figuras)
- [6. Dicionário de Hiperparâmetros Chave](#6-dicionário-de-hiperparâmetros-chave)
- [7. Métricas de Avaliação Científica de Tabelas](#7-métricas-de-avaliação-científica-de-tabelas)
- [8. Resultados de Benchmark & Comparação com SOTA](#8-resultados-de-benchmark--comparação-com-sota)
- [9. Guia de Início Rápido](#9-guia-de-início-rápido)
- [10. Estrutura de Diretórios](#10-estrutura-de-diretórios)
- [11. Testes Automatizados](#11-testes-automatizados)
- [12. Contribuições Recentes (branch `synthetic_dataset`)](#12-contribuições-recentes-branch-synthetic_dataset)

---

## 1. Visão Geral e Contexto de Domínio

Em artigos científicos de Ciência dos Materiais e Engenharia de Semicondutores, os dados experimentais não estão armazenados em arquivos brutos, mas incorporados visualmente em **figuras gráficas densas**:
- **ALD (Atomic Layer Deposition):** Curvas de saturação de precursores químicos e janelas térmicas de crescimento atômico ($\text{Å/ciclo}$).
- **ALE (Atomic Layer Etching):** Cinética de corrosão atômica de filmes finos metálicos (ex.: Tungstênio $\text{W}$, $\text{HfO}_2$, $\text{Al}_2\text{O}_3$).
- **Espectroscopias Ópticas e Químicas:** Elipsometria espectroscópica, espectros de absorção FTIR ($\text{cm}^{-1}$) e XPS.

O objetivo do framework **`sci-image-markdown`** é alimentar um modelo de visão e linguagem (**VLM**) exclusivamente com a imagem da figura científica e instruí-lo a gerar a tabela numérica subjacente em formato **GitHub-Flavored Markdown estruturado**.

---

## 2. Arquitetura Multimodal (Qwen2.5-VL)

O projeto é centralizado no modelo de fronteira **`Qwen/Qwen2.5-VL-3B-Instruct`**:

```
       [ Imagem Científica ]                         [ Prompt de Instrução ]
                 │                                            │
                 ▼                                            ▼
     ┌───────────────────────┐                    ┌───────────────────────┐
     │  Vision Encoder (ViT) │                    │   Tokenizer BPE       │
     │  - Resolução Dinâmica │                    │   (Vocab: 152.064)    │
     │  - 2D-RoPE Posicional │                    └───────────┬───────────┘
     └───────────┬───────────┘                                │
                 ▼                                            │
     ┌───────────────────────┐                                │
     │ Spatial Merge / MLP   │                                │
     │ (Compressão 2x2 -> 1) │                                │
     └───────────┬───────────┘                                │
                 │                                            │
                 └──────────────► [ Concatenação ] ◄──────────┘
                                         │
                                         ▼
                         ┌───────────────────────────────┐
                         │      LLM Causal Backbone      │
                         │    - SwiGLU / RMSNorm         │
                         │    - Grouped Query Attention  │
                         │    - Adaptadores LoRA (q, v)  │
                         │    - Pesos Base em 4-bit NF4  │
                         └───────────────┬───────────────┘
                                         │
                                         ▼
                         ┌───────────────────────────────┐
                         │   Loss Causal / lm_head       │
                         │   - Fatiamento de Memória     │
                         │   - Cross-Entropy Mascarada   │
                         └───────────────┬───────────────┘
                                         │
                                         ▼
                            [ Tabela Markdown Gerada ]
```

### Inovações Multimodais Relevantes:
1. **ViT com Resolução Dinâmica (estilo NaViT):** Ao contrário de arquiteturas legadas que redimensionam forçadamente imagens para grades quadradas fixas (ex.: $336 \times 336$) distorcendo as escalas dos eixos, o Qwen2.5-VL fatia a imagem em patches adaptativos preservando a proporção (*aspect ratio*) nativa.
2. **2D-RoPE (Rotary Position Embeddings):** Codifica posições bidimensionais $(x, y)$, permitindo que o modelo ancore coordenadas físicas de pontos de dispersão aos valores numéricos dos eixos.
3. **Vocabulário BPE Expandido (152.064 tokens):** Representação otimizada para delimitadores de Markdown (`|`, `-`), expoentes, notações de potência ($10^{-3}$) e unidades químicas/físicas ($\text{Å}$, $\mu\Omega\cdot\text{cm}$, $\text{cm}^{-1}$).

---

## 3. Fundamentação Matemática: LoRA e QLoRA

### 3.1 Orçamento de Memória: Full Fine-Tuning vs. QLoRA
Para ajustar um modelo de 3 Bilhões de parâmetros por *Full Fine-Tuning*, o custo de memória por parâmetro é de **16 a 18 bytes** (pesos FP16 + gradientes FP16 + estados AdamW FP32 + cópia mestre):
$$\text{Memória} \approx 3 \times 10^9 \times 16 \text{ bytes} \approx 48 \text{ GB}$$
Isso inviabiliza o treino em GPUs comerciais de 8 GB a 16 GB.

### 3.2 Formulação do LoRA
O LoRA congela a matriz de pesos pré-treinada $W_0 \in \mathbb{R}^{d \times k}$ e injeta duas matrizes de posto reduzido $r \ll \min(d, k)$:
$$W = W_0 + \Delta W = W_0 + \frac{\alpha}{r} \cdot B \cdot A$$
- $A \in \mathbb{R}^{r \times k} \sim \mathcal{N}(0, \sigma^2)$
- $B \in \mathbb{R}^{d \times r} = 0 \implies \Delta W = 0 \text{ no início do treinamento.}$
- Rank $r=16$, Alpha $\alpha=32$ ($\text{scaling} = \alpha/r = 2.0$).
- Projeções adaptadas: `["q_proj", "v_proj"]`.

### 3.3 QLoRA (4-bit NormalFloat & Paged AdamW)
1. **NF4 (NormalFloat 4-bit):** Quantização teórica ótima com quantis de áreas equivalentes sob uma distribuição normal $\mathcal{N}(0, \sigma^2)$.
2. **Double Quantization (DQ):** Quantiza as próprias constantes de escala de FP32 para 8 bits, economizando $0.37 \text{ bits/parâmetro}$.
3. **Paged AdamW (8-bit):** Migração dinâmica de estados do otimizador para RAM via CUDA Paging durante picos transitórios de memória, eliminando erros de *CUDA Out-Of-Memory*.
4. **Pegada de Memória:** O modelo roda com **menos de 7 GB de VRAM**, viabilizando treinamento e inferência em GPUs como RTX 3060, RTX 4060 ou T4.

---

## 4. Mecânica da Função de Perda (Loss) & Otimização de VRAM

### 4.1 Cross-Entropy Mascarada Autoregressiva
Dada a sequência multimodal $X = (x_1, \dots, x_M, x_{M+1}, \dots, x_N)$, onde $x_1 \dots x_M$ correspondem aos tokens de imagem e instrução, e $x_{M+1} \dots x_N$ aos tokens da tabela alvo:
$$\mathcal{L} = - \frac{1}{|T|} \sum_{t \in T} \log P(x_t \mid x_{<t})$$
- **Máscara de Contexto (`label = -100`):** Posições de imagem e prompt recebem o valor $-100$, sendo ignoradas nativamente pelo PyTorch (`ignore_index=-100`).
- **Shift Temporal:** Alinhamento dos logits previstos em $t$ com os rótulos alvos em $t+1$.

### 4.2 Otimização Crítica: Fatiamento de Vocabulário na `lm_head`
No Qwen2.5-VL, a camada linear de saída `lm_head` projeta o estado oculto ($D=2048$) para o vocabulário ($V=152.064$):
- **Alocação Padrão Ingênua (2048 tokens):**
  $$1 \times 2048 \times 152.064 \times 4 \text{ bytes (FP32)} \approx \mathbf{1.246 \text{ GB de VRAM}}$$
- **Nossa Implementação com Fatiamento (`_memory_efficient_qwen2_vl_forward`):**
  Filtramos os estados ocultos **antes** da camada `lm_head`, projetando estritamente os tokens onde `label != -100` (tipicamente ~180 tokens de tabela):
  $$1 \times 180 \times 152.064 \times 4 \text{ bytes (FP32)} \approx \mathbf{0.109 \text{ GB de VRAM}} \quad \implies \mathbf{91.2\% \text{ de Economia!}}$$

---

## 5. Censo Oficial do Dataset Científico (1.200 Figuras)

O dataset do benchmark oficial **Sci-ImageMiner (ICDAR 2026 Task 2)** foi baixado na íntegra e limpo para descartar metadados irrelevantes herdados de classificação (`classification`, `subdomain`, `caption`, `figure_number`):

| Split Oficial | Arquivo Local | Figuras com Tabela Numérica (Task 2) | Proporção |
| :--- | :--- | :---: | :---: |
| **Treino** | `data/processed/train.jsonl` | **723** | 60.25% |
| **Validação** | `data/processed/val.jsonl` | **104** | 8.67% |
| **Teste** | `data/processed/test.jsonl` | **373** | 31.08% |
| **Total Geral** | — | **1.200 figuras reais** | **100.0%** |

Cada linha é estritamente formatada no esquema canônico enxuto:
```json
{
  "id": "sci_imageminer__atomic_layer_deposition__experimental_usecase__12__fig_10",
  "image": "images/sci_imageminer__atomic_layer_deposition__experimental_usecase__12__fig_10.jpg",
  "table": "| AB Cycles | Tungsten Film Thickness (Å) |\n|---|---|\n| 0 | 0 |\n| 10 | 25 |\n| 20 | 50 |\n| 30 | 75 |\n| 40 | 100 |\n| 50 | 125 |\n| 60 | 150 |\n| 70 | 175 |\n| 80 | 200 |"
}
```

### Dataset sintético por dificuldade

Para criar dados de treino reproduzíveis sem baixar o benchmark, use o gerador:

```bash
python generate_synthetic_dataset.py --output-dir data/synthetic --num-samples 90 --difficulty all
```

Ele grava `train.jsonl`, `val.jsonl`, `test.jsonl` e `images/` no mesmo esquema
canônico, em JPEG e nas proporções oficiais 723/104/373. O catálogo contém 25
famílias coerentes com ALD/ALE, incluindo barras, dispersão, saturação, QCM,
espectros, eixos duplos, insetos e múltiplos painéis. O modo `all` aproxima a
distribuição de complexidade dos dados processados (45% `easy`, 40% `medium` e
15% `hard`), percorre as famílias antes de repeti-las e rejeita tabelas
duplicadas. Para gerar somente um nível, use `--difficulty hard`. O gerador não
substitui um diretório não vazio sem `--overwrite`.

### Dataset sintético de duas figuras (compostas)

O script `mix_single_graphics.py` cria figuras compostas **com duas tabelas**,
pareando registros de figura única: as imagens são compostas lado a lado
(horizontal), empilhadas (vertical) ou no modo misto, com espaçamento branco e
sem distorcer os pixels originais, e as tabelas Markdown dos dois painéis são
concatenadas com uma linha em branco (conteúdo preservado byte a byte):

```bash
python mix_single_graphics.py \
    --input-file data/processed/train.jsonl \
    --output-dir data/synthetic_two_graphics \
    --num-samples 1200 --layout random --pairing random --seed 42
```

Opções principais: `--layout random|horizontal|vertical`, `--alignment
pad|scale` (padding branco preservando pixels ou escala para dimensões iguais),
`--spacing` (gap entre painéis), `--pairing random|same-paper|different-paper`
e `--image-dir/-I` para apontar onde estão as imagens de origem (descobertas
automaticamente relativas ao JSONL de entrada quando omitido). O diretório de
saída recebe `images/`, um `<split>.jsonl` com o mesmo nome do split de entrada
(ex.: `train.jsonl`) e `manifest.json`; diretórios não vazios são rejeitados sem
`--overwrite`. Exemplos reais gerados estão versionados em
`examples/synthetic_samples/`.

O treino com esse dataset usa `configs/training/train_qwen2_5_vl_3b_two_graphics.yaml`
(3 épocas, QLoRA, `max_table_chars: 2000` para acomodar duas tabelas) e o job
`run_train_two_graphics.sh`, que também cria automaticamente o link de
`data/synthetic_two_graphics` a partir de `/media/ssd2` quando disponível.

### Degradação do dataset original

O script `augment_images.py` usa Albumentations para criar cópias degradadas
das figuras reais de `data/processed`, preservando suas tabelas Markdown:

```bash
pip install -e .
python augment_images.py --variants 3 --output-dir data/augmented
```

Todas as imagens dos splits `train`, `val` e `test` são processadas por padrão,
sem seleção por dificuldade. Para processar somente o treino:

```bash
python augment_images.py --split train --variants 5 --severity mild
```

As transformações, aplicadas em sequência em cada cópia, incluem rotação de até
±10° com expansão da imagem e borda branca para preservar eixos e legendas,
esticamento independente dos eixos (proporção distorcida), conversão para
escala de cinza (só em severidades moderada e forte), deslocamentos de
matiz/saturação/valor (HSV), gamma, variações de brilho/contraste, sombra,
foto da página em ângulo (perspectiva), e pelo menos uma degradação local
escolhida entre desfoque gaussiano, ruído gaussiano, ruído de sensor camera
(ISO) e perda de resolução, fechando com artefatos JPEG e realce excessivo
(sharpen) nas severidades suficientes. Cada cópia é salva em PNG. Ajuste com
`--rotation-limit`, `--severity mild|moderate|strong|salt_pepper` e `--seed`.
Degradações fortes podem prejudicar a leitura; inspecione algumas cópias antes
de treinar. O nível `salt_pepper` é o mais leve: mantém apenas sal-e-pimenta
(1–3%), desfoque mínimo (3×3), variação de brilho (±10%) e de saturação (±15),
com todos os outros estágios neutralizados.

Toda a lógica de degradação fica em `src/data/augment_images_online.py`
(tabela de severidades + construção do pipeline) e é **compartilhada** entre a
geração offline e a augmentação on-the-fly do treino — não há parâmetros
duplicados entre os dois caminhos.

O padrão `--split all` processa cada split separadamente, sem redistribuir
imagens entre treino, validação e teste. O diretório de saída
contém apenas as novas imagens em `images/`, com nomes derivados do arquivo
original (ex.: `<figura_original>__aug_001.png`) e os respectivos arquivos
JSONL no esquema `id/image/table`, além de um `manifest.json` com a origem, a
seleção, a versão da biblioteca, os parâmetros, a semente e a lista de
transformações efetivamente aplicadas em cada cópia. O script rejeita
registros sintéticos ou já aumentados, diretórios de saída não vazios e qualquer
sobreposição entre origem e saída. Os arquivos originais permanecem intactos.
Para repetir uma execução, escolha outro diretório de saída; com a mesma semente,
entradas e ambiente, as cópias são reproduzíveis.

### Augmentação on-the-fly (sem pré-geração)

Em vez de materializar cópias em disco, o treino pode degradar a imagem **dentro
do `Dataset.__getitem__`**: a cada acesso sorteia-se um conjunto novo de
parâmetros, então a mesma figura é degradada de forma diferente em cada época.
Um gate probabilístico por acesso decide se aquele exemplo é degradado ou limpo
(`augment_probability`) — por exemplo, `0.20` degrada ~20% dos acessos e mantém
80% limpos. Validação e teste nunca são degradados (`augment=False`).

```yaml
# configs/training/train_qwen2_5_vl_3b_onfly.yaml (dose leve)
data:
  augment:
    enabled: true
    rotation_limit: 10.0
    severity: salt_pepper   # mild | moderate | strong | salt_pepper
    augment_probability: 0.20
```

O config `train_qwen2_5_vl_3b_onfly_equiv.yaml` implementa a equivalência ao
run offline com cópias (12 épocas × gate 0.75 = mesma exposição degradada por
figura, ~1.085 steps), permitindo comparar as duas implementações de igual para
igual. Jobs prontos para o cluster:

```bash
sbatch run_train_baseline.sh          # controle limpo (configs/default.yaml)
sbatch run_train_onfly.sh             # degradação on-the-fly (salt_pepper/0.20)
sbatch run_train_onfly_equiv.sh       # equivalência ao offline (12 ep, gate 0.75)
```

### Diagnóstico por transformação

O modo `--diagnostic` gera, para o split selecionado (idealmente `--split
test`), um conjunto isolado por transformação, em que cada cópia recebe uma
única transformação (ou nenhuma, no `baseline`), aplicada sempre com as
intensidades da severidade escolhida. O menu foi podado de 34 para **14
conjuntos** após a primeira rodada de medições — permanecem apenas as
degradações destrutivas ou de piso que ainda trazem informação:
`baseline`, `rotate`, `stretch`, `perspective`, `shadow`, `sharpen`, `jpeg`,
`motion_blur`, `median_blur`, `pixelate`, `ringing_overshoot`, `zoom_blur`,
`skew` e `rain` (piso de calibração):

```bash
python augment_images.py --diagnostic --split test --severity strong \
  --output-dir data/diagnostic
```

Cada conjunto fica em `<output-dir>/<transformação>/` com imagens, JSONLs e
manifest próprio. A avaliação em lote é orquestrada pelo SLURM, com retomada
automática (conjuntos cujo `report.json` já existe são pulados) e limite de
24 h por job:

```bash
sbatch run_diag_eval.sh <ADAPTER_PATH> data/diagnostic
python rank_diag.py        # ranking consolidado por icdar_score (delta vs baseline)
```

O `run_diag_eval.sh` escreve `outputs/eval_results/diag_<set>/report.json` e
`predictions.jsonl` por conjunto, e imprime ao final a tabela de sensibilidade
(`icdar`, `valid`, `recall`, `rmse`, `delta_pp`).


Para treinar com originais e cópias, crie um arquivo de treino combinado separado
(os caminhos absolutos dos originais permitem carregar as duas origens):

```bash
python scripts/build_train_combined.py --overwrite
sbatch run_train_augmented.sh
```

O builder grava `data/augmented/train_combined.jsonl` (cópias com caminho
relativo + originais com caminho absoluto); use-o em `data.train_file`, mantendo
`data.val_file` e `data.test_file` apontando para os splits originais
(`configs/training/train_qwen2_5_vl_3b_aug.yaml`).

---

## 6. Dicionário de Hiperparâmetros Chave

| Parâmetro | Valor Padrão | Explicação Técnica |
| :--- | :---: | :--- |
| `name_or_path` | `Qwen/Qwen2.5-VL-3B-Instruct` | VLM base pré-treinado nativamente multimodal. |
| `load_in_4bit` | `true` | Quantização de pesos base congelados em 4-bit NormalFloat (NF4). |
| `r` / `lora_alpha` | `16` / `32` | Posto e fator multiplicativo de escala do adaptador LoRA ($\text{scale} = 2.0$). |
| `target_modules` | `["q_proj", "v_proj"]` | Módulos de atenção que recebem matrizes LoRA acopladas. |
| `learning_rate` | `2.0e-4` | Taxa de aprendizado inicial com decaimento cossenoidal (`cosine`). |
| `per_device_train_batch_size` | `1` | Mini-batch unitário para acomodar resoluções dinâmicas sem padding redundante. |
| `gradient_accumulation_steps`| `8` | Acumula gradientes em 8 iterações (batch size efetivo = 8). |
| `gradient_checkpointing` | `true` | Recalcula ativações no backward pass (economiza ~60% de memória de ativação). |
| `optim` | `paged_adamw_8bit` | Otimizador AdamW quantizado com paginação de memória para CPU. |
| `temperature` | `0.0` | Decodificação determinística gulosa (*greedy search*), eliminando alucinações. |

---

## 7. Métricas de Avaliação Científica de Tabelas

A biblioteca em [`src/metrics/`](src/metrics/) avalia a extração em duas frentes complementares:

### 1. Integridade Estrutural e Sintática
- **Taxa de Tabelas Válidas (VTR):** Mede se a saída gerada possui delimitadores válidos (`|`, `-`), cabeçalhos e linhas que podem ser parseadas em um `pandas.DataFrame`.
- **Similaridade de Edição Normalizada (TEDS / Edit Sim):** Distância de Levenshtein normalizada:
  $$\text{Edit Sim} = 1 - \frac{\text{Levenshtein}(S_{\text{pred}}, S_{\text{true}})}{\max(|S_{\text{pred}}|, |S_{\text{true}}|)}$$

### 2. Fidelidade Numérica por Casamento Bipartido
Os números extraídos da tabela predita e da tabela real são submetidos a um casamento bipartido guloso com tolerância relativa máxima de **$5\%$** ($\text{rel\_tol} = 0.05$):
$$\text{Match se: } \text{RNE}(p, t) = \frac{|p - t|}{\max(|t|, 10^{-7})} \le 0.05$$
- **Cell Precision:** $TP / |\text{Pred}|$
- **Cell Recall:** $TP / |\text{Target}|$
- **Cell F1:** $2 \cdot \frac{P \cdot R}{P + R}$
- **Cell RMSE:** Raiz do erro quadrático médio dos pontos casados: $\sqrt{\frac{1}{K}\sum_{i=1}^K (p_i - t_i)^2}$
- **Cell RNE Médio:** Desvio relativo percentual médio dos pontos casados.

---

## 8. Resultados de Benchmark & Comparação com SOTA

Avaliação executada sobre as **373 figuras de teste independentes** do benchmark ICDAR 2026 Task 2:

| Posição / Modelo | Parâmetros | VTR (Tabelas Válidas) | Cell Recall ($\le 5\%$ tol.) | Cell RMSE | Score Final ICDAR | Requisito de Hardware |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 **TeleOCR-VL** | Multi-VLM | ~99.0% | ~49.5% | ~1.05 | **41.81** | Cluster Multi-GPU |
| 🥈 **VLMinators** | ~7B | ~98.8% | ~46.8% | ~1.15 | **40.80** | 16-24 GB VRAM |
| 🚀 **sci-image-markdown (Ours)** | **~3B** | **`99.73%`** | **`48.22%`** | **`1.0308`** | **`40.50`** 🎯 | **< 7 GB VRAM (GPU única)** |
| 🥉 **Ricoh_SRCB** | ~7B-14B | ~98.0% | ~44.1% | ~1.30 | **38.67** | Multi-GPU |
| 📌 **Baseline Oficial ICDAR** | ~8B | ~92.5% | ~40.2% | ~1.85 | **35.97** | ~16 GB VRAM |
| ⚠️ **Modelo Base (Zero-Shot)** | ~3B | 88.74% | 35.78% | 2.6635 | **31.08** | < 8 GB VRAM |

👉 Consulte o relatório completo com análise qualitativa e detalhes dos competidores em [`docs/BENCHMARK_RESULTS.md`](docs/BENCHMARK_RESULTS.md).

---

## 9. Guia de Início Rápido

> **⚠️ Compatibilidade CUDA do venv (cluster sicret2):** o driver do nó aceita até CUDA 12.2 — um
> torch compilado para CUDA 13 (`+cu130`) **não inicializa a GPU** e o treino cai **silenciosamente
> na CPU** (barra `0/1086`, `pcpu ~100%`, sem erro). Após criar o venv, instale sempre um wheel
> ≤ CUDA 12.6 e o pacote `kernels` requerido pelo bitsandbytes:
>
> ```bash
> .venv/bin/pip install "torch==2.14.1+cu126" --index-url https://download.pytorch.org/whl/cu126
> .venv/bin/pip install "kernels>=0.11.1"
> .venv/bin/python -c "import torch; print(torch.cuda.is_available())"   # DEVE imprimir True
> ```
>
> Desconfie do treino se a barra do tqdm ficar >10 min no primeiro passo — cheque
> `nvidia-smi` (ou `ls /proc/<PID>/fd | grep nvidia`) antes de esperar horas.

### 1. Instalação

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
pip install matplotlib
```

### 2. Download do Dataset Completo (1.200 Imagens)

```bash
.venv/bin/python prepare_data.py --download-hf --raw-dir data/raw --processed-dir data/processed --num-workers 16
```

### 3. Treinamento QLoRA

```bash
# Execução direta interativa:
.venv/bin/python train.py --config configs/default.yaml

# No cluster (SLURM): cada experimento tem seu job dedicado
sbatch run_train_baseline.sh        # controle limpo
sbatch run_train_augmented.sh       # originais + cópias pré-geradas
sbatch run_train_onfly.sh           # degradação on-the-fly (salt_pepper/0.20)
sbatch run_train_onfly_equiv.sh     # equivalência ao offline (gate 0.75, 12 ep)
sbatch run_train_two_graphics.sh    # dataset sintético de duas figuras
```

### 4. Avaliação Comparativa de Benchmark

```bash
bash run_eval_both.sh
# ou uma avaliação isolada por tag (report + predictions isolados):
sbatch run_eval.sh <TAG> <ADAPTER_PATH> data/processed/test.jsonl
```
Os relatórios estruturados são salvos em `outputs/eval_results/base_model/` e `outputs/eval_results/finetuned_model/` (e em `outputs/eval_results/<TAG>/` para o `run_eval.sh`).

### 5. Inferência em Imagem Única (CLI)

```bash
.venv/bin/python predict.py \
    --image data/processed/images/sci_imageminer__atomic_layer_deposition__experimental_usecase__12__fig_10.jpg \
    --adapter-path outputs/checkpoints/final_adapter \
    --output-md tabela_extraida.md \
    --output-csv tabela_extraida.csv
```

### 6. Fusão e Exportação dos Pesos (*Merge & Unload*)

```bash
bash run_export.sh
```
Gera um modelo consolidado e desacoplado em `outputs/merged_model/` para servir com `AutoModelForImageTextToText`.

---

## 10. Estrutura de Diretórios

```
sci-image-markdown/
├── README.md                  # Apresentação geral do repositório (PT-BR)
├── detalhamento.ipynb         # Caderno interativo com plots reais (Base64) e simulações
├── configs/                   # Configurações modulares
│   ├── default.yaml           # Controle limpo (QLoRA, 3 épocas, CE)
│   └── training/              # icdar_metric_loss, qlora, onfly, onfly_equiv, aug, two_graphics
├── docs/                      # Central de documentação
│   ├── detalhamento.md        # Dissecação técnica profunda (loss, QLoRA, arquitetura)
│   ├── BENCHMARK_RESULTS.md   # Relatório oficial de benchmark e SOTA
│   ├── AUGMENTATION_REPORT.md # Relatório de augmentação e transformações
│   ├── CONTEXT.md             # Glossário e contexto físico-químico ALD/ALE
│   ├── AGENTS.md              # Workflows de agentes autônomos
│   ├── adr/                   # Architecture Decision Records
│   └── agents/                # Especificações de labels e triage
├── examples/
│   └── synthetic_samples/     # Amostras versionadas do dataset sintético de 2 figuras
├── scripts/
│   └── build_train_combined.py  # Monta train_combined.jsonl (originais + cópias)
├── src/                       # Código-fonte modular (data, models, metrics, training, inference)
│   └── data/
│       ├── augment_images_online.py  # Pipeline de degradação compartilhado (severidades)
│       └── dataset.py                # Dataset com gate de augmentação on-the-fly
├── prepare_data.py            # CLI: download e processamento de dados
├── generate_synthetic_dataset.py  # Gerador de dataset sintético por dificuldade
├── mix_single_graphics.py     # Gerador de figuras compostas de duas tabelas
├── augment_images.py          # CLI: degradação offline + modo diagnóstico
├── train.py                   # CLI: treinamento QLoRA
├── evaluate.py                # CLI: avaliação de benchmark
├── predict.py                 # CLI: inferência em imagem única
├── export.py                  # CLI: fusão de pesos
├── rank_diag.py               # Ranking dos reports de diagnóstico por transformação
├── run_train.sh               # Treino em background (legado)
├── run_train_baseline.sh      # SLURM: controle limpo
├── run_train_augmented.sh     # SLURM: originais + cópias
├── run_train_onfly.sh         # SLURM: on-the-fly (salt_pepper/0.20)
├── run_train_onfly_equiv.sh   # SLURM: on-the-fly equivalente ao offline
├── run_train_two_graphics.sh  # SLURM: dataset sintético de duas figuras
├── run_eval.sh                # SLURM: avaliação isolada por tag
├── run_eval_both.sh           # Avaliação comparativa base vs fine-tuned
├── run_diag_eval.sh           # SLURM: diagnóstico por transformação (resume)
├── run_export.sh              # Script bash de fusão de pesos
└── tests/                     # 60 testes unitários e de integração
```

---

## 11. Testes Automatizados

Execute a suíte com o pytest:

```bash
.venv/bin/pytest -q
# 60 passed
```

As suítes cobrem configuração, dataset (incluindo o gate de probabilidade e a
estabilidade sem augmentação), métricas ICDAR (TEDS/RMS/composite), parser de
tabelas, perda ICDAR (token-weighted/SCST/híbrida), augmentação de imagens
(severidades `mild|moderate|strong|salt_pepper`, reprodutibilidade por semente,
recusa de saídas inseguras), gerador sintético, gerador de duas figuras e
regressão do `mix_single_graphics`:

```text
tests/test_config.py                    # carregamento e merge de configs
tests/test_dataset.py                   # gate on-the-fly e dataset estático
tests/test_icdar_metrics.py             # TEDS, RMS e score composto
tests/test_table_parser.py              # extração/parse/roundtrip de markdown
tests/test_metrics.py                   # células numéricas e métricas auxiliares
tests/test_icdar_loss.py                # token-weighted, SCST e híbrida
tests/test_image_augmentation.py        # severidades, sementes, diagnósticos
tests/test_synthetic_dataset_generator.py  # gerador sintético
tests/test_mix_single_graphics.py       # composição de duas figuras
```

---

## 12. Contribuições Recentes (branch `synthetic_dataset`)

Trabalho da branch, agrupado por tema e commit:

### Augmentação e robustez (Adryan)
- **Degradação on-the-fly no Dataset** (`60a2e48`): pipeline aplicado dentro do
  `__getitem__`, com sorteio novo de parâmetros por acesso.
- **Pipeline compartilhado + modo diagnóstico** (`1cf7196`): acumulação de
  stretch/grayscale/perspectiva/ruído em um único `build_pipeline`,
  `save_applied_params`, nomes derivados do stem e `--diagnostic`.
- **Config de treino combinado** (`07a513b`) e contrato de avaliação reutilizável
  (`bb5c1a7`), com jobs SLURM para sicret2 (`c7f866a`).
- **Gate `augment_probability`** (`464a041`): degradação por acesso e run de
  equivalência ao offline (12 épocas, gate 0.75).
- **Nível `salt_pepper`** (`91f9022`): dose mínima com sal-e-pimenta, desfoque
  3×3, brilho ±10% e saturação ±15, exposto em todos os validadores (`e109426`).
- **Framework de diagnóstico** (`d4ba8c1`, `099faea`): menu de transformações
  isoladas, orquestrador SLURM com retomada e limite de 24 h, ranking
  consolidado (`bb2caa7`).
- **Robustez operacional** (`6246459`, `7201edc`, `00053fe`): caminhos de log
  absolutos no SLURM, `logs/` versionado e nota de compatibilidade CUDA do
  sicret2 (fallback silencioso para CPU).

### Dados sintéticos e composição (Murilo)
- **Primeira versão do gerador sintético** (`f9c7b1c`): `generate_synthetic_dataset.py`
  com 25 famílias coerentes com ALD/ALE, dificuldades `easy/medium/hard` e
  proporções de split oficiais 723/104/373.
- **Dataset sintético com distorção** (`e9c8260`): pipeline `augment_images.py`
  com Albumentations, manifestos e testes, além da seção correspondente no README.
- **Dataset de duas figuras** (`6db360a`, `3093379`): `mix_single_graphics.py`
  compõe dois gráficos com espaçamento e concatena as tabelas; descoberta
  automática de diretórios de imagem relativos ao JSONL de entrada.
- **Config e job de treino** (`c30fef4`):
  `configs/training/train_qwen2_5_vl_3b_two_graphics.yaml` e
  `run_train_two_graphics.sh`, com link automático do dataset em `/media/ssd2`.
