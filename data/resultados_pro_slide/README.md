# Resultados da Avaliação Oficial (Task 2 - Sci-ImageMiner)

Avaliação realizada no split de **teste oficial (373 figuras, 605 painéis)** utilizando a métrica oficial por painel (DePlot Datapoints F1 para RMS e PubTables-1M para TEDS).

### Referências da Competição no Teste (Top 3 & Baseline Oficial):

| Referência | Abordagem | Oficial (`weighted`) | RMS Oficial | TEDS Oficial |
| :--- | :--- | :---: | :---: | :---: |
| 🥇 **1º Lugar: TeleOCR-VL** | Ensemble Multi-VLM + Sintéticos Massivos | **41.81** | 17.23 | 66.39 |
| 🥈 **2º Lugar: VLMinators** | Qwen2.5-VL-7B + Contexto do Artigo | **40.80** | 17.29 | 64.31 |
| 🥉 **3º Lugar: Ricoh_SRCB** | Multi-VLM + Recorte por Painel (Crop) | **38.67** | 16.23 | 61.12 |
| 📌 **Baseline Oficial ICDAR** | Qwen3-VL-8B Zero-Shot | **35.97** | 14.08 | 57.86 |

### Nossos Checkpoints (Tabela Comparativa):

| Checkpoint | Métrica Local (antigo) | Oficial (`weighted`) | RMS Oficial | TEDS Oficial | Painéis Avaliados | Tabelas Extras | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LightOnOCR-3-4B + Routed (Real + 2-Stage A Priori, seed 42, Hybrid) | - | 42.67 | 19.02 | 66.33 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Routed (Real + 2-Stage A Priori, seed 123, Hybrid) | - | 42.31 | 18.46 | 66.17 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Routed (Real + 2-Stage A Priori, seed 2026, Hybrid) | - | 42.56 | 18.49 | 66.63 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + 2-Stage v2A Replay (1500+Real -> Real, seed 42, Crop+Fallback) | - | - | - | - | - | - | Pendente |
| LightOnOCR-3-4B + 2-Stage v2A Replay (1500+Real -> Real, seed 42, Hybrid) | - | - | - | - | - | - | Pendente |
| LightOnOCR-3-4B + 2-Stage v2A Replay (1500+Real -> Real, seed 42, Whole) | - | - | - | - | - | - | Pendente |
| LightOnOCR-3-4B + 2-Stage v2A Replay (1500+Real -> Real, seed 123, Crop+Fallback) | - | - | - | - | - | - | Pendente |
| LightOnOCR-3-4B + 2-Stage v2A Replay (1500+Real -> Real, seed 123, Hybrid) | - | - | - | - | - | - | Pendente |
| LightOnOCR-3-4B + 2-Stage v2A Replay (1500+Real -> Real, seed 123, Whole) | - | - | - | - | - | - | Pendente |
| LightOnOCR-3-4B + 2-Stage v2A Replay (1500+Real -> Real, seed 2026, Crop+Fallback) | - | - | - | - | - | - | Pendente |
| LightOnOCR-3-4B + 2-Stage v2A Replay (1500+Real -> Real, seed 2026, Hybrid) | - | - | - | - | - | - | Pendente |
| LightOnOCR-3-4B + 2-Stage v2A Replay (1500+Real -> Real, seed 2026, Whole) | - | - | - | - | - | - | Pendente |
| LightOnOCR-3-4B + 2-Stage v2B Short1500 (1500 -> Real lr1e-4, seed 42, Crop+Fallback) | - | - | - | - | - | - | Pendente |
| LightOnOCR-3-4B + 2-Stage v2B Short1500 (1500 -> Real lr1e-4, seed 42, Hybrid) | - | - | - | - | - | - | Pendente |
| LightOnOCR-3-4B + 2-Stage v2B Short1500 (1500 -> Real lr1e-4, seed 42, Whole) | - | - | - | - | - | - | Pendente |
| LightOnOCR-3-4B + 2-Stage v2B Short1500 (1500 -> Real lr1e-4, seed 123, Crop+Fallback) | - | - | - | - | - | - | Pendente |
| LightOnOCR-3-4B + 2-Stage v2B Short1500 (1500 -> Real lr1e-4, seed 123, Hybrid) | - | - | - | - | - | - | Pendente |
| LightOnOCR-3-4B + 2-Stage v2B Short1500 (1500 -> Real lr1e-4, seed 123, Whole) | - | - | - | - | - | - | Pendente |
| LightOnOCR-3-4B + 2-Stage v2B Short1500 (1500 -> Real lr1e-4, seed 2026, Crop+Fallback) | - | - | - | - | - | - | Pendente |
| LightOnOCR-3-4B + 2-Stage v2B Short1500 (1500 -> Real lr1e-4, seed 2026, Hybrid) | - | - | - | - | - | - | Pendente |
| LightOnOCR-3-4B + 2-Stage v2B Short1500 (1500 -> Real lr1e-4, seed 2026, Whole) | - | - | - | - | - | - | Pendente |
| LightOnOCR-3-4B + 2-Stage (SynthV3-5000 -> Real+Context, seed 42, Crop+Fallback) | - | 41.32 | 17.12 | 65.51 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + 2-Stage (SynthV3-5000 -> Real+Context, seed 42, Hybrid) | - | 42.07 | 17.53 | 66.61 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + 2-Stage (SynthV3-5000 -> Real+Context, seed 42, Whole) | - | 40.06 | 16.98 | 63.13 | 605 | 26 | Concluído |
| LightOnOCR-3-4B + 2-Stage (SynthV3-5000 -> Real+Context, seed 123, Crop+Fallback) | - | 40.93 | 16.22 | 65.64 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + 2-Stage (SynthV3-5000 -> Real+Context, seed 123, Hybrid) | - | 41.25 | 16.61 | 65.89 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + 2-Stage (SynthV3-5000 -> Real+Context, seed 123, Whole) | - | 39.23 | 16.20 | 62.25 | 605 | 32 | Concluído |
| LightOnOCR-3-4B + 2-Stage (SynthV3-5000 -> Real+Context, seed 2026, Crop+Fallback) | - | 41.27 | 16.78 | 65.77 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + 2-Stage (SynthV3-5000 -> Real+Context, seed 2026, Hybrid) | - | 41.10 | 16.35 | 65.85 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + 2-Stage (SynthV3-5000 -> Real+Context, seed 2026, Whole) | - | 39.20 | 15.99 | 62.41 | 605 | 26 | Concluído |
| LightOnOCR-3-4B + Context + SynthV3-200 (seed 42, Crop+Fallback) | - | 41.59 | 17.58 | 65.59 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context + SynthV3-200 (seed 42, Hybrid) | - | 41.30 | 17.54 | 65.06 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context + SynthV3-200 (seed 42, Whole) | - | 39.07 | 16.27 | 61.87 | 605 | 29 | Concluído |
| LightOnOCR-3-4B + Context + SynthV3-200 (seed 123, Crop+Fallback) | - | 41.84 | 18.43 | 65.25 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context + SynthV3-200 (seed 123, Hybrid) | - | 40.80 | 17.25 | 64.36 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context + SynthV3-200 (seed 123, Whole) | - | 38.70 | 16.48 | 60.93 | 605 | 27 | Concluído |
| LightOnOCR-3-4B + Context + SynthV3-200 (seed 2026, Crop+Fallback) | - | 42.16 | 18.29 | 66.03 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context + SynthV3-200 (seed 2026, Hybrid) | - | 40.98 | 16.51 | 65.46 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context + SynthV3-200 (seed 2026, Whole) | - | 38.94 | 15.27 | 62.61 | 605 | 32 | Concluído |
| LightOnOCR-3-4B + Context + SynthV3-500 (seed 42, Crop+Fallback) | - | 40.44 | 15.76 | 65.13 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context + SynthV3-500 (seed 42, Hybrid) | - | 40.51 | 16.66 | 64.36 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context + SynthV3-500 (seed 42, Whole) | - | 37.90 | 15.83 | 59.98 | 605 | 36 | Concluído |
| LightOnOCR-3-4B + Context + SynthV3-500 (seed 123, Crop+Fallback) | - | 41.61 | 18.09 | 65.13 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context + SynthV3-500 (seed 123, Hybrid) | - | 40.99 | 17.19 | 64.80 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context + SynthV3-500 (seed 123, Whole) | - | 39.10 | 16.26 | 61.94 | 605 | 39 | Concluído |
| LightOnOCR-3-4B + Context + SynthV3-500 (seed 2026, Crop+Fallback) | - | 40.54 | 16.38 | 64.71 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context + SynthV3-500 (seed 2026, Hybrid) | - | 41.19 | 16.88 | 65.50 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context + SynthV3-500 (seed 2026, Whole) | - | 39.12 | 16.03 | 62.22 | 605 | 56 | Concluído |
| LightOnOCR-3-4B + Context (seed 42, Crop+Fallback) | - | 41.53 | 18.38 | 64.69 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context (seed 42, Hybrid) | - | 41.97 | 18.62 | 65.33 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context (seed 42, Whole) | - | 39.79 | 17.34 | 62.24 | 605 | 35 | Concluído |
| LightOnOCR-3-4B + Context (seed 123, Crop+Fallback) | - | 42.02 | 18.38 | 65.67 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context (seed 123, Hybrid) | - | 42.59 | 18.88 | 66.30 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context (seed 123, Whole) | - | 40.28 | 17.57 | 62.99 | 605 | 31 | Concluído |
| LightOnOCR-3-4B + Context (seed 2026, Crop+Fallback) | - | 42.24 | 18.85 | 65.62 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context (seed 2026, Hybrid) | - | 42.51 | 18.72 | 66.29 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context (seed 2026, Whole) | - | 40.06 | 17.19 | 62.92 | 605 | 46 | Concluído |
| LightOnOCR-3-4B + HybridBBox + Context + Synth324 (seed 42, Crop+Fallback) | - | 39.30 | 15.10 | 63.51 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + HybridBBox + Context + Synth324 (seed 42, Hybrid) | - | 39.53 | 15.62 | 63.44 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + HybridBBox + Context + Synth324 (seed 42, Whole) | - | 36.46 | 14.91 | 58.01 | 605 | 18 | Concluído |
| LightOnOCR-3-4B + HybridBBox + Context + Synth324 (seed 123, Crop+Fallback) | - | 39.74 | 16.25 | 63.23 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + HybridBBox + Context + Synth324 (seed 123, Hybrid) | - | 40.09 | 16.04 | 64.14 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + HybridBBox + Context + Synth324 (seed 123, Whole) | - | 37.55 | 15.35 | 59.76 | 605 | 25 | Concluído |
| LightOnOCR-3-4B + HybridBBox + Context + Synth324 (seed 2026, Crop+Fallback) | - | 40.39 | 16.65 | 64.14 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + HybridBBox + Context + Synth324 (seed 2026, Hybrid) | - | 40.67 | 17.96 | 63.37 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + HybridBBox + Context + Synth324 (seed 2026, Whole) | - | 38.38 | 17.36 | 59.41 | 605 | 24 | Concluído |
| LightOnOCR-3-4B + Context + Synth270 (seed 42, Crop+Fallback) | - | 41.52 | 17.31 | 65.73 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context + Synth270 (seed 42, Hybrid) | - | 40.69 | 16.40 | 64.98 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context + Synth270 (seed 42, Whole) | - | 38.29 | 15.03 | 61.56 | 605 | 24 | Concluído |
| LightOnOCR-3-4B + Context + Synth270 (seed 123, Crop+Fallback) | - | 41.52 | 17.77 | 65.27 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context + Synth270 (seed 123, Hybrid) | - | 41.30 | 17.61 | 64.99 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context + Synth270 (seed 123, Whole) | - | 38.92 | 16.55 | 61.29 | 605 | 25 | Concluído |
| LightOnOCR-3-4B + Context + Synth270 (seed 2026, Crop+Fallback) | - | 40.62 | 16.06 | 65.17 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context + Synth270 (seed 2026, Hybrid) | - | 40.68 | 15.95 | 65.41 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context + Synth270 (seed 2026, Whole) | - | 38.47 | 15.63 | 61.30 | 605 | 33 | Concluído |
| LightOnOCR-3-4B + Context (Crop+Fallback) | - | 41.83 | 18.10 | 65.55 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context (Hybrid) | - | 42.42 | 18.70 | 66.14 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context (Title+Type+Caption) | - | 40.20 | 17.12 | 63.27 | 605 | 38 | Concluído |
| LightOnOCR-3-4B + Caption (CE Loss) | - | 38.84 | 16.13 | 61.56 | 605 | 32 | Concluído |
| LightOnOCR-3-4B + Caption (ICDAR Loss v3) | - | 37.50 | 14.15 | 60.85 | 605 | 53 | Concluído |
| LightOnOCR-3-4B (Recorde) | 52,32 | 38.18 | 15.73 | 60.62 | 605 | 29 | Concluído |
| LightOnOCR-3-4B + Synth15 | 51,72 | 37.30 | 14.91 | 59.69 | 605 | 69 | Concluído |
| Qwen2.5-VL-7B-Instruct | 52,11 | 36.15 | 13.46 | 58.85 | 605 | 117 | Concluído |
| Qwen3-VL-8B-Instruct | 48,72 | 32.39 | 12.18 | 52.61 | 605 | 36 | Concluído |
| Qwen2.5-VL-3B-Instruct (Orig Res) | 49,49 | 34.83 | 9.98 | 59.68 | 605 | 214 | Concluído |
| TeleOCR + LoRA (CE loss) | - | 1.14 | 0.00 | 2.28 | 605 | 8 | Concluído |
| TeleOCR (Zero-Shot) | - | 0.00 | 0.00 | 0.00 | 605 | 0 | Concluído |

### Modos de Inferência Avaliados (`Whole`, `Hybrid`, `Crop+Fallback`)

Os checkpoints marcados com `(Whole)`, `(Hybrid)` e `(Crop+Fallback)` usam o **mesmo modelo treinado**, alterando apenas a estratégia de inferência multi-painel (`evaluate.py` + `evaluate_panels.py` + `src/inference/panels.py`):

- **`Whole` (Figura Inteira):** envia a figura completa de uma só vez ao modelo. Em figuras com muitos painéis `(a), (b), (c)...`, o modelo ocasionalmente pula painéis (no `LightOnOCR-3-4B + Context`, 32 de 605 painéis ficaram sem tabela e receberam nota `0`, resultando em `40,20`).
- **`Crop+Fallback` (Recorte em Tudo + Fallback):** recorta **todos** os painéis da figura pelo `bbox` do metadata e prediz cada painel isoladamente com o contexto do artigo, juntando depois as tabelas por `panel_id`. No split de teste existem **10 painéis** (em 6 figuras) cujo `bbox` está ausente ou com `panel_id` trocado no metadata (no recorte puro eles zerariam); o **fallback** reaproveita automaticamente a predição da figura inteira (`Whole`) para esses painéis sem `bbox` ou para qualquer recorte sem tabela válida (`40,20 → 41,83`).
- **`Hybrid` (Figura Inteira + Recorte apenas nos Painéis Vazios — melhor resultado: `42,59`, média 3 seeds: `42,36 ± 0,34`):** mantém todas as tabelas já extraídas na inferência de figura inteira (preservando eixos X compartilhados e legendas entre painéis) e executa o recorte por `bbox` **somente nos painéis que ficaram vazios** (~3–6 min de inferência vs ~1h30 do recorte completo). Une o ganho de cobertura do recorte sem perder a precisão numérica da figura inteira (pico **`42,59`**, `RMS 18,88`, `TEDS 66,30` na `seed 123` — **+0,78 acima do 1º lugar do leaderboard `41,81`**).

### Principais Achados Experimentais

1. **Injeção de Contexto Completo (`Title + Domain + Figure Type + Caption`)** elevou a figura inteira de `38,18` → `40,20` (+2,02; média 3 seeds: `40,04 ± 0,25`).
2. **Recorte Híbrido + Contexto (validação em 3 seeds: `42`, `123`, `2026`):** atingiu **`41,97`**, **`42,59`** (novo recorde) e **`42,51`**, com média **`42,36 ± 0,34`** (**+0,55 acima do 1º lugar `41,81`**, com todas as 3 seeds acima do 1º lugar e `+1,51` de vantagem média em RMS: `18,74` vs `17,23`). Até a média do `Crop+Fallback` (`41,93 ± 0,36`) superou o 1º lugar.
3. **Experimento com 270 sintéticas adicionais (`Synth270`, 3 seeds):** sem contexto nas imagens sintéticas (e todas single-panel), a nota de figura inteira caiu levemente (`40,04 → 38,56 ± 0,33`), mas o recorte recuperou forte (`41,22 ± 0,52` no `Crop+Fallback`, pico `41,52`).
4. **Experimento unificado com Treino Híbrido (843 recortes `bbox` + 324 sintéticas com contexto sintético alinhado, `HybridBBox + Context + Synth324`, 3 seeds):** atingiu `40,10 ± 0,57` no `Hybrid` (pico `40,67`, `RMS 17,96` na `seed 2026`). A análise de `eval_loss` mostrou overfitting após a época 1 (`0,372 → 0,395 → 0,421` em 3 épocas sobre 1.890 amostras) e diluição das figuras multi-painel no treino (`16,3%`), confirmando que aplicar o recorte híbrido **apenas na inferência** sobre o modelo treinado nos dados reais com contexto é a estratégia superior.

---
*Gerado automaticamente pelo pipeline de avaliação oficial.*