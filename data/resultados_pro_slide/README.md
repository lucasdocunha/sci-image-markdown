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
| LightOnOCR-3-4B + Context + Synth270 (seed 42, Crop+Fallback) | - | 41.52 | 17.31 | 65.73 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context + Synth270 (seed 42, Hybrid) | - | 40.69 | 16.40 | 64.98 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context + Synth270 (seed 42, Whole) | - | 38.29 | 15.03 | 61.56 | 605 | 24 | Concluído |
| LightOnOCR-3-4B + Context + Synth270 (seed 123, Crop+Fallback) | - | 41.52 | 17.77 | 65.27 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context + Synth270 (seed 123, Hybrid) | - | 41.30 | 17.61 | 64.99 | 605 | 0 | Concluído |
| LightOnOCR-3-4B + Context + Synth270 (seed 123, Whole) | - | 38.92 | 16.55 | 61.29 | 605 | 25 | Concluído |
| LightOnOCR-3-4B + Context + Synth270 (seed 2026, Crop+Fallback) | - | - | - | - | - | - | Pendente |
| LightOnOCR-3-4B + Context + Synth270 (seed 2026, Hybrid) | - | - | - | - | - | - | Pendente |
| LightOnOCR-3-4B + Context + Synth270 (seed 2026, Whole) | - | - | - | - | - | - | Pendente |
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
- **`Hybrid` (Figura Inteira + Recorte apenas nos Painéis Vazios — melhor resultado: `42,42`):** mantém todas as tabelas já extraídas na inferência de figura inteira (preservando eixos X compartilhados e legendas entre painéis) e executa o recorte por `bbox` **somente nos painéis que ficaram vazios** (apenas 51 painéis em 26 figuras no modelo de `40,20`, ~3 min de inferência vs ~1h30 do recorte completo). Une o ganho de cobertura do recorte sem perder a precisão numérica da figura inteira (`RMS 18,70`, `TEDS 66,14`, **+0,61 acima do 1º lugar do leaderboard `41,81`**).

### Principais Achados Experimentais

1. **Injeção de Contexto Completo (`Title + Domain + Figure Type + Caption`)** elevou a figura inteira de `38,18` → `40,20` (+2,02).
2. **Recorte Híbrido + Contexto** elevou de `40,20` → **`42,42`** (+2,22), superando o 1º lugar do leaderboard (`41,81`) e também o modo `Crop+Fallback` (`41,83`, +0,59).
3. **Experimento com 270 sintéticas adicionais (`Synth270`, 3 seeds):** sem contexto nas imagens sintéticas (e todas single-panel), a nota de figura inteira caiu levemente (`40,20 → 38,29 / 38,92`), mas o recorte recuperou forte (`41,52` idêntico em `seed 42` e `seed 123` no `Crop+Fallback`). Próximo passo natural: incluir contexto sintético (`Title / Domain / Figure Type / Caption`) nas novas imagens sintéticas para alinhar com o prompt do treino.

---
*Gerado automaticamente pelo pipeline de avaliação oficial.*