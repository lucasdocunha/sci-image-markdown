# Resultados

Métrica oficial da Task 2, por painel, no teste (373 figuras, 605 painéis): `Score = 0,5 × RMS + 0,5 × TEDS` (RMS = DePlot datapoints F1; TEDS = PubTables-1M).

A tabela completa, com cada seed e cada modo, e as predições estão em [`data/resultados_pro_slide/`](../data/resultados_pro_slide/README.md).

## Comparação

| Modelo | Score | RMS | TEDS |
| :--- | :---: | :---: | :---: |
| **LightOnOCR-3-4B + Context, Hybrid (pico, seed 123)** | **42,59** | **18,88** | 66,30 |
| **LightOnOCR-3-4B + Context, Hybrid (média 3 seeds)** | **42,36 ± 0,34** | 18,74 | 65,97 |
| LightOnOCR-3-4B + Context, Crop+Fallback (média 3 seeds) | 41,93 ± 0,36 | 18,54 | 65,33 |
| 1º lugar: TeleOCR-VL (ensemble multi-VLM) | 41,81 | 17,23 | 66,39 |
| 2º lugar: VLMinators (Qwen2.5-VL-7B + contexto) | 40,80 | 17,29 | 64,31 |
| LightOnOCR-3-4B + Context, Whole (média 3 seeds) | 40,04 ± 0,25 | 17,37 | 62,72 |
| LightOnOCR-3-4B + Caption, Whole | 38,84 | 16,13 | 61,56 |
| 3º lugar: Ricoh_SRCB (recorte + multi-VLM) | 38,67 | 16,23 | 61,12 |
| LightOnOCR-3-4B sem contexto, Whole | 38,18 | 15,73 | 60,62 |
| Qwen2.5-VL-7B sem contexto, Whole | 36,15 | 13,46 | 58,85 |
| Baseline oficial (Qwen3-VL-8B zero-shot) | 35,97 | 14,08 | 57,86 |

As 3 seeds do `Hybrid` (`41,97`, `42,59`, `42,51`) ficam todas acima do 1º lugar.

## Modos de inferência

O mesmo modelo treinado, mudando só como as figuras multi-painel são lidas:

- **Whole:** a figura inteira de uma vez. Em figuras com muitos painéis o modelo às vezes pula painéis, que recebem nota 0.
- **Crop+Fallback:** recorta todos os painéis pelo `bbox` do metadata e prediz cada um. Painéis sem `bbox` (10 no teste) ou sem tabela válida usam a predição `Whole`.
- **Hybrid (melhor):** mantém as tabelas do `Whole` (preserva eixos compartilhados e legendas) e recorta só os painéis que ficaram vazios. Leva de 3 a 6 min, contra cerca de 1h30 do recorte completo.

## Achados

1. **Contexto** (`Title + Domain + Figure Type + Caption`) no treino e na inferência: `38,18 → 40,04 ± 0,25` no `Whole`.
2. **Hybrid na inferência:** `40,04 → 42,36 ± 0,34`.
3. **Synth270** (270 sintéticas sem contexto, todas de painel único): pior que o modelo só com dados reais (`Hybrid 40,89 ± 0,36`).
4. **HybridBBox + Context + Synth324** (recortes por painel e sintéticas no treino): `Hybrid 40,10 ± 0,57`. Overfitting após a época 1 e diluição das figuras multi-painel (16,3% do treino). O recorte deve ficar só na inferência.

Próximo passo: sintéticas com contexto e cerca de 45% multi-painel ([`guia_dados_sinteticos/`](guia_dados_sinteticos/README.md)).
