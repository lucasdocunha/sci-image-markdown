# Resultados da Avaliação Oficial (Task 2 - Sci-ImageMiner)

Avaliação realizada no split de **teste oficial (373 figuras, 605 painéis)** utilizando a métrica oficial por painel (DePlot Datapoints F1 para RMS e PubTables-1M para TEDS).

### Referências da Competição no Teste:
- **1º Lugar do Leaderboard:** 41,81
- **Baseline Oficial:** 35,97

### Tabela Comparativa:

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

---
*Gerado automaticamente pelo pipeline de avaliação oficial.*