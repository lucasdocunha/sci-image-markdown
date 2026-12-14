# sci-image-markdown

Extração de tabelas numéricas em Markdown a partir de figuras científicas (ALD/ALE), avaliada no **ICDAR 2026 Sci-ImageMiner, Task 2** ([arXiv:2607.26848](https://arxiv.org/abs/2607.26848)).

**Melhor resultado:** `LightOnOCR-3-4B + Context` com inferência `Hybrid`, score oficial **42,59** (pico) / **42,36 ± 0,34** (3 seeds), acima do 1º lugar do leaderboard (`41,81`), com um único modelo de ~3,4B em QLoRA e GPU única.

| Modelo | Score | RMS | TEDS |
| :--- | :---: | :---: | :---: |
| **LightOnOCR-3-4B + Context, Hybrid (média 3 seeds)** | **42,36 ± 0,34** | **18,74** | 65,97 |
| 1º lugar: TeleOCR-VL | 41,81 | 17,23 | 66,39 |
| 2º lugar: VLMinators | 40,80 | 17,29 | 64,31 |
| LightOnOCR-3-4B + Context, Whole (média 3 seeds) | 40,04 ± 0,25 | 17,37 | 62,72 |
| Baseline oficial (Qwen3-VL-8B zero-shot) | 35,97 | 14,08 | 57,86 |

Detalhes, ablações e modos de inferência: [`docs/RESULTADOS.md`](docs/RESULTADOS.md).

---

## Receita

1. **Modelo:** `lightonai/LightOnOCR-3-4B`, QLoRA 4-bit (r=16, α=32), loss cross-entropy, 3 épocas.
2. **Contexto no prompt:** `Paper Title`, `Domain`, `Figure Type` e `Figure Caption` da figura, no treino e na inferência.
3. **Inferência `Hybrid`:** prediz a figura inteira e recorta pelo `bbox` só os painéis que ficaram sem tabela.

Score oficial = `0,5 × RMS + 0,5 × TEDS`, por painel, no teste (373 figuras, 605 painéis).

## Dataset

| Split | Figuras |
| :--- | :---: |
| Treino | 723 |
| Validação | 104 |
| Teste | 373 |

Formato JSONL (`data/processed/*_with_context.jsonl`): `id`, `image`, `table` (uma tabela Markdown por painel, separadas por linha em branco) e `context`.

Dados sintéticos: [`docs/guia_dados_sinteticos/`](docs/guia_dados_sinteticos/README.md) (guia, prompt de geração e gerador `scripts/generate_synthetic_v2.py`).

## Uso

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

```bash
python prepare_data.py --download-hf --raw-dir data/raw --processed-dir data/processed
python scripts/build_context_datasets.py
```

```bash
python train.py --config configs/training/train_lightonocr_3_4b_context_ce.yaml --seed 42
```

Avaliação em duas etapas: figura inteira (`Whole`) e depois recorte só dos painéis vazios (`Hybrid`):

```bash
CFG=configs/training/train_lightonocr_3_4b_context_ce.yaml
python evaluate.py --config $CFG --adapter-path <adapter> \
  --test-file data/processed/test_with_context.jsonl --context-mode context \
  --output-report out/whole/test_report.json --save-predictions out/whole/test_predictions.jsonl
python analyze_errors.py --metadata data/raw/test_metadata.jsonl \
  --repo-predictions out/whole/test_predictions.jsonl --out-dir out/whole
python evaluate_panels.py --config $CFG --adapter-path <adapter> --metadata data/raw/test_metadata.jsonl \
  --mode hybrid --whole-predictions out/whole/official_predictions.jsonl --context-mode context --out-dir out/hybrid
```

Treino e avaliação completos em 3 seeds (Slurm): `scripts/slurm_train_lightonocr_context_ce_multiseed.sh`.

Inferência em uma imagem: `python predict.py --image <img> --adapter-path <adapter> --output-md tabela.md`.

## Estrutura

```
configs/            configs ativas (default, LightOnOCR + Context, TeleOCR, zero-shot)
src/                código (data, models, training, metrics, inference, analysis)
train.py            treino
evaluate.py         avaliação (figura inteira)
evaluate_panels.py  avaliação por painel (whole / hybrid / crop)
predict.py          inferência em uma imagem
analyze_errors.py   análise de erros por painel
export.py           merge do adapter
scripts/            dataset com contexto, gerador sintético v2, jobs Slurm
data/               resultados oficiais (resultados_pro_slide) e sintéticos v2
docs/               documentação (ver docs/README.md)
legacy/             scripts, configs e testes de experimentos encerrados
tests/              testes (pytest)
```

## Testes

```bash
pytest -q
```
