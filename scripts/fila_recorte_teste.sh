#!/usr/bin/env bash
# Fila no conjunto de teste (373 figuras, 605 painéis) com o LightOnOCR em resolução original.
# Uma rodada que falha não derruba as próximas. Rodada de recorte interrompida retoma de onde parou.
# Uso: bash scripts/fila_recorte_teste.sh <pasta do adapter lightonocr_3_4b>
cd "$(dirname "$0")/.." || exit 1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1

ADAPTER="${1:?informe a pasta do adapter}"
META="data/raw/test_metadata.jsonl"
BASE="--config configs/training/train_lightonocr_3_4b.yaml --adapter-path $ADAPTER"
RES="configs/evaluation/lightonocr_resolucao_original.yaml"
mkdir -p logs

fecha() {
  if [ "$1" -eq 0 ]; then
    echo "=== $(date '+%F %T') ok $2: $(tr -d '\n ' < "outputs/analise_erros/$2/summary.json")"
  else
    echo "=== $(date '+%F %T') FALHOU $2 (ver logs/eval_$2.log)"
  fi
}

inteira() {
  local nome="$1"; shift
  local out="outputs/analise_erros/$nome"
  echo "=== $(date '+%F %T') inicio $nome"
  .venv/bin/python evaluate.py $BASE "$@" --test-file data/processed/test.jsonl \
      --save-predictions "$out/predictions.jsonl" --output-report "$out/report_local.json" > "logs/eval_$nome.log" 2>&1 \
    && .venv/bin/python analyze_errors.py --metadata "$META" --repo-predictions "$out/predictions.jsonl" \
      --out-dir "$out" >> "logs/eval_$nome.log" 2>&1
  fecha $? "$nome"
}

recorte() {
  local nome="$1"; shift
  local out="outputs/analise_erros/$nome"
  echo "=== $(date '+%F %T') inicio $nome"
  .venv/bin/python evaluate_panels.py $BASE --training-config "$RES" --metadata "$META" --out-dir "$out" "$@" > "logs/eval_$nome.log" 2>&1 \
    && .venv/bin/python analyze_errors.py --metadata "$META" --official-predictions "$out/predictions_official.jsonl" \
      --out-dir "$out" >> "logs/eval_$nome.log" 2>&1
  fecha $? "$nome"
}

inteira teste_lightonocr_inteira --training-config "$RES"
recorte teste_lightonocr_recorte
inteira teste_lightonocr_inteira_paineis --training-config configs/evaluation/lightonocr_resolucao_original_paineis.yaml --metadata "$META"
echo "=== $(date '+%F %T') fila terminada"
