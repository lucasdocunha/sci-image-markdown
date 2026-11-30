#!/bin/bash
#SBATCH --job-name=lighton-ctx
#SBATCH --partition=dev
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --output=logs/slurm_lighton_context_ce_%j.out
#SBATCH --error=logs/slurm_lighton_context_ce_%j.err
#SBATCH --time=24:00:00

set -euo pipefail

cd /home/lucas.ocunha/sci-image-markdown

source .venv/bin/activate
export HF_HOME="/media/ssd2/lucas.ocunha/.cache/huggingface"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1
export PYTHONPATH=.

DATA_ROOT=/media/ssd2/datasets/sci-image-markdown-data
OUT_DIR=$DATA_ROOT/outputs/lightonocr_3_4b_context_ce
EVAL_DIR=$DATA_ROOT/outputs/eval_results/lightonocr_3_4b_context_ce
META="data/raw/test_metadata.jsonl"
mkdir -p "$OUT_DIR" "$EVAL_DIR" logs

echo "=========================================================="
echo "=== [1/2] Fine-Tuning LightOnOCR-3-4B + Full Article Context (Title + Type + Caption) ==="
echo "=========================================================="
python -u train.py --config configs/training/train_lightonocr_3_4b_context_ce.yaml 2>&1 | tee logs/train_lightonocr_3_4b_context_ce.log

echo "=========================================================="
echo "=== [2/2] Running Evaluation on Test Set (with Full Article Context) ==="
echo "=========================================================="
python -u evaluate.py \
  --config configs/training/train_lightonocr_3_4b_context_ce.yaml \
  --adapter-path "$OUT_DIR/final_adapter" \
  --test-file data/processed/test_with_context.jsonl \
  --output-report "$EVAL_DIR/test_report.json" \
  --save-predictions "$EVAL_DIR/test_predictions.jsonl" 2>&1 | tee logs/eval_lightonocr_3_4b_context_ce.log

if [ -f "$META" ] && [ -f "$EVAL_DIR/test_predictions.jsonl" ]; then
  echo "=== Running official metric analysis (605 panels) ==="
  python analyze_errors.py \
    --metadata "$META" \
    --repo-predictions "$EVAL_DIR/test_predictions.jsonl" \
    --out-dir "$EVAL_DIR" 2>&1 | tee -a logs/eval_lightonocr_3_4b_context_ce.log

  echo "=== Consolidating results for slides ==="
  SLIDE_DIR="data/resultados_pro_slide/lightonocr_3_4b_context_ce"
  mkdir -p "$SLIDE_DIR"
  cp -r "$EVAL_DIR"/* "$SLIDE_DIR/" 2>/dev/null || true
  cp "$EVAL_DIR/test_report.json" "$SLIDE_DIR/test_report_local.json" 2>/dev/null || true
  python scripts/consolidar_resultados.py || true
fi

echo "=== Pipeline Completed Successfully ==="
