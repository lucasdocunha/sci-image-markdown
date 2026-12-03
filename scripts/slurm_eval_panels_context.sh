#!/bin/bash
#SBATCH --job-name=eval-panels-ctx
#SBATCH --partition=dev
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --output=logs/slurm_eval_panels_ctx_%j.out
#SBATCH --error=logs/slurm_eval_panels_ctx_%j.err
#SBATCH --time=24:00:00

set -euo pipefail

cd /home/lucas.ocunha/sci-image-markdown

source .venv/bin/activate
export HF_HOME="/media/ssd2/lucas.ocunha/.cache/huggingface"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1
export PYTHONPATH=.

DATA_ROOT=/media/ssd2/datasets/sci-image-markdown-data
CFG="configs/training/train_lightonocr_3_4b_context_ce.yaml"
ADAPTER="$DATA_ROOT/outputs/lightonocr_3_4b_context_ce/final_adapter"
WHOLE="data/resultados_pro_slide/lightonocr_3_4b_context_ce/official_predictions.jsonl"
META="data/raw/test_metadata.jsonl"

HYBRID_DIR="$DATA_ROOT/outputs/eval_results/lightonocr_3_4b_context_ce_hybrid"
CROP_DIR="$DATA_ROOT/outputs/eval_results/lightonocr_3_4b_context_ce_crop"
mkdir -p "$HYBRID_DIR" "$CROP_DIR" logs

echo "=== [1/2] Hybrid Eval on LightOnOCR-3-4B + Context (40.20 baseline) ==="
python -u evaluate_panels.py \
  --config "$CFG" \
  --adapter-path "$ADAPTER" \
  --metadata "$META" \
  --mode hybrid \
  --whole-predictions "$WHOLE" \
  --context-mode context \
  --out-dir "$HYBRID_DIR" 2>&1 | tee logs/eval_lightonocr_3_4b_context_ce_hybrid.log

python analyze_errors.py \
  --metadata "$META" \
  --official-predictions "$HYBRID_DIR/predictions_official.jsonl" \
  --out-dir "$HYBRID_DIR" 2>&1 | tee -a logs/eval_lightonocr_3_4b_context_ce_hybrid.log

SLIDE_HYBRID="data/resultados_pro_slide/lightonocr_3_4b_context_ce_hybrid"
mkdir -p "$SLIDE_HYBRID"
cp -r "$HYBRID_DIR"/* "$SLIDE_HYBRID/" 2>/dev/null || true
python scripts/consolidar_resultados.py || true

echo "=== [2/2] Full Crop + Fallback Eval on LightOnOCR-3-4B + Context (40.20 baseline) ==="
python -u evaluate_panels.py \
  --config "$CFG" \
  --adapter-path "$ADAPTER" \
  --metadata "$META" \
  --mode crop \
  --whole-predictions "$WHOLE" \
  --context-mode context \
  --out-dir "$CROP_DIR" 2>&1 | tee logs/eval_lightonocr_3_4b_context_ce_crop.log

python analyze_errors.py \
  --metadata "$META" \
  --official-predictions "$CROP_DIR/predictions_official.jsonl" \
  --out-dir "$CROP_DIR" 2>&1 | tee -a logs/eval_lightonocr_3_4b_context_ce_crop.log

SLIDE_CROP="data/resultados_pro_slide/lightonocr_3_4b_context_ce_crop"
mkdir -p "$SLIDE_CROP"
cp -r "$CROP_DIR"/* "$SLIDE_CROP/" 2>/dev/null || true
python scripts/consolidar_resultados.py || true

echo "=== Panel Evaluation on Context Baseline Complete ($(date)) ==="
