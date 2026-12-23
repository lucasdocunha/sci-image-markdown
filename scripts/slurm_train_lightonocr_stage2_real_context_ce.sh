#!/bin/bash
#SBATCH --job-name=s2-real-ctx
#SBATCH --partition=dev
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --output=logs/slurm_lighton_stage2_real_ctx_%j.out
#SBATCH --error=logs/slurm_lighton_stage2_real_ctx_%j.err
#SBATCH --time=24:00:00

set -euo pipefail

SEED="${1:-42}"
INIT_ADAPTER="${2:-/media/ssd2/datasets/sci-image-markdown-data/outputs/lightonocr_3_4b_stage1_synthv3_5000_ce/final_adapter}"

cd /home/lucas.ocunha/sci-image-markdown

source .venv/bin/activate
export HF_HOME="/media/ssd2/lucas.ocunha/.cache/huggingface"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1
export PYTHONPATH=.

DATA_ROOT=/media/ssd2/datasets/sci-image-markdown-data
CFG="configs/training/train_lightonocr_3_4b_stage2_real_context_ce.yaml"
META="data/raw/test_metadata.jsonl"

RUN_ID="lightonocr_3_4b_2stage_synthv3_5000_real_ce_seed${SEED}"
OUT_DIR="$DATA_ROOT/outputs/$RUN_ID"
EVAL_DIR="$DATA_ROOT/outputs/eval_results/$RUN_ID"
HYBRID_DIR="$DATA_ROOT/outputs/eval_results/${RUN_ID}_hybrid"
CROP_DIR="$DATA_ROOT/outputs/eval_results/${RUN_ID}_crop"
mkdir -p "$OUT_DIR" "$EVAL_DIR" "$HYBRID_DIR" "$CROP_DIR" logs

echo "=========================================================="
echo "=== [1/4] STAGE 2 Fine-Tuning Real+Context from SynthV3-5000 | SEED=${SEED} ==="
echo "Init Adapter: ${INIT_ADAPTER}"
echo "Data/Hora: $(date) | Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "=========================================================="
python -u train.py \
  --config "$CFG" \
  --seed "$SEED" \
  --init-adapter "$INIT_ADAPTER" \
  --output-dir "$OUT_DIR" 2>&1 | tee "logs/train_${RUN_ID}.log"

echo "=========================================================="
echo "=== [2/4] Evaluating Whole-Figure on Test Set | ${RUN_ID} ==="
echo "=========================================================="
python -u evaluate.py \
  --config "$CFG" \
  --adapter-path "$OUT_DIR/final_adapter" \
  --test-file data/processed/test_with_context.jsonl \
  --context-mode context \
  --output-report "$EVAL_DIR/test_report.json" \
  --save-predictions "$EVAL_DIR/test_predictions.jsonl" 2>&1 | tee "logs/eval_${RUN_ID}_whole.log"

python analyze_errors.py \
  --metadata "$META" \
  --repo-predictions "$EVAL_DIR/test_predictions.jsonl" \
  --out-dir "$EVAL_DIR" 2>&1 | tee -a "logs/eval_${RUN_ID}_whole.log"

SLIDE_WHOLE="data/resultados_pro_slide/$RUN_ID"
mkdir -p "$SLIDE_WHOLE"
cp -r "$EVAL_DIR"/* "$SLIDE_WHOLE/" 2>/dev/null || true
cp "$EVAL_DIR/test_report.json" "$SLIDE_WHOLE/test_report_local.json" 2>/dev/null || true
python scripts/consolidar_resultados.py || true

echo "=========================================================="
echo "=== [3/4] Evaluating Hybrid (Whole + Crop Missing Panels) | ${RUN_ID} ==="
echo "=========================================================="
python -u evaluate_panels.py \
  --config "$CFG" \
  --adapter-path "$OUT_DIR/final_adapter" \
  --metadata "$META" \
  --mode hybrid \
  --whole-predictions "$EVAL_DIR/official_predictions.jsonl" \
  --context-mode context \
  --out-dir "$HYBRID_DIR" 2>&1 | tee "logs/eval_${RUN_ID}_hybrid.log"

python analyze_errors.py \
  --metadata "$META" \
  --official-predictions "$HYBRID_DIR/predictions_official.jsonl" \
  --out-dir "$HYBRID_DIR" 2>&1 | tee -a "logs/eval_${RUN_ID}_hybrid.log"

SLIDE_HYBRID="data/resultados_pro_slide/${RUN_ID}_hybrid"
mkdir -p "$SLIDE_HYBRID"
cp -r "$HYBRID_DIR"/* "$SLIDE_HYBRID/" 2>/dev/null || true
python scripts/consolidar_resultados.py || true

echo "=========================================================="
echo "=== [4/4] Evaluating Full Crop + Fallback | ${RUN_ID} ==="
echo "=========================================================="
python -u evaluate_panels.py \
  --config "$CFG" \
  --adapter-path "$OUT_DIR/final_adapter" \
  --metadata "$META" \
  --mode crop \
  --whole-predictions "$EVAL_DIR/official_predictions.jsonl" \
  --context-mode context \
  --out-dir "$CROP_DIR" 2>&1 | tee "logs/eval_${RUN_ID}_crop.log"

python analyze_errors.py \
  --metadata "$META" \
  --official-predictions "$CROP_DIR/predictions_official.jsonl" \
  --out-dir "$CROP_DIR" 2>&1 | tee -a "logs/eval_${RUN_ID}_crop.log"

SLIDE_CROP="data/resultados_pro_slide/${RUN_ID}_crop"
mkdir -p "$SLIDE_CROP"
cp -r "$CROP_DIR"/* "$SLIDE_CROP/" 2>/dev/null || true
python scripts/consolidar_resultados.py || true

echo "=== Pipeline Completed Successfully for ${RUN_ID} ($(date)) ==="
