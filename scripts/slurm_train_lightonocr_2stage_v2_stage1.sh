#!/bin/bash
#SBATCH --job-name=s1-v2
#SBATCH --partition=dev
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=28G
#SBATCH --output=logs/slurm_lighton_2stage_v2_s1_%j.out
#SBATCH --error=logs/slurm_lighton_2stage_v2_s1_%j.err
#SBATCH --time=24:00:00

set -euo pipefail

VARIANT="${1:-v2a_replay}"   # v2a_replay | v2b_short1500
SEED="${2:-42}"

cd /home/lucas.ocunha/sci-image-markdown

source .venv/bin/activate
export HF_HOME="/media/ssd2/lucas.ocunha/.cache/huggingface"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1
export PYTHONPATH=.

DATA_ROOT=/media/ssd2/datasets/sci-image-markdown-data
CFG="configs/training/train_lightonocr_3_4b_2stage_${VARIANT}_s1.yaml"
RUN_ID="lightonocr_3_4b_2stage_${VARIANT}_s1"
OUT_DIR="$DATA_ROOT/outputs/$RUN_ID"
mkdir -p "$OUT_DIR" logs

echo "=========================================================="
echo "=== [STAGE 1] 2-Stage ${VARIANT} | SEED=${SEED} ==="
echo "Data/Hora: $(date) | Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "=========================================================="

python -u train.py \
  --config "$CFG" \
  --seed "$SEED" \
  --output-dir "$OUT_DIR" 2>&1 | tee "logs/train_${RUN_ID}.log"

echo "=== Stage 1 (${VARIANT}) Completed Successfully ($(date)) ==="
echo "Saved adapter: $OUT_DIR/final_adapter"
