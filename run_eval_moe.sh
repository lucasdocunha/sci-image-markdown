#!/bin/bash
#SBATCH --job-name=ev-q25vl-moe
#SBATCH --partition=dev
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=26G
#SBATCH --output=logs/eval_moe_%j.out
#SBATCH --error=logs/eval_moe_%j.err
#SBATCH --time=06:00:00

# usage: sbatch run_eval_moe.sh <TRAIN_DATASET> [TEST_DATASET]
# TRAIN_DATASET picks the adapter in outputs/checkpoints/moe_<TRAIN_DATASET>/final_adapter
# TEST_DATASET: processed (default), augmented, synthetic, syntheticHard
set -euo pipefail
TRAIN_DATASET=$1
TEST_DATASET=${2:-processed}
ADAPTER=outputs/checkpoints/moe_$TRAIN_DATASET/final_adapter
OUT=outputs/eval_results/moe_${TRAIN_DATASET}_on_$TEST_DATASET

cd $HOME/masters/sci-image-markdown
source .venv/bin/activate
export HF_HOME=$PWD/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
mkdir -p logs "$OUT"

echo "=========================================="
echo "Avaliação MoE iniciada em: $(date)"
echo "Host: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID:-N/A}"
echo "GPU alocada: ${CUDA_VISIBLE_DEVICES:-Nenhuma}"
echo "Adapter: $ADAPTER"
echo "Teste: $TEST_DATASET"
echo "=========================================="

python -u evaluate_moe.py \
    --adapter-path "$ADAPTER" \
    --dataset "$TEST_DATASET" \
    --output-dir "$OUT" 2>&1 | tee "logs/eval_moe_${TRAIN_DATASET}_on_$TEST_DATASET.log"

echo "=========================================="
echo "Job finalizado com sucesso em: $(date)"
echo "=========================================="
