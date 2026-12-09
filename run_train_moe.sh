#!/bin/bash
#SBATCH --job-name=tr-q25vl-moe
#SBATCH --partition=dev
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=26G
#SBATCH --output=logs/train_moe_%j.out
#SBATCH --error=logs/train_moe_%j.err
#SBATCH --time=12:00:00

# usage: sbatch run_train_moe.sh [DATASET]
# DATASET: processed (default), augmented, synthetic, syntheticHard, synthetic_two_graphics
set -euo pipefail
DATASET=${1:-processed}

cd $HOME/masters/sci-image-markdown
source .venv/bin/activate
export HF_HOME=$PWD/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
mkdir -p logs outputs/checkpoints

echo "=========================================="
echo "Treino MoE iniciado em: $(date)"
echo "Host: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID:-N/A}"
echo "GPU alocada: ${CUDA_VISIBLE_DEVICES:-Nenhuma}"
echo "Dataset: $DATASET"
echo "=========================================="

python -u train_moe.py --dataset "$DATASET" 2>&1 | tee "logs/train_moe_$DATASET.log"

echo "=========================================="
echo "Job finalizado com sucesso em: $(date)"
echo "=========================================="
