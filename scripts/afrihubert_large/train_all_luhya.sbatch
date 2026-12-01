#!/bin/bash
#SBATCH --job-name=afrihubert-large-luhya-all
#SBATCH --partition=long
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=250G
#SBATCH --time=72:00:00
#SBATCH --output=logs/afrihubert-large-luhya-all-%j.out
#SBATCH --error=logs/afrihubert-large-luhya-all-%j.err

set -euo pipefail

cd ~/low-resource-asr-benchmark
source /home/mila/a/ahomagnr/venvs/asr-benchmark-clean/bin/activate
export LD_LIBRARY_PATH="/cvmfs/ai.mila.quebec/apps/x86_64/debian/anaconda/3/lib:${LD_LIBRARY_PATH:-}"

export HF_HOME="/network/scratch/a/ahomagnr/huggingface_cache"
mkdir -p "$HF_HOME"
export HF_DATASETS_CACHE="${SLURM_TMPDIR}/hf_cache_datasets"
mkdir -p "$HF_DATASETS_CACHE"
trap 'rm -rf "$HF_DATASETS_CACHE"' EXIT

export OMP_NUM_THREADS=2
export PYTHONUNBUFFERED=1
export NCCL_DEBUG=WARN

DATASET="/network/scratch/a/ahomagnr/DDD/DDD-Kenya-Combined-ASR/luhya"
OUTPUT="/network/scratch/a/ahomagnr/low-resource-asr-benchmark/outputs/afrihubert_large/all_luhya/run_001"

mkdir -p "$OUTPUT"

torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node=1 \
    -m src.finetuning.afrihubert_train \
    --config configs/afrihubert_large_all.yaml \
    --dataset-name "$DATASET" \
    --number-of-epochs 6 \
    --output-dir "$OUTPUT"
