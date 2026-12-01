#!/bin/bash
#SBATCH --job-name=mms-somali-agriculture
#SBATCH --partition=long
#SBATCH --constraint=turing
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/mms-somali-%j.out
#SBATCH --error=logs/mms-somali-%j.err

set -euo pipefail

cd ~/low-resource-asr-benchmark

source /home/mila/a/ahomagnr/venvs/asr-benchmark-clean/bin/activate
export LD_LIBRARY_PATH="/cvmfs/ai.mila.quebec/apps/x86_64/debian/anaconda/3/lib:${LD_LIBRARY_PATH:-}"

export OMP_NUM_THREADS=2
export PYTHONUNBUFFERED=1
export NCCL_DEBUG=WARN

export HF_HOME="/network/scratch/a/ahomagnr/huggingface_cache"
export HF_DATASETS_CACHE="${SLURM_TMPDIR}/hf_cache_datasets"
export HF_HUB_CACHE=$HF_HOME/hub
export TMPDIR=/network/scratch/a/ahomagnr/tmp

mkdir -p "$HF_DATASETS_CACHE" "$HF_HUB_CACHE" "$TMPDIR"
trap 'rm -rf "$HF_DATASETS_CACHE"' EXIT
mkdir -p logs

OUTPUT="/network/scratch/a/ahomagnr/low-resource-asr-benchmark/outputs/mms/agriculture/somali/run_001"
mkdir -p "$OUTPUT"

echo "=== MMS-1B Somali AGRICULTURE ==="
echo "Date: $(date)"
echo "Node: $(hostname)"

nvidia-smi

torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node=1 \
    -m src.finetuning.mms_train \
    --config configs/mms.yaml \
    --dataset-name "/network/scratch/a/ahomagnr/DDD/DDD-Kenya-Agriculture" \
    --dataset-config somali \
    --target-adapter-lang so \
    --output-dir "$OUTPUT"

echo "Training completed: $(date)"
