#!/bin/bash
#SBATCH --job-name=w2vbert-somali-agriculture
#SBATCH --partition=long
#SBATCH --constraint=turing
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=250G
#SBATCH --time=12:00:00
#SBATCH --output=logs/w2vbert-somali-%j.out
#SBATCH --error=logs/w2vbert-somali-%j.err

set -euo pipefail

cd ~/low-resource-asr-benchmark

source /home/mila/a/ahomagnr/venvs/asr-benchmark-clean/bin/activate
export LD_LIBRARY_PATH="/cvmfs/ai.mila.quebec/apps/x86_64/debian/anaconda/3/lib:${LD_LIBRARY_PATH:-}"

export OMP_NUM_THREADS=2
export PYTHONUNBUFFERED=1
export NCCL_DEBUG=WARN

export HF_HOME=/network/scratch/a/ahomagnr/hf_cache
export HF_DATASETS_CACHE="${SLURM_TMPDIR}/hf_cache_datasets"
export HF_HUB_CACHE=$HF_HOME/hub
export TMPDIR=/network/scratch/a/ahomagnr/tmp

mkdir -p "$HF_DATASETS_CACHE" "$HF_HUB_CACHE" "$TMPDIR"
trap 'rm -rf "$HF_DATASETS_CACHE"' EXIT

DATASET="/network/scratch/a/ahomagnr/DDD/DDD-Kenya-Agriculture/Somali"

OUTPUT="/network/scratch/a/ahomagnr/low-resource-asr-benchmark/outputs/w2v_bert/agriculture/somali/run_001"

mkdir -p "$OUTPUT"

echo "=== Wav2Vec2-BERT Somali AGRICULTURE ==="
echo "Date: $(date)"
echo "Node: $(hostname)"

nvidia-smi

torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node=1 \
    -m src.finetuning.w2v_bert_train \
    --config configs/w2v_bert.yaml \
    --dataset-name "$DATASET" \
    --output-dir "$OUTPUT"

echo "Training completed: $(date)"
