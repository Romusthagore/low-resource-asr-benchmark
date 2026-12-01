#!/bin/bash
#SBATCH --job-name=build-all-somali
#SBATCH --partition=long
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/build-all-somali-%j.out
#SBATCH --error=logs/build-all-somali-%j.err

set -euo pipefail

cd ~/low-resource-asr-benchmark
source /home/mila/a/ahomagnr/venvs/asr-benchmark-clean/bin/activate

export HF_HOME="/network/scratch/a/ahomagnr/huggingface_cache"
mkdir -p "$HF_HOME"
export HF_DATASETS_CACHE="${SLURM_TMPDIR}/hf_cache_datasets"
mkdir -p "$HF_DATASETS_CACHE"
trap 'rm -rf "$HF_DATASETS_CACHE"' EXIT

export PYTHONUNBUFFERED=1

OUTPUT="/network/scratch/a/ahomagnr/DDD/DDD-Kenya-All/Somali"

python src/data/build_combined_dataset.py \
    --lang Somali \
    --output-dir "$OUTPUT"
