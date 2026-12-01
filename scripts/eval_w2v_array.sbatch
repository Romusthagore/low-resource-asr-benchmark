#!/bin/bash
#SBATCH --job-name=eval-w2v
#SBATCH --partition=long
#SBATCH --constraint=turing
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/eval-w2v-%A_%a.out
#SBATCH --error=logs/eval-w2v-%A_%a.err
set -euo pipefail
cd ~/low-resource-asr-benchmark
source /home/mila/a/ahomagnr/venvs/asr-benchmark-clean/bin/activate
export LD_LIBRARY_PATH="/cvmfs/ai.mila.quebec/apps/x86_64/debian/anaconda/3/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME=/network/scratch/a/ahomagnr/hf_cache
export HF_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE="${SLURM_TMPDIR}/hf_cache_datasets"
mkdir -p "$HF_DATASETS_CACHE" "$HF_HUB_CACHE"
trap 'rm -rf "$HF_DATASETS_CACHE"' EXIT
export OMP_NUM_THREADS=2
export PYTHONUNBUFFERED=1
LIST="$1"
shift
read -r DOMAIN LNG RUN <<< "$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$LIST")"
echo "$DOMAIN $LNG $RUN"
python -m src.evaluation.w2v_bert_cross_domain_eval --train-domain "$DOMAIN" --lang "$LNG" --run "$RUN" "$@"
