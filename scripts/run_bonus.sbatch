#!/usr/bin/env bash
#SBATCH --job-name=ai_bonus
#SBATCH --partition=A800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --output=/data2/group_王翔/xjh/projects/ai/logs/%x-%j.out
#SBATCH --error=/data2/group_王翔/xjh/projects/ai/logs/%x-%j.err

set -euo pipefail
ROOT=/data2/group_王翔/xjh/projects/ai
ENV=$ROOT/.conda/exp2
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export MPLBACKEND=Agg
export TOKENIZERS_PARALLELISM=false
cd "$ROOT/bonus"
conda run --no-capture-output -p "$ENV" jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=172800 01_sft.ipynb
conda run --no-capture-output -p "$ENV" jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=172800 02_kd.ipynb
conda run --no-capture-output -p "$ENV" jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=172800 03_summary.ipynb
