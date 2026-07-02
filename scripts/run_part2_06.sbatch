#!/usr/bin/env bash
#SBATCH --job-name=ai_part2_06
#SBATCH --partition=A800
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/data2/group_王翔/xjh/projects/ai/logs/%x-%j.out
#SBATCH --error=/data2/group_王翔/xjh/projects/ai/logs/%x-%j.err

set -euo pipefail
ROOT=/data2/group_王翔/xjh/projects/ai
ENV=$ROOT/.conda/exp2
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export MPLBACKEND=Agg
export TOKENIZERS_PARALLELISM=false
cd "$ROOT/part_2/notebooks"
conda run --no-capture-output -p "$ENV" jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 06_assemble_and_generate.ipynb
