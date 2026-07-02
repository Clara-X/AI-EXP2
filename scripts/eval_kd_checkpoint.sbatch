#!/bin/bash
#SBATCH -J AI_KD_EVAL
#SBATCH -o logs/AI_KD_EVAL_%j.out
#SBATCH -e logs/AI_KD_EVAL_%j.err
#SBATCH -p A100
#SBATCH --qos=normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=04:00:00

set -euo pipefail
ROOT=/data2/group_王翔/xjh/projects/ai
ENV=$ROOT/.conda/exp2
CKPT=${1:-$ROOT/bonus/checkpoints/kd_step100.pt}
STEP=${2:-100}
module load cuda/12.9.1 || true
module load Anaconda3/2025.06 || true
source /opt/Software/Anaconda3/etc/profile.d/conda.sh
conda activate "$ENV"
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export MPLBACKEND=Agg
export TOKENIZERS_PARALLELISM=false
cd "$ROOT"
python scripts/eval_kd_checkpoint.py --ckpt "$CKPT" --step "$STEP"
