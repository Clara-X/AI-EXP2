#!/bin/bash
#SBATCH -J AI_LAB2_CPU
#SBATCH -o logs/AI_LAB2_CPU_%j.out
#SBATCH -e logs/AI_LAB2_CPU_%j.err
#SBATCH -p RTX4090
#SBATCH --qos=normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00

set -euo pipefail

ROOT=/data2/group_王翔/xjh/projects/ai
mkdir -p "$ROOT/logs" "$ROOT/results"

module load Anaconda3/2025.06 || true
source /opt/Software/Anaconda3/etc/profile.d/conda.sh

cd "$ROOT"
echo "========== CPU Job Info =========="
date
hostname

echo "========== Part 1: traditional ML experiments =========="
/opt/Software/Anaconda3/bin/python scripts/run_part1_experiments.py

# echo "========== Part 2: execute chapter 06 =========="
# cd "$ROOT/part_2/notebooks"
# python -c "import os, sys; sys.path.insert(0, os.path.abspath('..')); sys.path.insert(0, os.path.abspath('.')); from lab_utils import check_single_head, check_multi_head, check_mlp, check_block; from student_modules import SingleHeadAttention, MultiHeadAttention, MLP, Block; results = [check_single_head(SingleHeadAttention, n_embd=32, head_size=8, block_size=16), check_multi_head(MultiHeadAttention, n_embd=32, n_head=4, block_size=16), check_mlp(MLP, n_embd=32), check_block(Block, n_embd=32, n_head=4, block_size=16)]; print('ALL_CHECKS_PASSED=', all(results)); raise SystemExit(0 if all(results) else 1)"

# python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 00_overview.ipynb
# python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 01_tokenizer_embedding.ipynb
# python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 02_self_attention.ipynb
# python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 03_multi_head_attention.ipynb
# python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 04_ffn_mlp.ipynb
# python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 05_transformer_block.ipynb

# python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 06_assemble_and_generate.ipynb

echo "========== CPU Job Finished =========="
date
