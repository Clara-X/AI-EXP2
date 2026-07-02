#!/usr/bin/env bash
#SBATCH --job-name=ai_part1
#SBATCH --partition=A800
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/data2/group_王翔/xjh/projects/ai/logs/%x-%j.out
#SBATCH --error=/data2/group_王翔/xjh/projects/ai/logs/%x-%j.err

set -euo pipefail
ROOT=/data2/group_王翔/xjh/projects/ai
cd "$ROOT"
/opt/Software/Anaconda3/bin/python scripts/run_part1_experiments.py
