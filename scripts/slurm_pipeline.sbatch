#!/usr/bin/env bash
#SBATCH --job-name=tavo
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a40|a100|l40s|v100
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-12:00:00
#SBATCH --output=tavo_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 NUMEXPR_MAX_THREADS=8
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
bash scripts/run_pipeline.sh "${1:?config}" "${2:?output}" "${3:?budget}" "${4:?stage: warmup, evidence, search, or train}"
