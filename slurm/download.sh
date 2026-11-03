#!/bin/bash
#SBATCH --job-name=dryad_download
#SBATCH --output=logs/dryad_%j.out
#SBATCH --error=logs/dryad_%j.err
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

# ==========================================
# DRYAD DOWNLOAD JOB
# ==========================================

echo "===================================="
echo "Dryad download started"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Date: $(date)"
echo "===================================="

# Go to project directory
cd /home/seres/CS433_project2_roche

# Activate Conda environment
source /home/seres/miniconda3/etc/profile.d/conda.sh
conda activate download

# Check available disk space
df -h .

# Run downloader
python scripts/data_loader.py

EXIT_CODE=$?

echo "===================================="
echo "Download finished"
echo "Exit code: $EXIT_CODE"
echo "Date: $(date)"
echo "===================================="

exit $EXIT_CODE
