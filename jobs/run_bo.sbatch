#!/bin/bash
#SBATCH --job-name=roche_bo
#SBATCH --account=cs-433
#SBATCH --partition=academic
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=6G
#SBATCH --time=05:00:00
#SBATCH --array=0-34
#SBATCH --output=/scratch/%u/roche_bo/logs/%x-%A_%a.out
# full 575-gene panel with drivers to avoid random initial setup. Runs for the 3 inferred GRNs, no edges, and each
# inferred GRN with shuffled edges(null baselines).
# Random-search baseline for BO (same budget), on the 3 inferred GRNs x 5 splits:
#   sbatch --array=0-2,7-9,14-16,21-23,28-30 jobs/run_bo.sbatch --sampler random
GRNS=(perturbed_de ridge regdiffusion none perturbed_de ridge regdiffusion)
SHUFFLE=("" "" "" "" --shuffle --shuffle --shuffle)
i=$((SLURM_ARRAY_TASK_ID % 7))
split=$((SLURM_ARRAY_TASK_ID / 7))
cd "${SLURM_SUBMIT_DIR}"
.venv/bin/python -W ignore -u src/scripts/run_bo.py --grn "${GRNS[$i]}" ${SHUFFLE[$i]} --split "${split}" \
    --n-jobs "${SLURM_CPUS_PER_TASK}" --out "/scratch/${USER}/roche_bo" "$@"
