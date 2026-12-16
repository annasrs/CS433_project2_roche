#!/bin/bash
#SBATCH --job-name=roche_npe
#SBATCH --account=cs-433
#SBATCH --partition=academic
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=6G
#SBATCH --time=01:00:00
#SBATCH --array=0-34
#SBATCH --output=/scratch/%u/roche_npe/logs/%x-%A_%a.out
# NPE in place of BO on the same 35 runs as jobs/run_bo.sbatch: the 3 inferred GRNs, no edges, and each
# inferred GRN with shuffled edges, x 5 splits. About 12 min and 12 GB per task.
GRNS=(perturbed_de ridge regdiffusion none perturbed_de ridge regdiffusion)
SHUFFLE=("" "" "" "" --shuffle --shuffle --shuffle)
i=$((SLURM_ARRAY_TASK_ID % 7))
split=$((SLURM_ARRAY_TASK_ID / 7))
cd "${SLURM_SUBMIT_DIR}"
.venv/bin/python -W ignore -u src/scripts/run_npe.py --grn "${GRNS[$i]}" ${SHUFFLE[$i]} --split "${split}" \
    --n-jobs "${SLURM_CPUS_PER_TASK}" --out "/scratch/${USER}/roche_npe" "$@"
