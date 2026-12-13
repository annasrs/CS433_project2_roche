# CS433_project2_roche

Use `uv sync --extra cpu` if you don't have a GPU.

Or you can use `uv sync --extra cu130` if you have an NVIDIA GPU.

This project aims to benchmark existing single-cell RNA-seq simulators, such as Splatter, SERGIO, and dyngen, by evaluating how closely their simulated data resemble real experimental datasets by inputting different gene regulatory network. We will systematically compare simulated and real data across key statistical and biological properties, including gene expression distributions, gene–gene correlations, and cell population heterogeneity. The goal is to assess the realism of different simulation frameworks and identify their strengths and limitations in reproducing real single-cell transcriptomic data, by inputing differet gene regulatory neural network structure.

## Tuning SERGIO with Bayesian optimization

`src/scripts/run_bo.py` tunes SERGIO's 6 global parameters on half of the Norman 2019 control
cells (fit half) and scores the tuned simulator on the other half (held-out half) with new
simulation seeds. One run = one network setting x one split. Outputs go to
`<out>/<timestamp>_<setting>_split<k><tag>/` (`trials.csv`, `optima.json`, `eval_held.csv`, ...).

The BO objective is chosen with `--objective`:

| `--objective` | What BO minimizes |
|---|---|
| `c2st_gain` (default) | information gain of a classifier separating real from simulated cells (0 = indistinguishable) |
| `wasserstein` | Wasserstein distances (per gene and sliced in PCA space), divided by the real-vs-real floor |
| `handcrafted` | mean of 7 KS-type summary statistics, divided by the real-vs-real floor |

Whatever the objective, every run reports all metrics on the held-out half.

### One run (local)

```bash
# c2st objective, Ridge network, split 0
uv run python src/scripts/run_bo.py --grn ridge --split 0 --objective c2st_gain --out runs/

# Wasserstein objective, same setting
uv run python src/scripts/run_bo.py --grn ridge --split 0 --objective wasserstein --out runs/ --tag _wass
```

Other options: `--grn {perturbed_de,ridge,regdiffusion,none}` (`none` = no edges, every gene
independent), `--shuffle` (null control: the same network moved onto random genes),
`--sampler random` (random-search baseline with the same budget), `--n-trials` (default 80).
Use a different `--tag` per experiment so results do not mix.

### All settings on the cluster (Slurm)

`jobs/run_bo.sbatch` runs the 7 settings (DE, Ridge, RegDiffusion, no edges, and the 3 shuffled
networks) x 5 splits as a 35-task array; extra arguments are passed to `run_bo.py`:

```bash
# c2st objective (main results)
sbatch jobs/run_bo.sbatch --tag _fixed

# Wasserstein objective (robustness check)
sbatch jobs/run_bo.sbatch --objective wasserstein --tag _wass

# Random-search baseline, inferred networks only
sbatch --array=0-2,7-9,14-16,21-23,28-30 jobs/run_bo.sbatch --sampler random --tag _fixed
```
