# Can parameter tuning and inferred networks make scRNA-seq simulations realistic?

We test whether the single-cell simulator SERGIO, driven by a gene regulatory network (GRN)
inferred from real data, can produce cells that look like real ones. All experiments use the
Norman 2019 Perturb-seq dataset; realism is evaluated on its control cells. For each setting we:

1. split all cells (stratified by condition) into a **fit half** and a **held-out half** (5 splits);
2. infer a GRN on the fit half (all cells, including perturbations: perturbation DE, Ridge, or
   RegDiffusion), or use no edges, or the same network moved onto random genes (shuffled null control);
3. tune SERGIO's 6 global parameters on the fit-half control cells (dropout disabled and
   `outlier_mu = 0` in the main runs), with **Bayesian optimization** (TPE), random search at the
   same budget, or **neural posterior estimation** (NPE, simulation-based inference);
4. score the tuned simulator on the held-out control cells with new simulation seeds, using a
   classifier two-sample test (c2st), Wasserstein distances, and 7 summary statistics. The last two
   are divided by their value for real vs. real cells, so 1 means as close as two halves of real data.

**Splatter**, with parameters estimated from the fit half, is scored the same way as an external
baseline.

All outputs behind the report are in [`results/`](results/), so the tables can be rebuilt
without rerunning anything.

## Setup

Needs [uv](https://docs.astral.sh/uv/) and Python 3.14; versions are pinned in `uv.lock`.

```bash
uv sync --extra cpu      # CPU only (what we used)
uv sync --extra cu130    # or: with an NVIDIA GPU (CUDA 13.0)
```

Scripts are run with `uv run python ...` (or `.venv/bin/python ...`).

**Splatter baseline only:** R >= 4.4 with the Bioconductor package `splatter`, installed in
`~/R/library`:

```r
install.packages("BiocManager"); BiocManager::install("splatter", lib = "~/R/library")
```

`run_splatter.py` calls `module load gcc/13.2.0 r/4.4.0` (EPFL SCITAS). On another machine,
remove that part of the command in `run_splatter.py` and make sure `Rscript` is on the `PATH`.

## Data

- **Norman 2019** (raw counts, about 1.6 GB) is downloaded automatically by
  [pertpy](https://pertpy.readthedocs.io) (`pertpy.data.norman_2019_raw`) to
  `data/raw/norman_2019_raw.h5ad` the first time any script runs. Preprocessing
  (`roche.data.prep_norman2019`: gene symbols, perturbation labels, normalization, the panel of
  500 HVGs plus all perturbed genes = 575 genes) is cached in `.cache/`.
- **Human transcription factor list** (`data/raw/allTFs_hg38.txt`, from
  [Aerts lab / pySCENIC resources](https://resources.aertslab.org/cistarget/tf_lists/allTFs_hg38.txt)):
  included in the repository. It restricts GRN regulators to TFs.

## Code organization

```
src/roche/            the package (installed by uv sync)
  data.py             download, preprocessing, gene panel, fit/held-out splits (stratified)
  grn.py              GRN inference: perturbation DE, Ridge, RegDiffusion; DAG and edge strengths
  sergio.py           SERGIO wrapper: calibrated to real gene means, hidden drivers, technical noise
                      fitted to real library sizes, SimParams and the search space
  metrics.py          c2st, Wasserstein (per gene and sliced in PCA space), 7 summary statistics,
                      real-vs-real floors
  optimize.py         evaluate(params) -> metrics; Bayesian optimization / random search (Optuna)
  sbi.py, sbi_plot.py summary statistics and plots for simulation-based inference
  sim.py              simulation helpers used by the exploratory SBI pipeline
src/scripts/          one script per experiment (below)
jobs/                 Slurm array jobs for the EPFL cluster (7 settings x 5 splits = 35 tasks)
notebook/             marimo notebooks used during development (demo.py: walkthrough of SERGIO)
results/              outputs of the reported runs (see Results)
```

## Reproducing the experiments

Each run is one setting × one split and writes a folder `<out>/<timestamp>_<setting>_split<k><tag>/`.
Settings: `--grn {perturbed_de,ridge,regdiffusion,none}` (`none` = no edges), plus `--shuffle` for
the null control. Use one `--tag` per experiment so results do not mix; the tags below are the ones
in the report. All seeds are fixed (splits, simulations, optimizers, evaluation). Reruns give
exactly the same numbers with the environment of `uv.lock`, the CPU-only install
(`uv sync --extra cpu`) and 4 CPUs per run, as in `jobs/*.sbatch`; this is how we checked it. A
different number of CPUs or other hardware can change the last decimal places. With the GPU install,
RegDiffusion trains on the GPU when one is available and can give a slightly different network, so
the RegDiffusion results can differ more.

The `jobs/*.sbatch` scripts run all 35 setting × split combinations on the EPFL cluster (account
`cs-433`, outputs in `/scratch/$USER/`); arguments after the script name are passed on to the
Python script. Without Slurm, run the Python commands directly, one per setting and split.

### 1. Bayesian optimization (main results) — `run_bo.py`

80 trials per optimizer seed, 3 optimizer seeds, each trial scored on 3 simulation seeds against
the fit half (per-trial metrics are written to `trials.csv`, including the random-search vs. TPE
comparison). Then the start point and each seed's optimum are scored on the held-out half with
5 new seeds. Up to about 1.5 h per run on 4 CPUs.

```bash
# one run
uv run python src/scripts/run_bo.py --grn ridge --split 0 --out runs/bo --tag _fixed

# all runs (Slurm)
sbatch jobs/run_bo.sbatch --tag _fixed                                   # BO, c2st objective
sbatch --array=0-2,7-9,14-16,21-23,28-30 jobs/run_bo.sbatch \
       --sampler random --tag _fixed                                     # random search baseline
sbatch jobs/run_bo.sbatch --objective wasserstein --tag _wass            # robustness: other objective
```

| `--objective` | What BO minimizes |
|---|---|
| `c2st_gain` (default) | information gain of a classifier separating real from simulated cells (0 = indistinguishable) |
| `wasserstein` | Wasserstein distances (per gene and sliced in PCA space), divided by the real-vs-real floor |
| `handcrafted` | mean of the 7 summary statistics, divided by the real-vs-real floor |

Every run reports all metrics on the held-out half, whatever the objective.

### 2. Splatter baseline — `run_splatter.py`

Splatter estimates its parameters from the fit half (`splatEstimate`, defaults) and is scored on
the held-out half with the same metrics, floors and seeds as BO. Its genes are interchangeable, so
simulated genes are assigned to real genes by rank of mean expression. It needs one finished BO run
to reuse the floors (identical for every run).

```bash
uv run python src/scripts/run_splatter.py --splits 0 1 2 3 4 \
    --floors-from runs/bo --out runs/bo --tag _fixed
```

### 3. Neural posterior estimation — `run_npe.py`

Same data, networks, simulator and held-out evaluation as BO; only the parameter choice differs.
800 prior simulations of 500 cells, summarized by 30 statistics, train a neural spline flow (3 NPE
seeds). The MAP of the posterior given the real statistics is scored on the held-out half. About
12 min per run.

```bash
uv run python src/scripts/run_npe.py --grn ridge --split 0 --out runs/npe

sbatch jobs/run_npe.sbatch                                   # SERGIO parameters only
sbatch jobs/run_npe.sbatch --include-dropout --tag _dropout  # also infer technical dropout
```

### 4. Tables and figures

```bash
# Tables: start vs tuned (with Splatter as a baseline row), and BO vs NPE
uv run python src/scripts/make_table.py --runs runs/bo --tag _fixed --out figures/fixed \
    --npe-runs runs/npe --npe-tag ""
# Table: start vs tuned with the Wasserstein distance as the BO objective
uv run python src/scripts/make_table.py --runs runs/bo --tag _wass --out figures/wass
# NPE diagnostics: side-by-side PCA coverage, training curves, and unified 2x2 PPC
# (reads Norman 2019 for the PPC; pass --skip-ppc to skip simulation)
uv run python src/scripts/npe_figures.py --runs runs/npe --split 0 \
    --n-prior-draws 40 --out figures/npe
# GRN structural similarity (full panel, default vs. DE-matched edge counts; no splits)
uv run python src/scripts/grn_similarity.py --out figures/npe
```

`make_table.py` writes `table1_tuning.tex` and, with `--npe-runs`, `table_npe<npe-tag>.tex`, each
also as a Typst `.typ` file. Both runs of the script name their table `table1_tuning`, so give them
different `--out` folders. Point `--runs` / `--npe-runs` at `results/bo` / `results/npe` to rebuild
the tables and run `npe_figures.py` from the stored results (`npe_figures.py` without `--skip-ppc`
and `grn_similarity.py` still download or read the Norman 2019 dataset).

### Exploratory SBI pipeline

`src/scripts/deprecated/sbi_pipeline.py` (smaller panel, settings at the top of the file) and
`src/scripts/deprecated/run_sbi_benchmark.py` (standalone NPE benchmark, `--help` for options) were used to
develop the NPE approach. The results in the report come from `run_npe.py`.

## Results

`results/` holds the small outputs of every reported run, copied from the cluster by
`src/scripts/collect_results.py`, which also rebuilds the tables:

```
results/bo/<run>/    tags _fixed (BO, random search, Splatter) and _wass (Wasserstein objective)
  config.json        all arguments of the run
  grn_edges.csv      the inferred network (source, target, strength k)
  floors.json        real-vs-real floors of the metrics
  trials.csv         every BO trial: parameters and fit-half metrics
  optima.json        tuned parameters per optimizer seed (the "trained model")
  eval_held.csv      held-out scores per candidate and evaluation seed
  splatter/params.txt  Splatter's estimated parameters (Splatter runs)
results/npe/<run>/   tags "" and _dropout
  posterior.csv      posterior quantiles per parameter and NPE seed
  sims.json          simulation outcomes and the misspecification check
  npe_figure_inputs.pt  trained posterior networks, prior / posterior-predictive statistics,
                        loss curves (torch.load(..., weights_only=False))
  config.json, grn_edges.csv, floors.json, optima.json, eval_held.csv   as above
results/tables/      LaTeX (.tex) and Typst (.typ) tables built from the above (fixed/ and wass/)
```

To simulate with tuned parameters, pass a run's `optima.json` entry to `roche.sergio.SimParams` with the network in `grn_edges.csv` (see `run_bo.py`, step 5).
