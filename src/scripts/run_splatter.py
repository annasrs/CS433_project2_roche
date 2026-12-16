"""Splatter baseline, scored exactly like the SERGIO BO runs (run_bo.py).

Per split: Splatter estimates its parameters (splatEstimate, defaults) from the fit half's
control cells, simulates as many cells as the held-out half (one simulation per eval seed),
and each simulation is scored against the held-out half with the same metrics and floors.

Splat genes are exchangeable (gene means are drawn from a fitted Gamma distribution), so the
simulated genes are assigned to the real genes by rank of mean expression (highest simulated
mean -> highest real mean on the fit half). Without this, metrics that use gene identity
(c2st, per-gene Wasserstein) would compare unrelated genes.

Writes <out>/<timestamp>_splatter_split<k><tag>/ with config.json, eval_held.csv (candidate
"splatter"), an empty trials.csv, floors.json and splatter/params.txt, so make_figures.py picks
it up next to the SERGIO runs with the same --tag.

Needs R with splatter (module load gcc/13.2.0 r/4.4.0; library in ~/R/library).

Example:
    python src/scripts/run_splatter.py --splits 0 1 2 3 4 --floors-from /scratch/$USER/roche_bo \
        --out /scratch/$USER/roche_bo --tag _fixed
"""

import argparse
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp

from roche import data, metrics

R_SCRIPT = Path(__file__).with_name("splatter_sim.R")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--eval-seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5], help="As run_bo.py.")
    p.add_argument("--n-hvg", type=int, default=500)
    p.add_argument("--floors-from", type=Path, required=True,
                   help="Folder of run_bo.py runs: floors.json is reused (all control cells, fixed seeds: "
                        "identical for every run).")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tag", default="")
    return p.parse_args()


def match_genes(sim: sp.csr_matrix, sim_mean: np.ndarray, real_mean: np.ndarray) -> sp.csr_matrix:
    """Reorder simulated columns so the k-th highest simulated gene mean sits on the k-th highest real gene."""
    out = np.empty(len(real_mean), dtype=int)
    out[np.argsort(real_mean, kind="stable")] = np.argsort(sim_mean, kind="stable")
    return sim[:, out]


def main() -> None:
    args = parse_args()
    adata, _ = data.prep_norman2019(n_hvg=args.n_hvg)
    genes = [str(g) for g in adata.var_names]
    floors = next(args.floors_from.glob(f"*_split*{args.tag}/floors.json"))
    for split in args.splits:
        run_dir = args.out.resolve() / f"{datetime.now():%Y%m%d-%H%M%S}_splatter_split{split}{args.tag}"
        run_dir.mkdir(parents=True)
        (run_dir / "config.json").write_text(json.dumps(
            {"grn": "splatter", "shuffle": False, "sampler": "none", "objective": None, "split": split,
             "tag": args.tag, "n_hvg": args.n_hvg, "eval_seeds": args.eval_seeds,
             "gene_matching": "rank of mean expression (fit half)"}, indent=2))
        shutil.copy(floors, run_dir / "floors.json")
        fl = json.loads(floors.read_text())

        fit_cells, held_cells = data.fit_held(adata, data.add_splits(adata, [split])[0])
        ctrl = lambda a: sp.csr_matrix(a[(a.obs["pert"] == "control").to_numpy(), genes].layers["counts"],
                                       dtype=np.float64)
        fit, held = ctrl(fit_cells), ctrl(held_cells)
        real_mean = np.asarray(fit.mean(0)).ravel()

        work = run_dir / "splatter"
        work.mkdir()
        scipy.io.mmwrite(work / "fit_counts.mtx", fit.astype(np.int64))
        subprocess.run(["bash", "-lc", "module load gcc/13.2.0 r/4.4.0 && Rscript "
                        f"{R_SCRIPT} {work / 'fit_counts.mtx'} {held.shape[0]} {work} "
                        + " ".join(map(str, args.eval_seeds))], check=True)
        (work / "fit_counts.mtx").unlink()

        rows = []
        for s in args.eval_seeds:
            S = sp.csr_matrix(scipy.io.mmread(work / f"sim_{s}.mtx"), dtype=np.float64)
            S = match_genes(S, pd.read_csv(work / f"gene_mean_{s}.csv")["gene_mean"].to_numpy(), real_mean)
            rows.append({"candidate": "splatter", "seed": s,
                         **metrics.score(held, S, s, fl["handcrafted"], wass_floor=fl["wasserstein"])})
            (work / f"sim_{s}.mtx").unlink()
            print(f"split {split} seed {s}: c2st AUC {rows[-1]['c2st_auc']:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(run_dir / "eval_held.csv", index=False)
        pd.DataFrame(columns=["trial", "state", "objective", "opt_seed"]).to_csv(run_dir / "trials.csv", index=False)


if __name__ == "__main__":
    main()
