import argparse
import contextlib
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed

from roche import data, metrics, optimize, sergio
from roche.grn import GRN

log = logging.getLogger("run_bo")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grn", required=True, choices=["perturbed_de", "ridge", "regdiffusion", "none"])
    p.add_argument("--shuffle", action="store_true",
                   help="Null baseline: move the inferred network onto randomly chosen panel genes.")
    p.add_argument("--objective", default="c2st_gain", choices=optimize.OBJECTIVES)
    p.add_argument("--sampler", default="tpe", choices=optimize.SAMPLERS,
                   help="tpe = Bayesian optimization; random = random-search baseline (same budget).")
    p.add_argument("--split", type=int, default=0, help="Fit/held-out split seed.")
    p.add_argument("--n-trials", type=int, default=80)
    p.add_argument("--opt-seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--sim-seeds", type=int, nargs="+", default=[0, 10, 20], help="Seeds per BO trial.")
    p.add_argument("--eval-seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5], help="Held-out evaluation.")
    p.add_argument("--n-startup-trials", type=int, default=10)
    p.add_argument("--n-hvg", type=int, default=500)
    p.add_argument("--regdiffusion-steps", type=int, default=250)
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tag", default="")
    return p.parse_args()


def infer_grn(name: str, fit: "data.ad.AnnData", regulators: set[str], steps: int) -> GRN:
    if name == "none":
        return GRN(graph=nx.DiGraph(), method="none")
    if name == "perturbed_de":
        return GRN.from_perturbed_de(fit, regulators=sorted(regulators))
    if name == "ridge":
        return GRN.from_ridge(fit, regulators=sorted(regulators))
    # layer=None: train on the normalized log data in `X`, as for the reported BO results.
    return GRN.from_regdiffusion(fit, regulators=sorted(regulators), pert_col="pert",
                                 n_steps=steps, max_edges=2000, layer=None)


def shuffled(grn: GRN, panel: list[str], seed: int) -> GRN:
    """Same network (edges, signs, strengths, degrees) on randomly chosen panel genes.

    Relabelling nodes keeps the graph a DAG; only which genes the edges connect is random.
    """
    nodes = list(grn.graph.nodes())
    new = np.random.default_rng(seed).choice(panel, len(nodes), replace=False)
    graph = nx.relabel_nodes(grn.graph, dict(zip(nodes, map(str, new))), copy=True)
    return GRN(graph=graph, method=f"{grn.method}_shuffled")


def main() -> None:
    args = parse_args()
    if args.shuffle and args.grn == "none":
        raise SystemExit("--shuffle needs a network to shuffle.")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", force=True)
    logging.getLogger("roche.sergio").setLevel(logging.WARNING)
    t0 = time.time()

    arm = args.grn + ("_shuffled" if args.shuffle else "") + ("_random" if args.sampler == "random" else "")
    run_dir = args.out.resolve() / f"{datetime.now():%Y%m%d-%H%M%S}_{arm}_split{args.split}{args.tag}"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps({**vars(args), "out": str(args.out)}, indent=2))

    # 1. Data and split.
    adata, _ = data.prep_norman2019(n_hvg=args.n_hvg)
    split_col = data.add_splits(adata, [args.split])[0]
    fit_cells, held_cells = data.fit_held(adata, split_col)
    regulators = set(adata.var_names) & set(data.load_human_TF_list())
    log.info("data %s, fit %d / held %d cells, %d regulators", adata.shape, fit_cells.n_obs,
             held_cells.n_obs, len(regulators))

    # 2. GRN from the fit half only.
    # RegDiffusion writes result_logs/<date>/ in the cwd; array tasks sharing a cwd race on it.
    with contextlib.chdir(run_dir):
        grn = infer_grn(args.grn, fit_cells, regulators, args.regdiffusion_steps)
    if args.shuffle:
        grn = shuffled(grn, list(adata.var_names), seed=args.split)
    pd.DataFrame([(u, v, a["k"]) for u, v, a in grn.graph.edges(data=True)],
                 columns=["source", "target", "k"]).to_csv(run_dir / "grn_edges.csv", index=False)
    genes = [str(g) for g in adata.var_names]
    log.info("GRN %s: %d genes, %d edges, %d master regulators; scoring %d genes", args.grn,
             grn.graph.number_of_nodes(), grn.graph.number_of_edges(), len(grn.roots()), len(genes))

    # 3. Control cells, raw counts, on the scored genes.
    def control_counts(a):
        c = a[(a.obs["pert"] == "control").to_numpy(), genes]
        return sp.csr_matrix(c.layers["counts"], dtype=np.float64)

    fit, held = control_counts(fit_cells), control_counts(held_cells)
    all_ctrl = control_counts(adata)
    del adata, fit_cells, held_cells
    means = dict(zip(genes, np.asarray(fit.mean(0)).ravel()))
    library = sergio.TechnicalNoise.from_counts(fit)
    floor = metrics.compare_floor(all_ctrl, list(range(10)), [0, 10], n_jobs=args.n_jobs)
    wfloor = metrics.wasserstein_floor(all_ctrl, list(range(10)), [0, 10], n_jobs=args.n_jobs)
    (run_dir / "floors.json").write_text(json.dumps({"handcrafted": floor, "wasserstein": wfloor}, indent=2))
    log.info("control fit %d / held %d cells; library mu=%.2f sigma=%.2f", fit.shape[0], held.shape[0],
             library.library_mu, library.library_sigma)

    # 4. BO per optimizer seed, in parallel, against the control fit half.
    def one_bo(opt_seed: int) -> pd.DataFrame:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", force=True)
        logging.getLogger("roche.sergio").setLevel(logging.WARNING)
        evaluate = optimize.make_evaluate(grn, fit, genes, means, library, floor, wfloor,
                                          sim_seeds=args.sim_seeds, hidden_drivers=True)
        df = optimize.run_bo(evaluate, args.objective, args.n_trials, opt_seed,
                             n_startup_trials=args.n_startup_trials, sampler=args.sampler)
        return df.assign(opt_seed=opt_seed)

    trials = pd.concat(Parallel(n_jobs=min(args.n_jobs, len(args.opt_seeds)), max_nbytes=None)(
        delayed(one_bo)(s) for s in args.opt_seeds))
    trials.to_csv(run_dir / "trials.csv", index=False)

    # 5. Held-out evaluation with new seeds: start and each optimizer seed's optimum.
    candidates = {"start": sergio.SimParams()}
    for s, df in trials.groupby("opt_seed"):
        candidates[f"bo_seed{s}"] = optimize.best_params(df)
    (run_dir / "optima.json").write_text(json.dumps(
        {k: {d: getattr(p, d) for d in sergio.SEARCH_SPACE} for k, p in candidates.items()}, indent=2))

    def one_eval(label: str, params: sergio.SimParams, seed: int) -> dict:
        logging.getLogger("roche.sergio").setLevel(logging.WARNING)
        ev = optimize.make_evaluate(grn, held, genes, means, library, floor, wfloor,
                                    sim_seeds=[seed], hidden_drivers=True)
        return {"candidate": label, "seed": seed, **ev(params)}

    rows = Parallel(n_jobs=args.n_jobs, max_nbytes=None)(
        delayed(one_eval)(lab, p, s) for lab, p in candidates.items() for s in args.eval_seeds)
    ev = pd.DataFrame(rows)
    ev.to_csv(run_dir / "eval_held.csv", index=False)

    cols = ["c2st_gain", "c2st_auc", "wasserstein", "handcrafted"]
    g = ev.groupby("candidate", sort=False)[cols]
    summary = g.mean().round(3).astype(str) + " ± " + g.std(ddof=1).fillna(0).round(3).astype(str)
    log.info("held-out evaluation (mean ± SD over seeds %s):\n%s", args.eval_seeds, summary.to_string())
    log.info("done in %.1f min: %s", (time.time() - t0) / 60, run_dir)


if __name__ == "__main__":
    main()
