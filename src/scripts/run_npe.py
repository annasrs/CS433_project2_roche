"""Neural posterior estimation (NPE) in place of BO, on exactly the BO benchmark.

Everything except the parameter-choice step is shared with `run_bo.py`: data, split, network
inference and shuffling, calibrated SERGIO with hidden drivers, floors, and the held-out
evaluation (`optimize.make_evaluate`, same eval seeds). The prior is `sergio.SEARCH_SPACE`
(log-uniform for log dimensions, `hill_n` uniform over its integers via +-0.5).

NPE: simulate `--n-sims` datasets of `--sim-cells` cells from the prior, summarize each with
the 30 statistics of `roche.sbi.summarize_counts`, train a neural spline flow (32 hidden,
3 transforms, 8 bins; lr 5e-4, batch 128) per sbi seed, and take the MAP of
`--n-posterior-samples` posterior samples as that seed's tuned parameters.

The real statistics are averaged over `--n-obs-subsamples` subsamples of the fit half with
`--sim-cells` cells each, because several statistics (e.g. correlation spread) depend on the
number of cells. Failed, negative and near-empty simulations are counted in `sims.json`,
with a misspecification check: the percentile of the real data's nearest-simulation distance
among the simulations' own nearest-neighbour distances (z-scored statistics).

Outputs in `<out>/<timestamp>_<arm>_split<k><tag>/`: config.json, grn_edges.csv, floors.json,
sims.json, npe_figure_inputs.pt (see step 7), posterior.csv (per sbi seed and parameter: 5/50/95% quantiles, mass within 5% of
each bound, in prior coordinates), optima.json, eval_held.csv (same columns as run_bo.py).

Usage (array job over 7 edge sets x 5 splits): sbatch jobs/run_npe.sbatch
"""

import argparse
import contextlib
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from joblib import Parallel, delayed
from sbi.inference import NPE
from sbi.neural_nets import posterior_nn
from sbi.utils import BoxUniform

from roche import data, metrics, optimize, sergio
from roche.sbi import summarize_counts
from run_bo import infer_grn, shuffled

log = logging.getLogger("run_npe")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grn", required=True, choices=["perturbed_de", "ridge", "regdiffusion", "none"])
    p.add_argument("--shuffle", action="store_true", help="Shuffle the inferred network (null control).")
    p.add_argument("--split", type=int, default=0, help="Fit/held-out split seed.")
    p.add_argument("--n-sims", type=int, default=800, help="Prior simulations.")
    p.add_argument("--sim-cells", type=int, default=500, help="Cells per prior simulation.")
    p.add_argument("--n-obs-subsamples", type=int, default=20,
                   help="Subsamples of the fit half (of --sim-cells cells) averaged for the real statistics.")
    p.add_argument("--sbi-seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--eval-seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5], help="Held-out evaluation.")
    p.add_argument("--n-posterior-samples", type=int, default=2000)
    p.add_argument("--n-ppc", type=int, default=100,
                   help="Posterior predictive simulations (for figures; drawn from the stored samples).")
    p.add_argument("--n-hvg", type=int, default=500)
    p.add_argument("--regdiffusion-steps", type=int, default=250)
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tag", default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.shuffle and args.grn == "none":
        raise SystemExit("--shuffle needs a network to shuffle.")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", force=True)
    logging.getLogger("roche.sergio").setLevel(logging.WARNING)
    torch.set_num_threads(args.n_jobs)
    t0 = time.time()

    arm = args.grn + ("_shuffled" if args.shuffle else "")
    run_dir = args.out.resolve() / f"{datetime.now():%Y%m%d-%H%M%S}_{arm}_split{args.split}{args.tag}"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps({**vars(args), "out": str(args.out)}, indent=2))

    # 1. Data, split, network, control counts, calibration inputs, floors: as in run_bo.py.
    adata, _ = data.prep_norman2019(n_hvg=args.n_hvg)
    split_col = data.add_splits(adata, [args.split])[0]
    fit_cells, held_cells = data.fit_held(adata, split_col)
    regulators = set(adata.var_names) & set(data.load_human_TF_list())
    # RegDiffusion writes result_logs/<date>/ in the cwd; array tasks sharing a cwd race on it.
    with contextlib.chdir(run_dir):
        grn = infer_grn(args.grn, fit_cells, regulators, args.regdiffusion_steps)
    if args.shuffle:
        grn = shuffled(grn, list(adata.var_names), seed=args.split)
    pd.DataFrame([(u, v, a["k"]) for u, v, a in grn.graph.edges(data=True)],
                 columns=["source", "target", "k"]).to_csv(run_dir / "grn_edges.csv", index=False)
    genes = [str(g) for g in adata.var_names]

    def control_counts(a):
        c = a[(a.obs["pert"] == "control").to_numpy(), genes]
        return sp.csr_matrix(c.layers["counts"], dtype=np.float64)

    fit, held, all_ctrl = control_counts(fit_cells), control_counts(held_cells), control_counts(adata)
    del adata, fit_cells, held_cells
    means = dict(zip(genes, np.asarray(fit.mean(0)).ravel()))
    library = sergio.TechnicalNoise.from_counts(fit)
    floor = metrics.compare_floor(all_ctrl, list(range(10)), [0, 10], n_jobs=args.n_jobs)
    wfloor = metrics.wasserstein_floor(all_ctrl, list(range(10)), [0, 10], n_jobs=args.n_jobs)
    (run_dir / "floors.json").write_text(json.dumps({"handcrafted": floor, "wasserstein": wfloor}, indent=2))
    log.info("%s split %d: %d edges, fit %d / held %d control cells (%.0f s)", arm, args.split,
             grn.graph.number_of_edges(), fit.shape[0], held.shape[0], time.time() - t0)

    # 2. Prior = BO search space, in transformed coordinates (ln for log dims, +-0.5 for integers).
    space = sergio.SEARCH_SPACE
    names = list(space)
    low = [d.low - 0.5 if d.integer else np.log(d.low) if d.log else d.low for d in space.values()]
    high = [d.high + 0.5 if d.integer else np.log(d.high) if d.log else d.high for d in space.values()]
    prior = BoxUniform(low=torch.tensor(low, dtype=torch.float32), high=torch.tensor(high, dtype=torch.float32))

    def decode(t) -> sergio.SimParams:
        ch = {}
        for v, (n, d) in zip(np.asarray(t, dtype=float), space.items()):
            ch[n] = float(np.clip(round(v), d.low, d.high)) if d.integer else float(np.exp(v) if d.log else v)
        return sergio.SimParams().updated(**ch)

    # 3. Prior simulations with the BO simulator, summarized with roche.sbi's statistics.
    torch.manual_seed(args.split)
    theta = prior.sample((args.n_sims,)).numpy()

    def one(i):
        try:
            X = np.asarray(sergio.simulate_with_params(
                grn, decode(theta[i]), n_cells=args.sim_cells, library=library, gene_means=means,
                genes=genes, hidden_drivers=True, seed=10_000 * args.split + i).X, dtype=np.float64)
        except Exception as e:  # noqa: BLE001  (counted and reported, not hidden)
            return i, "error", repr(e)
        if (X < 0).any():
            return i, "negative", None
        if (X == 0).mean() > 0.99:
            return i, "empty", None
        s = summarize_counts(X)
        return (i, "ok", s) if np.all(np.isfinite(s)) else (i, "nonfinite", None)

    res = Parallel(n_jobs=args.n_jobs)(delayed(one)(i) for i in range(args.n_sims))
    status = pd.Series([r[1] for r in res]).value_counts().to_dict()
    errors = [r[2] for r in res if r[1] == "error"][:3]
    log.info("simulations: %s %s (%.0f s)", status, errors, time.time() - t0)
    ok = [r for r in res if r[1] == "ok"]
    th = torch.tensor(np.stack([theta[i] for i, _, _ in ok]), dtype=torch.float32)
    xs = torch.tensor(np.stack([s for _, _, s in ok]), dtype=torch.float32)

    # 4. Real statistics at the simulations' cell count; misspecification check.
    rng = np.random.default_rng(1000 + args.split)
    obs = [summarize_counts(fit[np.sort(rng.choice(fit.shape[0], args.sim_cells, replace=False))].toarray())
           for _ in range(args.n_obs_subsamples)]
    x_obs = torch.tensor(np.mean(obs, axis=0), dtype=torch.float32)
    mu, sd = xs.mean(0), xs.std(0).clamp_min(1e-8)
    z = (xs - mu) / sd
    d_obs = torch.cdist(((x_obs - mu) / sd)[None], z)[0]
    dmat = torch.cdist(z, z)
    dmat.fill_diagonal_(float("inf"))
    nn_sim = dmat.min(1).values
    misspec = {"nn_dist_obs": float(d_obs.min()),
               "percentile_vs_sim_nn": float((nn_sim < d_obs.min()).float().mean())}

    # 5. NPE per sbi seed: MAP of posterior samples; posterior quantiles and mass near the bounds.
    candidates = {"start": sergio.SimParams()}
    post_rows = []
    nets, losses, all_smp = {}, {}, []
    for s in args.sbi_seeds:
        torch.manual_seed(s)
        est = posterior_nn(model="nsf", hidden_features=32, num_transforms=3, num_bins=8)
        inf = NPE(prior=prior, density_estimator=est, show_progress_bars=False)
        net = inf.append_simulations(th, xs).train(learning_rate=5e-4, training_batch_size=128)
        post = inf.build_posterior(net)
        smp = post.sample((args.n_posterior_samples,), x=x_obs, show_progress_bars=False)
        candidates[f"npe_seed{s}"] = decode(smp[int(post.log_prob(smp, x=x_obs).argmax())].numpy())
        a = smp.numpy()
        summ = getattr(inf, "summary", None) or getattr(inf, "_summary", None) or {}
        losses[s] = {k: [float(v) for v in summ.get(k, [])] for k in ("training_loss", "validation_loss")}
        nets[s] = net
        all_smp.append(a)
        for j, n in enumerate(names):
            width = high[j] - low[j]
            post_rows.append({"sbi_seed": s, "param": n, "q05": float(np.quantile(a[:, j], .05)),
                              "median": float(np.median(a[:, j])), "q95": float(np.quantile(a[:, j], .95)),
                              "low": low[j], "high": high[j],
                              "mass_near_low": float((a[:, j] < low[j] + 0.05 * width).mean()),
                              "mass_near_high": float((a[:, j] > high[j] - 0.05 * width).mean())})
    pd.DataFrame(post_rows).to_csv(run_dir / "posterior.csv", index=False)
    (run_dir / "optima.json").write_text(json.dumps(
        {k: {n: getattr(p, n) for n in names} for k, p in candidates.items()}, indent=2))
    (run_dir / "sims.json").write_text(json.dumps({"status": status, "errors": errors, **misspec}, indent=2))
    log.info("NPE done (%.0f s); optima %s", time.time() - t0,
             {k: {n: round(getattr(v, n), 3) for n in names} for k, v in candidates.items()})

    # 6. Held-out evaluation exactly as run_bo.py (same evaluate, held-out cells, eval seeds).
    def one_eval(label, params, seed):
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

    # 7. Figure inputs (after everything above, so the results do not depend on them): prior
    # statistics, real statistics, NPE loss curves, and posterior predictive statistics from
    # `--n-ppc` of the stored posterior samples (pooled over sbi seeds), on new simulation seeds.
    pool = np.concatenate(all_smp)
    pick = np.random.default_rng(2000 + args.split).choice(len(pool), args.n_ppc, replace=False)

    def one_ppc(j):
        X = np.asarray(sergio.simulate_with_params(
            grn, decode(pool[pick[j]]), n_cells=args.sim_cells, library=library, gene_means=means,
            genes=genes, hidden_drivers=True, seed=20_000 * (args.split + 1) + j).X, dtype=np.float64)
        return summarize_counts(np.clip(X, 0, None))

    x_ppc = np.stack(Parallel(n_jobs=args.n_jobs)(delayed(one_ppc)(j) for j in range(args.n_ppc)))
    torch.save({"theta": th, "x_prior": xs, "x_obs": x_obs, "x_ppc": torch.from_numpy(x_ppc).float(),
                "losses": losses, "nets": nets, "param_names": names},
               run_dir / "npe_figure_inputs.pt")
    log.info("done in %.1f min: %s", (time.time() - t0) / 60, run_dir)


if __name__ == "__main__":
    main()
