"""SBI figures from run_npe.py outputs: side-by-side PCA coverage, training curves, and unified 2x2 PPC.

Reads `npe_figure_inputs.pt`, `config.json`, `grn_edges.csv`, and `optima.json` from `run_npe.py`
run folders (does not modify `roche/` or retrain any network).

Usage:
    python src/scripts/npe_figures.py --runs results/npe --split 0 --out figures/npe
"""

import argparse
import json
import logging
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
import seaborn as sns
import torch
from joblib import Parallel, delayed
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

from roche import data, sbi_plot, sergio
from roche.grn import GRN

LABELS: dict[str, str] = {
    "perturbed_de": "DE",
    "ridge": "Ridge",
    "regdiffusion": "RegDiffusion",
    "none": "No edges",
}
STAR_YELLOW = "#ffd60a"
log = logging.getLogger("npe_figures")


def latest_run(runs: Path, arm: str, split: int, tag: str) -> Path:
    found = sorted(runs.glob(f"*_{arm}_split{split}{tag}/npe_figure_inputs.pt"))
    if not found:
        raise FileNotFoundError(
            f"No run_npe.py output for {arm}, split {split}, tag {tag!r} in {runs}."
        )
    return found[-1].parent


def _to_np(arr: torch.Tensor | np.ndarray) -> np.ndarray:
    return arr.detach().cpu().numpy() if isinstance(arr, torch.Tensor) else np.asarray(arr)


def load_grn(edges_fp: Path, method: str) -> GRN:
    df = pd.read_csv(edges_fp)
    g = nx.DiGraph()
    for row in df.itertuples(index=False):
        g.add_edge(str(row.source), str(row.target), k=float(row.k), n=2.0)
    return GRN(graph=g, method=method)


def decode_params(vec: np.ndarray, param_names: Sequence[str]) -> sergio.SimParams:
    space = sergio.SEARCH_SPACE
    changes: dict[str, float] = {}
    for v, n in zip(np.asarray(vec, dtype=float), param_names, strict=True):
        d = space[n]
        changes[n] = (
            float(np.clip(round(v), d.low, d.high))
            if d.integer
            else float(np.exp(v) if d.log else v)
        )
    return sergio.SimParams().updated(**changes)


def _sim_counts_worker(
    tag: str,
    grn: GRN,
    params: sergio.SimParams,
    n_cells: int,
    library: sergio.TechnicalNoise,
    gene_means: Mapping[str, float],
    genes: list[str],
    seed: int,
    max_zero_frac: float = 0.99,
) -> tuple[str, np.ndarray | None]:
    """Top-level joblib worker simulating raw counts with safety checks."""
    logging.getLogger("roche.sergio").setLevel(logging.WARNING)
    try:
        ad_sim = sergio.simulate_with_params(
            grn,
            params,
            n_cells=n_cells,
            library=library,
            gene_means=gene_means,
            genes=genes,
            hidden_drivers=True,
            seed=seed,
        )
        counts = np.asarray(ad_sim.X, dtype=np.float32)
    except Exception:
        return tag, None
    if not np.isfinite(counts).all() or (counts < 0).any():
        return tag, None
    if float((counts == 0.0).mean()) > max_zero_frac:
        return tag, None
    return tag, counts


# ---------------------------------------------------------------------------
# 1. Side-by-side Prior vs. Posterior PCA coverage (no z-score heatmap)
# ---------------------------------------------------------------------------


def plot_coverage_pca_pair(
    x_prior_by_grn: Mapping[str, torch.Tensor | np.ndarray],
    x_ppc_by_grn: Mapping[str, torch.Tensor | np.ndarray],
    x_obs: torch.Tensor | np.ndarray,
    *,
    obs_label: str = "Real controls",
    palette: str = "tab10",
    figsize: tuple[float, float] = (11.2, 4.9),
) -> plt.Figure:
    """Left: Prior predictive PCA. Right: Posterior predictive projected onto the same PCA."""
    grn_names = list(x_prior_by_grn.keys())
    prior_np = {g: _to_np(x_prior_by_grn[g]).astype(np.float64) for g in grn_names}
    ppc_np = {g: _to_np(x_ppc_by_grn[g]).astype(np.float64) for g in grn_names}
    obs_vec = _to_np(x_obs).astype(np.float64).ravel()

    # Shared PCA basis fitted on pooled prior summary statistics.
    all_prior = np.vstack([prior_np[g] for g in grn_names])
    mu = all_prior.mean(axis=0)
    sd = np.where(all_prior.std(axis=0) > 1e-8, all_prior.std(axis=0), 1.0)
    z_prior_all = (all_prior - mu) / sd
    _, sv, vt = np.linalg.svd(z_prior_all, full_matrices=False)
    evr = (sv**2) / np.sum(sv**2)

    pcs_prior = {g: ((prior_np[g] - mu) / sd) @ vt[:2].T for g in grn_names}
    pcs_ppc = {g: ((ppc_np[g] - mu) / sd) @ vt[:2].T for g in grn_names}
    pcs_bg = z_prior_all @ vt[:2].T
    pcs_obs = ((obs_vec - mu) / sd) @ vt[:2].T

    colors = sns.color_palette(palette, n_colors=len(grn_names))
    color_map = dict(zip(grn_names, colors, strict=True))
    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(1, 2, figsize=figsize, sharex=True, sharey=True)

    # Left panel: Prior simulations colored by GRN.
    prior_pts = np.vstack([pcs_prior[g] for g in grn_names])
    prior_cols = [color_map[g] for g in grn_names for _ in range(len(pcs_prior[g]))]
    perm_p = rng.permutation(len(prior_pts))
    axes[0].scatter(
        prior_pts[perm_p, 0],
        prior_pts[perm_p, 1],
        c=[prior_cols[i] for i in perm_p],
        alpha=0.35,
        s=14,
        linewidths=0,
        zorder=2,
    )
    axes[0].set_title("Prior Predictive Coverage")

    # Right panel: Faint grey prior cloud + colored posterior predictive clouds & medians.
    axes[1].scatter(
        pcs_bg[:, 0], pcs_bg[:, 1], color="#c8c8c8", alpha=0.22, s=10, linewidths=0, zorder=1
    )
    ppc_pts = np.vstack([pcs_ppc[g] for g in grn_names])
    ppc_cols = [color_map[g] for g in grn_names for _ in range(len(pcs_ppc[g]))]
    perm_q = rng.permutation(len(ppc_pts))
    axes[1].scatter(
        ppc_pts[perm_q, 0],
        ppc_pts[perm_q, 1],
        c=[ppc_cols[i] for i in perm_q],
        alpha=0.58,
        s=22,
        linewidths=0,
        zorder=2,
    )
    for g in grn_names:
        med = np.median(pcs_ppc[g], axis=0)
        axes[1].scatter(
            med[0],
            med[1],
            color=color_map[g],
            marker="D",
            s=68,
            edgecolor="black",
            linewidths=0.9,
            zorder=5,
        )
    axes[1].set_title("Posterior vs. Prior Coverage")

    # Yellow "Real controls" star on both panels.
    for ax in axes:
        ax.scatter(
            pcs_obs[0],
            pcs_obs[1],
            color=STAR_YELLOW,
            marker="*",
            s=300,
            edgecolor="black",
            linewidths=1.0,
            zorder=8,
        )
        ax.set_xlabel(f"PC1 ({evr[0] * 100:.1f}%)")
        ax.grid(alpha=0.2)
        sns.despine(ax=ax)

    axes[0].set_ylabel(f"PC2 ({evr[1] * 100:.1f}%)")

    handles = [
        Line2D([], [], marker="o", ls="", color=color_map[g], ms=6.8, label=g)
        for g in grn_names
    ] + [
        Line2D([], [], marker="o", ls="", color="#bdbdbd", ms=6.0, label="Prior (background)"),
        Line2D(
            [],
            [],
            marker="D",
            ls="",
            color="white",
            markeredgecolor="black",
            ms=6.2,
            label="Posterior median",
        ),
        Line2D(
            [],
            [],
            marker="*",
            ls="",
            color=STAR_YELLOW,
            markeredgecolor="black",
            ms=11.5,
            label=obs_label,
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=4,
        frameon=False,
        fontsize=9.0,
    )
    fig.tight_layout(rect=(0.0, 0.12, 1.0, 1.0))
    return fig


# ---------------------------------------------------------------------------
# 2. Unified 2x2 PPC across all GRNs + pooled grey prior trajectories
# ---------------------------------------------------------------------------


def _raw_stats(counts: np.ndarray) -> dict[str, np.ndarray]:
    raw = np.asarray(counts, dtype=np.float64)
    log_x = np.log1p(raw)
    raw_mean = raw.mean(axis=0)
    raw_var = raw.var(axis=0)
    expressed = raw_mean > 1e-8
    log_fano = (
        np.log1p(raw_var[expressed] / raw_mean[expressed])
        if bool(expressed.any())
        else np.array([], dtype=np.float64)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.nan_to_num(np.corrcoef(log_x, rowvar=False), nan=0.0)
    tri = corr[np.triu_indices(corr.shape[0], k=1)]
    return {
        "mean": log_x.mean(axis=0),
        "var": log_x.var(axis=0),
        "zero_frac": (raw == 0.0).mean(axis=0),
        "corr": tri,
        "log_fano": log_fano,
    }


def _binned_median_curve(
    x: np.ndarray, y: np.ndarray, n_bins: int = 14
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(x)
    bins = [b for b in np.array_split(order, min(n_bins, max(3, len(x) // 18))) if len(b)]
    return (
        np.array([float(np.median(x[b])) for b in bins]),
        np.array([float(np.median(y[b])) for b in bins]),
    )


def _kde_on_grid(
    vals: np.ndarray,
    grid: np.ndarray,
    *,
    max_n: int = 15_000,
    rng: np.random.Generator | None = None,
) -> np.ndarray | None:
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size < 5 or float(np.std(v)) < 1e-8:
        return None
    if rng is not None and v.size > max_n:
        v = rng.choice(v, size=max_n, replace=False)
    return gaussian_kde(v)(grid)


def plot_ppc_unified(
    real_counts: np.ndarray,
    post_counts_by_grn: Mapping[str, np.ndarray],
    prior_counts_list: Sequence[np.ndarray],
    *,
    title: str,
    real_label: str = "Real (held-out controls)",
    palette: str = "tab10",
    seed: int = 0,
    show_real_points: bool = True,
    figsize: tuple[float, float] = (11.4, 8.6),
) -> plt.Figure:
    """Unified 2x2 PPC comparing all GRN posterior MAPs against pooled grey prior draws."""
    rng = np.random.default_rng(seed)
    grn_names = list(post_counts_by_grn.keys())
    colors = sns.color_palette(palette, n_colors=len(grn_names))
    color_map = dict(zip(grn_names, colors, strict=True))

    real_st = _raw_stats(real_counts)
    post_sts = {g: _raw_stats(post_counts_by_grn[g]) for g in grn_names}
    prior_sts = [_raw_stats(c) for c in prior_counts_list]

    rmx, rvy = _binned_median_curve(real_st["mean"], real_st["var"])
    _, rzy = _binned_median_curve(real_st["mean"], real_st["zero_frac"])
    post_mv = {g: _binned_median_curve(st["mean"], st["var"]) for g, st in post_sts.items()}
    post_mz = {g: _binned_median_curve(st["mean"], st["zero_frac"]) for g, st in post_sts.items()}

    # Shared KDE grids covering real + all GRN posteriors without extreme priors squashing them.
    corr_lo = min(
        -0.25,
        float(np.quantile(real_st["corr"], 0.005)) - 0.05,
        *(float(np.quantile(st["corr"], 0.005)) - 0.05 for st in post_sts.values()),
    )
    corr_hi = max(
        0.35,
        float(np.quantile(real_st["corr"], 0.995)) + 0.08,
        *(float(np.quantile(st["corr"], 0.995)) + 0.08 for st in post_sts.values()),
    )
    corr_grid = np.linspace(corr_lo, corr_hi, 260)

    fano_sources = [real_st["log_fano"], *(st["log_fano"] for st in post_sts.values())]
    fano_hi = max(
        2.0,
        *(float(np.quantile(arr, 0.995)) * 1.15 for arr in fano_sources if arr.size > 0),
    )
    fano_grid = np.linspace(0.0, fano_hi, 260)

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    ax_mv, ax_mz = axes[0, 0], axes[0, 1]
    ax_cr, ax_fn = axes[1, 0], axes[1, 1]

    # 1. Pooled grey prior paths (scaled light enough that 40+ overlapping curves stay airy).
    n_prior = len(prior_sts)
    prior_lw = 0.85 if n_prior >= 30 else 1.1
    prior_alpha = 0.28 if n_prior >= 30 else 0.48
    prior_v_peaks: list[float] = []

    for st in prior_sts:
        mx, vy = _binned_median_curve(st["mean"], st["var"])
        _, zy = _binned_median_curve(st["mean"], st["zero_frac"])
        prior_v_peaks.append(float(vy.max()))
        ax_mv.plot(mx, vy, color="#7f7f7f", lw=prior_lw, alpha=prior_alpha, zorder=2)
        ax_mz.plot(mx, zy, color="#7f7f7f", lw=prior_lw, alpha=prior_alpha, zorder=2)

        yc = _kde_on_grid(st["corr"], corr_grid, rng=rng)
        if yc is not None:
            ax_cr.plot(corr_grid, yc, color="#7f7f7f", lw=prior_lw, alpha=prior_alpha, zorder=2)

        yf = _kde_on_grid(st["log_fano"], fano_grid, rng=rng)
        if yf is not None:
            ax_fn.plot(fano_grid, yf, color="#7f7f7f", lw=prior_lw, alpha=prior_alpha, zorder=2)

    # 2. Subtle scatter only for real genes (avoids 4-GRN marker clutter).
    if show_real_points:
        ax_mv.scatter(
            real_st["mean"], real_st["var"], color="#111111", alpha=0.14, s=9, linewidths=0, zorder=3
        )
        ax_mz.scatter(
            real_st["mean"],
            real_st["zero_frac"],
            color="#111111",
            alpha=0.14,
            s=9,
            linewidths=0,
            zorder=3,
        )

    # 3. Colored posterior MAP curves (one per GRN, matching PCA colors).
    for g in grn_names:
        col = color_map[g]
        mx, vy = post_mv[g]
        mzx, zy = post_mz[g]
        ax_mv.plot(mx, vy, color=col, lw=1.95, alpha=0.92, zorder=5)
        ax_mz.plot(mzx, zy, color=col, lw=1.95, alpha=0.92, zorder=5)

        yc = _kde_on_grid(post_sts[g]["corr"], corr_grid, rng=rng)
        if yc is not None:
            ax_cr.plot(corr_grid, yc, color=col, lw=1.95, alpha=0.92, zorder=5)

        yf = _kde_on_grid(post_sts[g]["log_fano"], fano_grid, rng=rng)
        if yf is not None:
            ax_fn.plot(fano_grid, yf, color=col, lw=1.95, alpha=0.92, zorder=5)

    # 4. Bold black Real curve with white halo so it reads clearly even in crowded overlaps.
    real_fx = [pe.Stroke(linewidth=3.8, foreground="white"), pe.Normal()]
    ax_mv.plot(rmx, rvy, color="#111111", lw=2.4, path_effects=real_fx, zorder=8)
    ax_mz.plot(rmx, rzy, color="#111111", lw=2.4, path_effects=real_fx, zorder=8)
    y_cr_r = _kde_on_grid(real_st["corr"], corr_grid, rng=rng)
    if y_cr_r is not None:
        ax_cr.plot(corr_grid, y_cr_r, color="#111111", lw=2.4, path_effects=real_fx, zorder=8)
    y_fn_r = _kde_on_grid(real_st["log_fano"], fano_grid, rng=rng)
    if y_fn_r is not None:
        ax_fn.plot(fano_grid, y_fn_r, color="#111111", lw=2.4, path_effects=real_fx, zorder=8)

    # Axis limits and labels.
    x_post_q = max(float(np.quantile(st["mean"], 0.995)) for st in post_sts.values())
    x_cap = max(float(real_st["mean"].max()) * 1.06, x_post_q * 1.08)

    y_post_max = max(float(vy.max()) for _, vy in post_mv.values())
    y_real_guard = max(
        float(np.quantile(real_st["var"], 0.995)) * 1.4,
        float(rvy.max()) * 4.5,
        y_post_max * 1.25,
        2.0,
    )
    y_prior_ref = float(np.quantile(prior_v_peaks, 0.9)) * 1.1 if prior_v_peaks else y_real_guard
    y_cap = min(max(y_prior_ref, float(rvy.max()) * 1.4, y_post_max * 1.15), y_real_guard)

    ax_mv.set_title("Gene Mean vs. Variance (log1p UMI)")
    ax_mv.set_xlabel("Gene mean (log1p UMI)")
    ax_mv.set_ylabel("Gene variance (log1p UMI)")
    ax_mv.set_xlim(-0.05, x_cap)
    ax_mv.set_ylim(-0.03, y_cap)

    ax_mz.set_title("Gene Mean vs. Zero Fraction (Dropout)")
    ax_mz.set_xlabel("Gene mean (log1p UMI)")
    ax_mz.set_ylabel("Zero fraction")
    ax_mz.set_xlim(-0.05, x_cap)
    ax_mz.set_ylim(-0.03, 1.03)

    ax_cr.set_title("Off-Diagonal Gene–Gene Correlations")
    ax_cr.set_xlabel("Pearson r (log1p UMI)")
    ax_cr.set_ylabel("Density")
    ax_cr.set_xlim(corr_lo, corr_hi)

    pois_x = float(np.log(2.0))
    ax_fn.axvline(pois_x, color="#666666", ls=":", lw=1.2, zorder=1)
    ax_fn.text(
        pois_x + 0.03,
        0.95,
        "Poisson (var = mean)",
        transform=ax_fn.get_xaxis_transform(),
        va="top",
        ha="left",
        fontsize=8.0,
        color="#555555",
    )
    ax_fn.set_title("Gene Overdispersion (raw counts)")
    ax_fn.set_xlabel("log(1 + var / mean)")
    ax_fn.set_ylabel("Density")
    ax_fn.set_xlim(0.0, fano_hi)

    for ax in axes.ravel():
        ax.grid(alpha=0.2)
        sns.despine(ax=ax)

    handles = [
        Line2D([], [], color=color_map[g], lw=2.2, label=g) for g in grn_names
    ]
    if n_prior > 0:
        handles.append(
            Line2D([], [], color="#7f7f7f", lw=1.3, alpha=0.65, label=f"Prior draws (n={n_prior})")
        )
    handles.append(Line2D([], [], color="#111111", lw=2.5, label=real_label))

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.942),
        ncol=3,
        frameon=False,
        fontsize=9.3,
    )
    fig.suptitle(title, y=0.985, fontsize=12.5)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.875))
    return fig


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    log.info("saved %s", path)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--runs", type=Path, required=True, help="The --out folder of run_npe.py.")
    p.add_argument("--split", type=int, default=0)
    p.add_argument("--tag", default="")
    p.add_argument("--arms", nargs="+", default=list(LABELS), choices=list(LABELS))
    p.add_argument("--sbi-seed", type=int, default=0, help="NPE seed for training curves & MAP PPC.")
    p.add_argument(
        "--n-prior-draws",
        type=int,
        default=40,
        help="Total grey prior paths pooled across all arms in the unified PPC.",
    )
    p.add_argument("--ppc-seed", type=int, default=1, help="Seed for held-out subsample & PPC sims.")
    p.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--skip-ppc", action="store_true", help="Only build PCA coverage & training curves.")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("roche.sergio").setLevel(logging.WARNING)
    args.out.mkdir(parents=True, exist_ok=True)

    run_dirs: dict[str, Path] = {}
    inputs: dict[str, dict[str, Any]] = {}
    for arm in args.arms:
        rd = latest_run(args.runs, arm, args.split, args.tag)
        label = LABELS[arm]
        run_dirs[arm] = rd
        inputs[label] = torch.load(rd / "npe_figure_inputs.pt", weights_only=False)
        log.info("%s: %s", arm, rd.name)

    x_prior = {k: v["x_prior"] for k, v in inputs.items()}
    x_ppc = {k: v["x_ppc"] for k, v in inputs.items()}
    x_obs = next(iter(inputs.values()))["x_obs"]
    results = {
        k: SimpleNamespace(
            train_loss=v["losses"][args.sbi_seed]["training_loss"],
            val_loss=v["losses"][args.sbi_seed]["validation_loss"],
            density_estimator=v["nets"][args.sbi_seed],
        )
        for k, v in inputs.items()
    }

    _save(
        plot_coverage_pca_pair(x_prior, x_ppc, x_obs, obs_label="Real controls"),
        args.out / f"coverage_pca_by_grn_split{args.split}.png",
    )
    _save(
        sbi_plot.plot_training_curves_by_grn(results),
        args.out / f"training_curves_by_grn_split{args.split}.png",
    )

    if args.skip_ppc:
        return

    # Load Norman 2019 once using the same split & calibration targets as run_npe.py.
    first_cfg = json.loads((next(iter(run_dirs.values())) / "config.json").read_text())
    n_hvg = int(first_cfg["n_hvg"])
    sim_cells = int(first_cfg["sim_cells"])
    adata, _ = data.prep_norman2019(n_hvg=n_hvg)
    split_col = data.add_splits(adata, [args.split])[0]
    fit_cells, held_cells = data.fit_held(adata, split_col)
    genes = [str(g) for g in adata.var_names]

    def _ctrl_csr(a) -> sp.csr_matrix:
        sub = a[(a.obs["pert"] == "control").to_numpy(), genes]
        return sp.csr_matrix(sub.layers["counts"], dtype=np.float64)

    fit_ctrl = _ctrl_csr(fit_cells)
    held_ctrl = _ctrl_csr(held_cells)
    gene_means = dict(zip(genes, np.asarray(fit_ctrl.mean(0)).ravel(), strict=True))
    library = sergio.TechnicalNoise.from_counts(fit_ctrl)

    rng_real = np.random.default_rng(args.ppc_seed)
    n_real = min(sim_cells, held_ctrl.shape[0])
    real_counts = (
        held_ctrl[np.sort(rng_real.choice(held_ctrl.shape[0], size=n_real, replace=False))]
        .toarray()
        .astype(np.float32)
    )

    # Collect valid arms and queue all MAP + pooled prior simulations in one joblib batch.
    valid_arms: list[tuple[str, str, GRN, sergio.SimParams]] = []
    for arm in args.arms:
        rd = run_dirs[arm]
        edges_fp, optima_fp = rd / "grn_edges.csv", rd / "optima.json"
        if not (edges_fp.exists() and optima_fp.exists()):
            log.warning("Skipping %s in PPC (missing grn_edges.csv or optima.json).", arm)
            continue
        grn = load_grn(edges_fp, method=arm)
        optima = json.loads(optima_fp.read_text())
        post_params = sergio.SimParams().updated(**optima[f"npe_seed{args.sbi_seed}"])
        valid_arms.append((arm, LABELS[arm], grn, post_params))

    if not valid_arms:
        log.warning("No valid arms for unified PPC; skipping.")
        return

    jobs: list[tuple[str, GRN, sergio.SimParams, int]] = []
    for arm_idx, (_, label, grn, post_params) in enumerate(valid_arms):
        jobs.append((f"post:{label}", grn, post_params, args.ppc_seed + arm_idx))

    # Evenly distribute --n-prior-draws across all valid arms.
    n_arms = len(valid_arms)
    for arm_idx, (_, label, grn, _) in enumerate(valid_arms):
        quota = args.n_prior_draws // n_arms + (1 if arm_idx < args.n_prior_draws % n_arms else 0)
        theta_np = inputs[label]["theta"].detach().cpu().numpy()
        pnames = inputs[label]["param_names"]
        pick = np.random.default_rng(args.ppc_seed + arm_idx).choice(
            len(theta_np), size=min(quota, len(theta_np)), replace=False
        )
        for i, row_idx in enumerate(pick):
            pr = decode_params(theta_np[row_idx], pnames)
            seed = 30_000 + args.ppc_seed * 1000 + arm_idx * 200 + i
            jobs.append((f"prior:{label}", grn, pr, seed))

    sim_out = Parallel(n_jobs=args.n_jobs)(
        delayed(_sim_counts_worker)(tag, grn, pr, sim_cells, library, gene_means, genes, seed)
        for tag, grn, pr, seed in jobs
    )

    post_counts_by_grn: dict[str, np.ndarray] = {}
    prior_counts_list: list[np.ndarray] = []
    prior_ok_by_arm: dict[str, int] = {label: 0 for _, label, _, _ in valid_arms}

    for tag, counts in sim_out:
        if counts is None:
            continue
        kind, label = tag.split(":", 1)
        if kind == "post":
            post_counts_by_grn[label] = counts
        else:
            prior_counts_list.append(counts)
            prior_ok_by_arm[label] += 1

    log.info(
        "Unified PPC: %d/%d MAP sims, %d/%d prior draws valid %s",
        len(post_counts_by_grn),
        len(valid_arms),
        len(prior_counts_list),
        len(jobs) - len(valid_arms),
        prior_ok_by_arm,
    )
    if not post_counts_by_grn:
        log.warning("All posterior MAP simulations failed; skipping unified PPC.")
        return

    _save(
        plot_ppc_unified(
            real_counts,
            post_counts_by_grn,
            prior_counts_list,
            title=(
                f"Posterior Predictive Check by GRN"
                f"(split {args.split}, seed {args.sbi_seed}, {sim_cells} cells)"
            ),
            seed=args.ppc_seed,
        ),
        args.out / f"ppc_by_grn_split{args.split}.png",
    )


if __name__ == "__main__":
    main()
