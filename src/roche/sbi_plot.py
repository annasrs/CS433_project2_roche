# src/roche/sbi_plot.py

from collections.abc import Callable, Mapping, Sequence
import math
from pathlib import Path
import pickle
from typing import Any, Literal

from joblib import Parallel, delayed
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sbi.analysis import pairplot
import seaborn as sns
import torch

from roche.sbi import SBIResult, _simulate_one, _track, summarize_counts
from roche.sim import SergioSimulator, SimParams

SUMMARY_STAT_NAMES: tuple[str, ...] = (
    # Cell library totals (5)
    "cell_lib_q10",
    "cell_lib_q25",
    "cell_lib_q50",
    "cell_lib_q75",
    "cell_lib_q90",
    # Gene mean expression (5)
    "gene_mean_q25",
    "gene_mean_q50",
    "gene_mean_q75",
    "gene_mean_q90",
    "gene_mean_q99",
    # Gene dispersion & overdispersion (6)
    "gene_std_q25",
    "gene_std_q50",
    "gene_std_q75",
    "gene_std_q90",
    "log_fano_q50",
    "log_fano_q75",
    # Sparsity & paired mean-dropout curve (5)
    "zero_frac_global",
    "zero_in_mean_q1",
    "zero_in_mean_q2",
    "zero_in_mean_q3",
    "zero_in_mean_q4",
    # Off-diagonal gene-gene correlations (6)
    "corr_mean",
    "corr_std",
    "corr_q50",
    "corr_q95",
    "corr_gt_0.1",
    "corr_gt_0.2",
    # Top-3 PCA explained variance ratios (3)
    "pca_evr_1",
    "pca_evr_2",
    "pca_evr_3",
)


def _to_np(arr: torch.Tensor | np.ndarray) -> np.ndarray:
    return arr.detach().cpu().numpy() if isinstance(arr, torch.Tensor) else np.asarray(arr)


def summarize_posterior(result: SBIResult, samples: torch.Tensor) -> pd.DataFrame:
    """Return a DataFrame of 5/50/95% credible intervals alongside prior bounds."""
    names = SimParams.names()
    arr = samples.detach().cpu().numpy()
    return pd.DataFrame(
        {
            "parameter": list(names),
            "q05": np.quantile(arr, 0.05, axis=0),
            "median": np.median(arr, axis=0),
            "q95": np.quantile(arr, 0.95, axis=0),
            "prior_low": [result.bounds[n][0] for n in names],
            "prior_high": [result.bounds[n][1] for n in names],
        }
    )


# ---------------------------------------------------------------------------
# Simulation helpers for diagnostic plots (parallelized & cached)
# ---------------------------------------------------------------------------


def simulate_posterior_predictive(
    simulator: SergioSimulator,
    samples: torch.Tensor,
    *,
    n_draws: int = 100,
    n_cells: int = 500,
    mode: Literal["posterior", "median", "map"] = "posterior",
    result: SBIResult | None = None,
    x_obs: torch.Tensor | np.ndarray | None = None,
    summary_fn: Callable[[np.ndarray], np.ndarray] = summarize_counts,
    max_zero_frac: float = 0.99,
    n_jobs: int = -2,
    cache_path: str | Path | None = None,
    overwrite: bool = False,
    seed: int = 0,
    show_progress: bool = True,
) -> torch.Tensor:
    """Run multiple `sergio_rs` simulations from inferred parameters and return summary stats.

    Parameters
    ----------
    mode : {"posterior", "median", "map"}, default="posterior"
        - `"posterior"`: draw `n_draws` parameter vectors from `samples`.
        - `"median"` / `"map"`: repeat the point estimate across `n_draws` fresh seeds.
    """
    cache = Path(cache_path) if cache_path is not None else None
    if cache is not None and cache.exists() and not overwrite:
        payload = torch.load(cache, weights_only=True)
        return payload["x"].float()

    rng = np.random.default_rng(seed)
    samples_np = samples.detach().cpu().numpy()

    if mode == "posterior":
        idx = rng.choice(len(samples_np), size=n_draws, replace=len(samples_np) < n_draws)
        theta_draws = samples_np[idx]
    elif mode == "median":
        point = np.median(samples_np, axis=0)
        theta_draws = np.repeat(point[None, :], n_draws, axis=0)
    elif mode == "map":
        if result is None or x_obs is None:
            raise ValueError("mode='map' requires both `result` and `x_obs`.")
        point = result.map_params(samples, x_obs).to_vector()
        theta_draws = np.repeat(point[None, :], n_draws, axis=0)
    else:
        raise ValueError(f"Unknown mode: {mode!r}")

    gen = Parallel(n_jobs=n_jobs, return_as="generator")(
        delayed(_simulate_one)(
            simulator,
            summary_fn,
            theta_draws[i],
            n_cells,
            50_000 + seed + i,
            max_zero_frac,
        )
        for i in range(n_draws)
    )
    valid_theta: list[np.ndarray] = []
    valid_x: list[np.ndarray] = []
    desc = f"Posterior predictive ({simulator.method})"
    for t_row, stats, _ in _track(gen, description=desc, total=n_draws, enabled=show_progress):
        if stats is not None:
            valid_theta.append(t_row)
            valid_x.append(stats)

    if not valid_x:
        raise RuntimeError("All posterior predictive simulations failed or exceeded max_zero_frac.")

    theta_ppc = torch.from_numpy(np.stack(valid_theta)).float()
    x_ppc = torch.from_numpy(np.stack(valid_x)).float()
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"theta": theta_ppc, "x": x_ppc}, cache)
    return x_ppc


def _simulate_prior_one(
    simulator: SergioSimulator,
    params: SimParams,
    seed: int,
    n_cells: int,
    max_zero_frac: float,
) -> dict[str, Any] | None:
    """Worker for `simulate_prior_draws`."""
    try:
        counts = simulator.simulate_counts(params, n_cells=n_cells, seed=seed)
    except FloatingPointError:
        return None
    if float((counts == 0.0).mean()) > max_zero_frac:
        return None
    return {"seed": seed, "params": params, "counts": counts}


def simulate_prior_draws(
    simulator: SergioSimulator,
    prior: Any,
    *,
    seeds: Sequence[int] = tuple(range(101, 121)),
    n_cells: int = 500,
    max_zero_frac: float = 0.995,
    n_jobs: int = -2,
    cache_path: str | Path | None = None,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    """Simulate full raw count matrices for multiple seeded prior parameter draws.

    Each returned dict holds `{"seed": int, "params": SimParams, "counts": np.ndarray}`.
    """
    seed_tuple = tuple(int(s) for s in seeds)
    cache = Path(cache_path) if cache_path is not None else None
    if cache is not None and cache.exists() and not overwrite:
        with cache.open("rb") as fh:
            payload = pickle.load(fh)
        if isinstance(payload, dict) and payload.get("seeds") == seed_tuple:
            return payload["draws"]

    # Sample parameter vectors in the main process so PyTorch RNG stays deterministic.
    jobs: list[tuple[int, SimParams]] = []
    for s in seed_tuple:
        torch.manual_seed(s)
        jobs.append((s, SimParams.from_vector(prior.sample((1,))[0].numpy())))

    results = Parallel(n_jobs=n_jobs)(
        delayed(_simulate_prior_one)(simulator, params, s, n_cells, max_zero_frac)
        for s, params in jobs
    )
    draws = [r for r in results if r is not None]

    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open("wb") as fh:
            pickle.dump({"seeds": seed_tuple, "draws": draws}, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return draws


# ---------------------------------------------------------------------------
# Coverage plots (single-GRN & multi-GRN prior / posterior)
# ---------------------------------------------------------------------------


def plot_prior_coverage(
    x_sim: torch.Tensor | np.ndarray,
    x_obs: torch.Tensor | np.ndarray,
    *,
    stat_names: Sequence[str] = SUMMARY_STAT_NAMES,
    top_k_z: int = 12,
    obs_label: str = "Real (controls)",
    figsize: tuple[float, float] = (13.0, 4.8),
) -> plt.Figure:
    """2D summary-stat PCA + top-|z| observed stats vs. a single prior cloud."""
    sim_np = _to_np(x_sim).astype(np.float64)
    obs_np = _to_np(x_obs).astype(np.float64).ravel()

    mu = sim_np.mean(axis=0)
    sd = np.where(sim_np.std(axis=0) > 1e-8, sim_np.std(axis=0), 1.0)
    z_sim = (sim_np - mu) / sd
    z_obs = (obs_np - mu) / sd

    _, sv, vt = np.linalg.svd(z_sim, full_matrices=False)
    evr = (sv**2) / np.sum(sv**2)
    pcs_sim = z_sim @ vt[:2].T
    pcs_obs = z_obs @ vt[:2].T

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    axes[0].scatter(pcs_sim[:, 0], pcs_sim[:, 1], alpha=0.45, s=18, label="Prior simulations")
    axes[0].scatter(
        pcs_obs[0],
        pcs_obs[1],
        color="crimson",
        marker="*",
        s=240,
        edgecolor="black",
        zorder=5,
        label=obs_label,
    )
    axes[0].set_title("Prior Predictive Coverage (Summary-Stat PCA)")
    axes[0].set_xlabel(f"PC1 ({evr[0] * 100:.1f}%)")
    axes[0].set_ylabel(f"PC2 ({evr[1] * 100:.1f}%)")
    axes[0].legend()

    names = (
        list(stat_names)
        if len(stat_names) == len(z_obs)
        else [f"stat_{i}" for i in range(len(z_obs))]
    )
    order = np.argsort(np.abs(z_obs))[-top_k_z:]
    top_z = z_obs[order]
    colors = ["crimson" if abs(v) > 2.0 else "steelblue" for v in top_z]

    axes[1].barh([names[i] for i in order], top_z, color=colors, alpha=0.85)
    axes[1].axvline(0.0, color="black", lw=0.8)
    axes[1].axvline(-2.0, color="gray", ls="--", lw=0.9)
    axes[1].axvline(2.0, color="gray", ls="--", lw=0.9)
    axes[1].set_title(f"Top-{len(order)} Observed Summary-Stat Z-Scores")
    axes[1].set_xlabel("Z-score relative to prior simulations")

    fig.tight_layout()
    return fig


def _plot_coverage_comparison(
    x_by_grn: Mapping[str, torch.Tensor | np.ndarray],
    x_obs: torch.Tensor | np.ndarray | Mapping[str, torch.Tensor | np.ndarray],
    *,
    x_true_ctrl: torch.Tensor | np.ndarray | None = None,
    x_bg: torch.Tensor | np.ndarray | Mapping[str, torch.Tensor | np.ndarray] | None = None,
    title_left: str,
    title_right: str,
    stat_names: Sequence[str] = SUMMARY_STAT_NAMES,
    top_k_z: int = 12,
    obs_label: str = "True Control (full panel)",
    bg_label: str = "Prior simulations",
    show_per_grn_obs: bool | None = None,
    palette: str | Sequence[Any] = "tab10",
    alpha: float = 0.45,
    point_size: float = 18.0,
    show_centroids: bool = False,
    clip_outliers: bool = False,
    z_clip: float = 3.0,
    figsize: tuple[float, float] = (12.8, 5.2),
) -> plt.Figure:
    """Shared 2-panel coverage plot: multi-GRN summary-stat PCA + signed z-score heatmap."""
    grn_names = list(x_by_grn.keys())
    arrays = {g: _to_np(x_by_grn[g]).astype(np.float64) for g in grn_names}

    if isinstance(x_obs, Mapping):
        obs_by_grn = {g: _to_np(x_obs[g]).astype(np.float64).ravel() for g in grn_names}
        first = obs_by_grn[grn_names[0]]
        shared_obs = all(np.allclose(obs_by_grn[g], first, atol=1e-4) for g in grn_names[1:])
    else:
        obs_vec = _to_np(x_obs).astype(np.float64).ravel()
        obs_by_grn = {g: obs_vec for g in grn_names}
        shared_obs = True

    if x_bg is not None:
        bg_np = (
            np.vstack([_to_np(v).astype(np.float64) for v in x_bg.values()])
            if isinstance(x_bg, Mapping)
            else _to_np(x_bg).astype(np.float64)
        )
        basis_np = bg_np
    else:
        bg_np = None
        basis_np = np.vstack([arrays[g] for g in grn_names])

    mu = basis_np.mean(axis=0)
    sd = np.where(basis_np.std(axis=0) > 1e-8, basis_np.std(axis=0), 1.0)
    z_basis = (basis_np - mu) / sd
    _, sv, vt = np.linalg.svd(z_basis, full_matrices=False)
    evr = (sv**2) / np.sum(sv**2)

    colors = sns.color_palette(palette, n_colors=len(grn_names))
    color_map = dict(zip(grn_names, colors, strict=True))

    fig, axes = plt.subplots(
        1, 2, figsize=figsize, gridspec_kw={"width_ratios": [1.45, 1.0]}
    )

    # --- Left panel: 2D PCA ---
    legend_handles: list[Line2D] = []
    if bg_np is not None:
        pcs_bg = z_basis @ vt[:2].T
        axes[0].scatter(pcs_bg[:, 0], pcs_bg[:, 1], color="#cccccc", alpha=0.25, s=12, zorder=1)
        legend_handles.append(
            Line2D([], [], marker="o", ls="", color="#bbbbbb", ms=6, label=bg_label)
        )

    # Shuffle points across GRNs so later series do not visually hide earlier ones.
    pcs_by_grn = {g: ((arrays[g] - mu) / sd) @ vt[:2].T for g in grn_names}
    all_pts = np.vstack([pcs_by_grn[g] for g in grn_names])
    all_cols = [color_map[g] for g in grn_names for _ in range(len(pcs_by_grn[g]))]
    perm = np.random.default_rng(0).permutation(len(all_pts))
    axes[0].scatter(
        all_pts[perm, 0],
        all_pts[perm, 1],
        c=[all_cols[i] for i in perm],
        alpha=alpha,
        s=point_size,
        linewidths=0,
        zorder=2,
    )

    for g in grn_names:
        legend_handles.append(
            Line2D([], [], marker="o", ls="", color=color_map[g], ms=6.5, label=g)
        )
        if show_centroids:
            c_xy = np.median(pcs_by_grn[g], axis=0)
            axes[0].scatter(
                c_xy[0],
                c_xy[1],
                color=color_map[g],
                marker="D",
                s=65,
                edgecolor="black",
                lw=0.9,
                zorder=4,
            )

    if show_centroids:
        legend_handles.append(
            Line2D(
                [],
                [],
                marker="D",
                ls="",
                color="white",
                markeredgecolor="black",
                ms=6,
                label="Cloud median",
            )
        )

    plotted_stars: list[np.ndarray] = []
    # Default: show per-GRN stars only if no full-panel `x_true_ctrl` was supplied.
    draw_per_grn = (x_true_ctrl is None) if show_per_grn_obs is None else show_per_grn_obs

    if draw_per_grn:
        if shared_obs:
            pcs_obs = ((obs_by_grn[grn_names[0]] - mu) / sd) @ vt[:2].T
            plotted_stars.append(pcs_obs)
            axes[0].scatter(
                pcs_obs[0],
                pcs_obs[1],
                color="crimson",
                marker="*",
                s=260,
                edgecolor="black",
                lw=0.9,
                zorder=6,
            )
            legend_handles.append(
                Line2D(
                    [],
                    [],
                    marker="*",
                    ls="",
                    color="crimson",
                    markeredgecolor="black",
                    ms=11,
                    label=obs_label,
                )
            )
        else:
            for g in grn_names:
                pcs_obs = ((obs_by_grn[g] - mu) / sd) @ vt[:2].T
                plotted_stars.append(pcs_obs)
                axes[0].scatter(
                    pcs_obs[0],
                    pcs_obs[1],
                    color=color_map[g],
                    marker="*",
                    s=210,
                    edgecolor="black",
                    lw=0.9,
                    zorder=5,
                )
            legend_handles.append(
                Line2D(
                    [],
                    [],
                    marker="*",
                    ls="",
                    color="white",
                    markeredgecolor="black",
                    ms=10,
                    label="Real controls (per GRN)",
                )
            )

    if x_true_ctrl is not None:
        true_vec = _to_np(x_true_ctrl).astype(np.float64).ravel()
        pcs_true = ((true_vec - mu) / sd) @ vt[:2].T
        plotted_stars.append(pcs_true)
        axes[0].scatter(
            pcs_true[0],
            pcs_true[1],
            color="crimson",
            marker="*",
            s=290,
            edgecolor="black",
            lw=1.0,
            zorder=7,
        )
        legend_handles.append(
            Line2D(
                [],
                [],
                marker="*",
                ls="",
                color="crimson",
                markeredgecolor="black",
                ms=11.5,
                label=obs_label,
            )
        )

    if clip_outliers:
        lo = np.quantile(all_pts, 0.01, axis=0)
        hi = np.quantile(all_pts, 0.99, axis=0)
        if plotted_stars:
            star_arr = np.vstack(plotted_stars)
            lo = np.minimum(lo, star_arr.min(axis=0))
            hi = np.maximum(hi, star_arr.max(axis=0))
        pad = np.maximum(0.18 * (hi - lo), 0.5)
        axes[0].set_xlim(lo[0] - pad[0], hi[0] + pad[0])
        axes[0].set_ylim(lo[1] - pad[1], hi[1] + pad[1])

    axes[0].set_title(title_left)
    axes[0].set_xlabel(f"PC1 ({evr[0] * 100:.1f}%)")
    axes[0].set_ylabel(f"PC2 ({evr[1] * 100:.1f}%)")
    axes[0].grid(alpha=0.2)
    axes[0].legend(handles=legend_handles, frameon=True, fontsize=8.5)

    # --- Right panel: Annotated diverging z-score heatmap ---
    z_obs_by_grn: dict[str, np.ndarray] = {}
    for g in grn_names:
        mu_g = arrays[g].mean(axis=0)
        sd_g = np.where(arrays[g].std(axis=0) > 1e-8, arrays[g].std(axis=0), 1.0)
        z_obs_by_grn[g] = (obs_by_grn[g] - mu_g) / sd_g

    n_stats = len(next(iter(z_obs_by_grn.values())))
    names = (
        list(stat_names)
        if len(stat_names) == n_stats
        else [f"stat_{i}" for i in range(n_stats)]
    )
    max_abs_z = np.max([np.abs(z_obs_by_grn[g]) for g in grn_names], axis=0)
    # Sort descending so the largest discrepancies appear at the top.
    order = np.argsort(max_abs_z)[-top_k_z:][::-1]
    z_mat = np.column_stack([z_obs_by_grn[g][order] for g in grn_names])

    ax_hm = axes[1]
    im = ax_hm.imshow(z_mat, cmap="RdBu_r", vmin=-z_clip, vmax=z_clip, aspect="auto")

    for r in range(z_mat.shape[0]):
        for c in range(z_mat.shape[1]):
            val = float(z_mat[r, c])
            txt_color = "white" if abs(val) > 0.58 * z_clip else "#1a1a1a"
            ax_hm.text(
                c,
                r,
                f"{val:+.2f}",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=8.5,
                fontweight="bold" if abs(val) >= 2.0 else "normal",
            )

    ax_hm.set_xticks(np.arange(len(grn_names)))
    ax_hm.set_xticklabels(grn_names, fontsize=9.5)
    ax_hm.set_yticks(np.arange(len(order)))
    ax_hm.set_yticklabels([names[i] for i in order], fontsize=8.8)
    ax_hm.set_xticks(np.arange(-0.5, len(grn_names), 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, len(order), 1), minor=True)
    ax_hm.grid(which="minor", color="white", lw=1.6)
    ax_hm.tick_params(which="minor", bottom=False, left=False)
    for spine in ax_hm.spines.values():
        spine.set_visible(False)

    ax_hm.set_title(title_right.format(k=len(order)))
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.055, pad=0.04)
    cbar.set_label("Z-score (bold: |z| ≥ 2)", fontsize=8.5)

    fig.tight_layout()
    return fig


def plot_prior_coverage_by_grn(
    x_prior_by_grn: Mapping[str, torch.Tensor | np.ndarray],
    x_obs: torch.Tensor | np.ndarray | Mapping[str, torch.Tensor | np.ndarray],
    *,
    x_true_ctrl: torch.Tensor | np.ndarray | None = None,
    show_per_grn_obs: bool | None = None,
    stat_names: Sequence[str] = SUMMARY_STAT_NAMES,
    top_k_z: int = 12,
    obs_label: str = "True Control (full panel)",
    figsize: tuple[float, float] = (12.8, 5.2),
) -> plt.Figure:
    """Prior predictive coverage PCA + top-|z| heatmap color-coded by inferred GRN."""
    return _plot_coverage_comparison(
        x_prior_by_grn,
        x_obs,
        x_true_ctrl=x_true_ctrl,
        show_per_grn_obs=show_per_grn_obs,
        title_left="Prior Predictive Coverage by GRN (Summary-Stat PCA)",
        title_right="Top-{k} Observed Z-Scores vs. Prior",
        stat_names=stat_names,
        top_k_z=top_k_z,
        obs_label=obs_label,
        alpha=0.35,
        point_size=16.0,
        figsize=figsize,
    )


def plot_posterior_coverage_by_grn(
    x_ppc_by_grn: Mapping[str, torch.Tensor | np.ndarray],
    x_obs: torch.Tensor | np.ndarray | Mapping[str, torch.Tensor | np.ndarray],
    *,
    x_true_ctrl: torch.Tensor | np.ndarray | None = None,
    x_prior_by_grn: Mapping[str, torch.Tensor | np.ndarray] | None = None,
    show_per_grn_obs: bool | None = None,
    stat_names: Sequence[str] = SUMMARY_STAT_NAMES,
    top_k_z: int = 12,
    obs_label: str = "True Control (full panel)",
    figsize: tuple[float, float] = (12.8, 5.2),
) -> plt.Figure:
    """Posterior predictive coverage in summary-stat space, color-coded by GRN.

    Pass `x_prior_by_grn=None` for a zoomed PCA around `x_obs`; pass `x_prior_by_grn`
    to project posterior clouds onto the prior PCA axes (prior shown in faint gray).
    """
    title_left = (
        "Posterior vs. Prior Coverage by GRN (Prior PCA)"
        if x_prior_by_grn is not None
        else "Posterior Predictive Coverage by GRN (Zoomed PCA)"
    )
    return _plot_coverage_comparison(
        x_ppc_by_grn,
        x_obs,
        x_true_ctrl=x_true_ctrl,
        x_bg=x_prior_by_grn,
        show_per_grn_obs=show_per_grn_obs,
        title_left=title_left,
        title_right="Top-{k} Observed Z-Scores vs. Posterior",
        stat_names=stat_names,
        top_k_z=top_k_z,
        obs_label=obs_label,
        alpha=0.55,
        point_size=24.0,
        show_centroids=True,
        clip_outliers=(x_prior_by_grn is None),
        figsize=figsize,
    )


# ---------------------------------------------------------------------------
# Training curves (single-GRN & multi-GRN)
# ---------------------------------------------------------------------------


def _draw_training_curve(ax: plt.Axes, result: SBIResult, title: str) -> None:
    if not result.train_loss and not result.val_loss:
        ax.text(0.5, 0.5, "No loss history recorded.", ha="center", va="center")
        ax.set_title(title)
        return

    ax.plot(
        np.arange(1, len(result.train_loss) + 1),
        result.train_loss,
        label="Train NLL",
        lw=2,
    )
    if result.val_loss:
        ax.plot(
            np.arange(1, len(result.val_loss) + 1),
            result.val_loss,
            label="Val NLL",
            lw=2,
        )
        best = int(np.argmin(result.val_loss))
        ax.axvline(
            best + 1,
            color="gray",
            ls="--",
            lw=1,
            label=f"Best val (ep {best + 1}: {result.val_loss[best]:.2f})",
        )

    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)


def plot_training_loss(
    result: SBIResult,
    *,
    figsize: tuple[float, float] = (6.8, 4.2),
) -> plt.Figure:
    """Plot NPE train vs. internal validation negative log-likelihood per epoch."""
    n_weights = sum(p.numel() for p in result.density_estimator.parameters() if p.requires_grad)
    fig, ax = plt.subplots(figsize=figsize)
    _draw_training_curve(ax, result, f"NPE Training Curve ({n_weights:,} params)")
    ax.set_ylabel("Negative log-likelihood")
    fig.tight_layout()
    return fig


def plot_training_curves_by_grn(
    results_by_grn: Mapping[str, SBIResult],
    *,
    figsize_per_panel: tuple[float, float] = (4.6, 3.8),
) -> plt.Figure:
    """Side-by-side NPE train/val NLL curves across GRN methods (shared y-axis)."""
    names = list(results_by_grn.keys())
    n = len(names)
    fig, axes = plt.subplots(
        1,
        n,
        figsize=(figsize_per_panel[0] * n, figsize_per_panel[1]),
        sharey=True,
    )
    flat_axes = np.atleast_1d(axes).ravel()
    for ax, name in zip(flat_axes, names, strict=True):
        res = results_by_grn[name]
        n_weights = sum(p.numel() for p in res.density_estimator.parameters() if p.requires_grad)
        _draw_training_curve(ax, res, f"{name} ({n_weights:,} params)")
    flat_axes[0].set_ylabel("Negative log-likelihood")
    fig.suptitle("NPE Training Curves by GRN", y=1.02)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Parameter recovery (single-GRN & multi-GRN)
# ---------------------------------------------------------------------------


def _eval_recovery(
    result: SBIResult,
    *,
    max_eval: int = 40,
    n_samples: int = 250,
    seed: int = 0,
    desc: str = "Evaluating recovery",
    show_progress: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    n = min(max_eval, len(result.x_val))
    means, stds = [], []
    for i in _track(range(n), description=desc, total=n, enabled=show_progress):
        s = result.sample(result.x_val[i], n_samples=n_samples)
        means.append(s.mean(dim=0))
        stds.append(s.std(dim=0))
    return (
        result.theta_val[:n].numpy(),
        torch.stack(means).numpy(),
        torch.stack(stds).numpy(),
    )


def plot_param_recovery(
    result: SBIResult,
    *,
    max_eval: int = 40,
    n_samples: int = 250,
    seed: int = 0,
    show_progress: bool = True,
    ncols: int = 4,
) -> plt.Figure:
    """Plot true vs. posterior mean (+/- 1 std) on outer held-out `sergio_rs` runs."""
    true_np, mean_np, std_np = _eval_recovery(
        result, max_eval=max_eval, n_samples=n_samples, seed=seed, show_progress=show_progress
    )
    names = SimParams.names()
    nrows = math.ceil(len(names) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.2 * nrows))
    flat_axes = np.atleast_1d(axes).ravel()

    for j, name in enumerate(names):
        ax = flat_axes[j]
        lo, hi = result.bounds[name]
        r = (
            float(np.corrcoef(true_np[:, j], mean_np[:, j])[0, 1])
            if np.std(mean_np[:, j]) > 1e-12
            else float("nan")
        )
        ax.errorbar(
            true_np[:, j],
            mean_np[:, j],
            yerr=std_np[:, j],
            fmt="o",
            ms=4,
            alpha=0.75,
            elinewidth=0.9,
        )
        ax.plot([lo, hi], [lo, hi], ls="--", color="gray", lw=1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(f"{name} (r={r:.2f})")
        ax.set_xlabel("True")
        ax.set_ylabel("Posterior mean ± std")

    for ax in flat_axes[len(names) :]:
        ax.set_visible(False)

    fig.suptitle("In-Distribution Parameter Recovery (Held-Out sergio_rs)", y=1.02)
    fig.tight_layout()
    return fig


def plot_param_recovery_by_grn(
    results_by_grn: Mapping[str, SBIResult],
    *,
    max_eval: int = 40,
    n_samples: int = 250,
    seed: int = 0,
    palette: str | Sequence[Any] = "tab10",
    show_progress: bool = True,
    ncols: int = 4,
) -> plt.Figure:
    """Overlay held-out parameter recovery across multiple GRN methods."""
    grn_names = list(results_by_grn.keys())
    colors = sns.color_palette(palette, n_colors=len(grn_names))
    color_map = dict(zip(grn_names, colors, strict=True))

    evals = {
        g: _eval_recovery(
            results_by_grn[g],
            max_eval=max_eval,
            n_samples=n_samples,
            seed=seed,
            desc=f"Recovery ({g})",
            show_progress=show_progress,
        )
        for g in grn_names
    }

    param_names = SimParams.names()
    first_res = results_by_grn[grn_names[0]]
    nrows = math.ceil(len(param_names) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.7 * ncols, 3.3 * nrows))
    flat_axes = np.atleast_1d(axes).ravel()

    for j, pname in enumerate(param_names):
        ax = flat_axes[j]
        lo, hi = first_res.bounds[pname]
        r_lines: list[str] = []

        for g in grn_names:
            true_np, mean_np, std_np = evals[g]
            r = (
                float(np.corrcoef(true_np[:, j], mean_np[:, j])[0, 1])
                if np.std(mean_np[:, j]) > 1e-12
                else float("nan")
            )
            r_lines.append(f"{g}: r={r:.2f}")
            ax.errorbar(
                true_np[:, j],
                mean_np[:, j],
                yerr=std_np[:, j],
                fmt="o",
                ms=3.5,
                alpha=0.55,
                elinewidth=0.75,
                color=color_map[g],
            )

        ax.plot([lo, hi], [lo, hi], ls="--", color="gray", lw=1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(pname)
        ax.set_xlabel("True")
        ax.set_ylabel("Posterior mean ± std")
        ax.text(
            0.04,
            0.96,
            "\n".join(r_lines),
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=7.8,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "lw": 0.6},
        )

    # Place shared legend in the first unused grid cell (e.g. slot 8 of 2x4).
    handles = [
        Line2D([], [], marker="o", ls="", color=color_map[g], ms=7, label=g) for g in grn_names
    ]
    unused = flat_axes[len(param_names) :]
    if len(unused) > 0:
        unused[0].axis("off")
        unused[0].legend(
            handles=handles,
            title="Inferred GRN",
            loc="center",
            frameon=True,
            fontsize=10,
            title_fontsize=10.5,
        )
        for ax in unused[1:]:
            ax.set_visible(False)
    else:
        fig.legend(handles=handles, loc="upper right", frameon=True)

    fig.suptitle("In-Distribution Parameter Recovery by GRN (Held-Out sergio_rs)", y=1.02)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Posterior pairplot, multi-seed prior variety, and 4-panel PPC
# ---------------------------------------------------------------------------


def plot_posterior_pairplot(
    result: SBIResult,
    samples: torch.Tensor,
    *,
    figsize: tuple[float, float] = (9.0, 9.0),
) -> plt.Figure:
    """Plot 1D and 2D posterior marginals bounded by the prior box."""
    names = SimParams.names()
    limits = [[float(result.bounds[n][0]), float(result.bounds[n][1])] for n in names]
    fig, _ = pairplot(samples, limits=limits, labels=list(names), figsize=figsize)
    return fig


def _binned_median_curve(
    x: np.ndarray, y: np.ndarray, n_bins: int = 12
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(x)
    bins = [b for b in np.array_split(order, min(n_bins, max(3, len(x) // 15))) if len(b)]
    xs = np.array([float(np.median(x[b])) for b in bins])
    ys = np.array([float(np.median(y[b])) for b in bins])
    return xs, ys


def plot_prior_variety(
    real_counts: np.ndarray,
    prior_draws: Sequence[Mapping[str, Any]],
    *,
    post_counts: np.ndarray | None = None,
    real_label: str = "Real (Controls)",
    post_label: str = "Posterior Median",
    show_prior_points: bool = False,
    show_data_points: bool = True,
    max_mean: float | None = None,
    seed: int = 0,
    figsize: tuple[float, float] = (12.0, 4.7),
) -> plt.Figure:
    """Clean Gene Mean vs. Variance and Mean vs. Zero Fraction across seeded prior draws.

    Draws all uncalibrated prior runs in grey (one distinct median path per seed,
    collapsed into a single legend entry) so Real controls and Posterior Median
    stand out without visual clutter.
    """
    n_sub = len(real_counts)
    if post_counts is not None:
        n_sub = min(n_sub, len(post_counts))
    elif prior_draws:
        n_sub = min(n_sub, len(prior_draws[0]["counts"]))
    rng = np.random.default_rng(seed)
    real_sub = real_counts[rng.choice(len(real_counts), size=n_sub, replace=False)]

    def _gene_stats(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        log_x = np.log1p(np.asarray(raw, dtype=np.float64))
        return log_x.mean(axis=0), log_x.var(axis=0), (raw == 0.0).mean(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Order prior draws by library_mu and assign a subtle greyscale ramp so crossing
    # paths remain individually traceable while reading as one neutral background group.
    ordered_draws = sorted(prior_draws, key=lambda d: d["params"].library_mu)
    greys = np.linspace(0.75, 0.42, max(1, len(ordered_draws)))
    prior_lw = 1.15 if len(ordered_draws) > 10 else 1.6
    prior_alpha = 0.55 if len(ordered_draws) > 10 else 0.85

    for idx, draw in enumerate(ordered_draws):
        col = f"{greys[idx]:.2f}"
        m, v, z = _gene_stats(draw["counts"])
        if show_prior_points:
            axes[0].scatter(m, v, color=col, alpha=0.10, s=10, linewidths=0, zorder=1)
            axes[1].scatter(m, z, color=col, alpha=0.10, s=10, linewidths=0, zorder=1)
        mx, vy = _binned_median_curve(m, v)
        _, zy = _binned_median_curve(m, z)
        lbl = f"Prior draws (n={len(ordered_draws)})" if idx == len(ordered_draws) // 2 else None
        axes[0].plot(mx, vy, color=col, lw=prior_lw, alpha=prior_alpha, label=lbl, zorder=2)
        axes[1].plot(mx, zy, color=col, lw=prior_lw, alpha=prior_alpha, label=lbl, zorder=2)

    # Real controls: light dots + crisp solid black median path.
    rm, rv, rz = _gene_stats(real_sub)
    rmx, rvy = _binned_median_curve(rm, rv)
    _, rzy = _binned_median_curve(rm, rz)
    for ax, y, ty in ((axes[0], rv, rvy), (axes[1], rz, rzy)):
        if show_data_points:
            ax.scatter(rm, y, color="#111111", alpha=0.22, s=14, linewidths=0, zorder=4)
        ax.plot(rmx, ty, color="#111111", lw=2.4, label=real_label, zorder=6)

    # Posterior median: subtle markers + bold dashed crimson median path.
    if post_counts is not None:
        pm, pv, pz = _gene_stats(post_counts)
        pmx, pvy = _binned_median_curve(pm, pv)
        _, pzy = _binned_median_curve(pm, pz)
        for ax, y, ty in ((axes[0], pv, pvy), (axes[1], pz, pzy)):
            if show_data_points:
                ax.scatter(
                    pm, y, color="#d62728", alpha=0.22, s=14, marker="^", linewidths=0, zorder=5
                )
            ax.plot(pmx, ty, color="#d62728", lw=2.2, ls="--", label=post_label, zorder=7)

    x_cap = max_mean if max_mean is not None else max(float(rm.max()) * 1.06, 3.6)

    axes[0].set_title("Gene Mean vs. Variance (log1p UMI)")
    axes[0].set_xlabel("Gene mean (log1p UMI)")
    axes[0].set_ylabel("Gene variance (log1p UMI)")

    axes[1].set_title("Gene Mean vs. Zero Fraction (Dropout)")
    axes[1].set_xlabel("Gene mean (log1p UMI)")
    axes[1].set_ylabel("Zero fraction")
    axes[1].set_ylim(-0.03, 1.03)

    for ax in axes:
        ax.set_xlim(-0.05, x_cap)
        ax.grid(alpha=0.2)
        sns.despine(ax=ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=len(labels),
        frameon=False,
        fontsize=9.2,
    )
    fig.suptitle("Sensitivity of sergio_rs to Uncalibrated Prior Noise Settings", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.87))
    return fig


def plot_ppc(
    real_counts: np.ndarray,
    post_counts: np.ndarray,
    *,
    prior_counts: np.ndarray | None = None,
    real_label: str = "Real (Controls)",
    post_label: str = "Posterior Median",
    prior_label: str = "Prior Draw",
    seed: int = 0,
    figsize: tuple[float, float] = (12.0, 9.0),
) -> plt.Figure:
    """Four-panel Posterior Predictive Check on raw UMI counts (log1p-transformed)."""
    rng = np.random.default_rng(seed)
    n_sub = min(len(real_counts), len(post_counts))
    real_sub = real_counts[rng.choice(len(real_counts), size=n_sub, replace=False)]

    datasets: dict[str, tuple[np.ndarray, np.ndarray]] = {
        real_label: (real_sub, np.log1p(real_sub.astype(np.float64))),
        post_label: (post_counts, np.log1p(post_counts.astype(np.float64))),
    }
    if prior_counts is not None:
        datasets[prior_label] = (prior_counts, np.log1p(prior_counts.astype(np.float64)))

    stats_df = pd.concat(
        [
            pd.DataFrame(
                {
                    "source": label,
                    "mean": log_x.mean(axis=0),
                    "var": log_x.var(axis=0),
                    "zero_frac": (raw == 0.0).mean(axis=0),
                }
            )
            for label, (raw, log_x) in datasets.items()
        ],
        ignore_index=True,
    )

    fig, axes = plt.subplots(2, 2, figsize=figsize)

    sns.scatterplot(
        data=stats_df, x="mean", y="var", hue="source", alpha=0.6, s=24, ax=axes[0, 0]
    )
    axes[0, 0].set_title("Gene Mean vs. Variance (log1p UMI)")

    sns.scatterplot(
        data=stats_df, x="mean", y="zero_frac", hue="source", alpha=0.6, s=24, ax=axes[0, 1]
    )
    axes[0, 1].set_title("Gene Mean vs. Zero Fraction (Dropout)")

    for label, (_, log_x) in datasets.items():
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.nan_to_num(np.corrcoef(log_x, rowvar=False), nan=0.0)
        tri = corr[np.triu_indices(corr.shape[0], k=1)]
        style = {"color": "black", "ls": "--", "lw": 2} if label == real_label else {"lw": 2}
        sns.kdeplot(tri, label=label, ax=axes[1, 0], **style)
    axes[1, 0].set_title("Off-Diagonal Gene-Gene Correlations")
    axes[1, 0].set_xlabel("Pearson r")
    axes[1, 0].legend()

    # Omit prior_counts from Joint PCA so extreme prior outliers don't crush PC1.
    real_log, post_log = datasets[real_label][1], datasets[post_label][1]
    all_x = np.vstack([real_log, post_log])
    all_labels = np.concatenate(
        [np.full(len(real_log), real_label), np.full(len(post_log), post_label)]
    )
    centered = all_x - all_x.mean(axis=0, keepdims=True)
    u, sv, _ = np.linalg.svd(centered, full_matrices=False)
    coords = u[:, :2] * sv[:2]
    evr = (sv**2) / np.sum(sv**2)

    sns.scatterplot(
        x=coords[:, 0], y=coords[:, 1], hue=all_labels, alpha=0.45, s=18, ax=axes[1, 1]
    )
    axes[1, 1].set_title(f"Joint PCA ({real_log.shape[1]} GRN genes)")
    axes[1, 1].set_xlabel(f"PC1 ({evr[0] * 100:.1f}%)")
    axes[1, 1].set_ylabel(f"PC2 ({evr[1] * 100:.1f}%)")

    fig.tight_layout()
    return fig
