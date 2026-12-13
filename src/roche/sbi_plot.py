from collections.abc import Sequence
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sbi.analysis import pairplot
import seaborn as sns
import torch

from roche.sbi import SBIResult, SUMMARY_STAT_NAMES


def plot_prior_coverage(
    x_sim: torch.Tensor | np.ndarray,
    x_obs: torch.Tensor | np.ndarray,
    *,
    stat_names: Sequence[str] = SUMMARY_STAT_NAMES,
    top_k_z: int = 12,
    obs_label: str = "Real (controls)",
    figsize: tuple[float, float] = (13.0, 4.8),
) -> plt.Figure:
    """Check whether observed summary stats lie inside the prior simulation cloud.

    Left panel: 2D PCA of standardized simulated summary vectors with `x_obs`
    overlaid. Right panel: top-`k` summary stats ranked by |z-score| relative
    to the prior so any out-of-range feature is immediately visible.
    """
    sim_np = (
        x_sim.detach().cpu().numpy() if isinstance(x_sim, torch.Tensor) else np.asarray(x_sim)
    )
    obs_np = (
        x_obs.detach().cpu().numpy() if isinstance(x_obs, torch.Tensor) else np.asarray(x_obs)
    ).ravel()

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


def plot_training_loss(
    result: SBIResult,
    *,
    figsize: tuple[float, float] = (6.8, 4.2),
) -> plt.Figure:
    """Plot NPE train vs. internal validation negative log-likelihood per epoch.

    Detects overfitting (validation NLL climbs while train keeps falling) or
    early-stopping issues before trusting posterior samples.
    """
    fig, ax = plt.subplots(figsize=figsize)
    if not result.train_loss and not result.val_loss:
        ax.text(0.5, 0.5, "No loss history recorded.", ha="center", va="center")
        return fig

    ax.plot(np.arange(1, len(result.train_loss) + 1), result.train_loss, label="Train NLL", lw=2)
    if result.val_loss:
        ax.plot(np.arange(1, len(result.val_loss) + 1), result.val_loss, label="Val NLL", lw=2)
        best = int(np.argmin(result.val_loss))
        ax.axvline(
            best + 1,
            color="gray",
            ls="--",
            lw=1,
            label=f"Best val (ep {best + 1}: {result.val_loss[best]:.2f})",
        )

    ax.set_title(f"NPE Training Curve ({result.num_trainable_params:,} params)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Negative log-likelihood")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_param_recovery(
    result: SBIResult,
    *,
    max_eval: int = 40,
    n_samples: int = 250,
    show_progress: bool = True,
    ncols: int = 3,
) -> plt.Figure:
    """Plot true vs. posterior mean (+/- 1 std) on held-out `sergio_rs` runs.

    Shows which parameters are genuinely identifiable from the summary stats
    before running inference on real data.
    """
    true_np, mean_np, std_np = result.evaluate_recovery(
        max_eval=max_eval, n_samples=n_samples, show_progress=show_progress
    )
    n_params = len(result.param_names)
    nrows = math.ceil(n_params / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.8 * ncols, 3.3 * nrows))
    flat_axes = np.atleast_1d(axes).ravel()

    for j, name in enumerate(result.param_names):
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

    for ax in flat_axes[n_params:]:
        ax.set_visible(False)

    fig.suptitle("In-Distribution Parameter Recovery (Held-Out sergio_rs)", y=1.02)
    fig.tight_layout()
    return fig


def plot_posterior_pairplot(
    result: SBIResult,
    samples: torch.Tensor,
    *,
    figsize: tuple[float, float] = (9.0, 9.0),
) -> plt.Figure:
    """Plot 1D and 2D posterior marginals bounded by the prior box.

    Check for mass jammed against prior walls (widen bounds) and diagonal
    ridges (parameters compensating for each other).
    """
    limits = [
        [float(result.bounds[n][0]), float(result.bounds[n][1])]
        for n in result.param_names
    ]
    fig, _ = pairplot(
        samples,
        limits=limits,
        labels=list(result.param_names),
        figsize=figsize,
    )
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
    """Four-panel Posterior Predictive Check on raw UMI counts (log1p-transformed).

    Panels
    ------
    1. Gene mean vs. variance (`log1p` scale).
    2. Gene mean vs. zero fraction (dropout curve).
    3. Off-diagonal gene-gene Pearson correlation KDE.
    4. Joint PCA of Real vs. Posterior only (`prior_counts` is omitted here so
       an extreme prior draw does not dominate PC1).
    """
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

    sns.scatterplot(data=stats_df, x="mean", y="var", hue="source", alpha=0.6, s=24, ax=axes[0, 0])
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

    real_log, post_log = datasets[real_label][1], datasets[post_label][1]
    all_x = np.vstack([real_log, post_log])
    all_labels = np.concatenate(
        [np.full(len(real_log), real_label), np.full(len(post_log), post_label)]
    )
    centered = all_x - all_x.mean(axis=0, keepdims=True)
    u, sv, _ = np.linalg.svd(centered, full_matrices=False)
    coords = u[:, :2] * sv[:2]
    evr = (sv**2) / np.sum(sv**2)

    sns.scatterplot(x=coords[:, 0], y=coords[:, 1], hue=all_labels, alpha=0.45, s=18, ax=axes[1, 1])
    axes[1, 1].set_title(f"Joint PCA ({real_log.shape[1]} GRN genes)")
    axes[1, 1].set_xlabel(f"PC1 ({evr[0] * 100:.1f}%)")
    axes[1, 1].set_ylabel(f"PC2 ({evr[1] * 100:.1f}%)")

    fig.tight_layout()
    return fig
