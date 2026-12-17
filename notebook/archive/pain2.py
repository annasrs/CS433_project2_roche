import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import anndata as ad
    import matplotlib.pyplot as plt
    import networkx as nx
    import numpy as np
    import pandas as pd
    import polars as pl
    import scanpy as sc
    import scipy as sp
    import seaborn as sns
    import sergio_rs as srs
    import torch as pt

    from sbi.analysis import pairplot
    from sbi.inference import NPE
    from sbi.utils import BoxUniform

    from roche import data, sergio
    from roche.grn import GRN

    sns.set_theme()
    return BoxUniform, GRN, NPE, data, np, pairplot, pd, pl, plt, pt, sns, srs


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Proof-of-concept for  Simulation Based Inference

    We want to perform neural posterior estimation (NPE), where SERGIO is assumed to be a black box. Using
    the python [`sbi`](https://sbi.readthedocs.io/en/latest/) library, we will train a neural network to
    compute $q(\\theta | x) \\approx p(\\theta | x)$, and approximation of the posterior. From which we will select the most likely $\\theta$, with that done we will see if this model can now be used to get plausible parameters from a real dataset, and thus generate plausible results.
    """)


@app.cell
def _(data):
    adata, singles = data.prep_norman2019(n_hvg=100)
    adata
    return (adata,)


@app.cell
def _(adata):
    adata.obs


@app.cell
def _(GRN, adata):
    grn = GRN.from_perturbed_de(
        adata,
        show_progress=True,
    )
    grn
    return (grn,)


@app.cell
def _(adata):
    adata_ctrl = adata[adata.obs["pert"] == "control"]
    adata_ctrl.obs
    return (adata_ctrl,)


@app.cell
def _(adata_ctrl, grn, np):
    from pathlib import Path
    from tqdm import tqdm

    OUT_DIR = Path("./artifacts/sbi_poc")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_PATH = OUT_DIR / "sbi_sergio_sims.pt"

    # Freeze the GRN topology as a plain list of (src, dst, base_k, hill_n) tuples.
    # sergio_rs expects an integer Hill coefficient `n`.
    grn_edges: list[tuple[str, str, float, int]] = [
        (
            str(u),
            str(v),
            float(attrs.get("k", 1.0)),
            int(round(float(attrs.get("n", 2.0)))),
        )
        for u, v, attrs in grn.graph.edges(data=True)
        if str(u) in adata_ctrl.var_names and str(v) in adata_ctrl.var_names
    ]
    assert grn_edges, "GRN has no edges overlapping with adata_ctrl.var_names."

    # Canonical gene order used everywhere so real and simulated columns always line up.
    gene_order: list[str] = sorted({g for u, v, _, _ in grn_edges for g in (u, v)})

    sub_x = adata_ctrl[:, gene_order].X
    real_log: np.ndarray = (
        sub_x.toarray().astype(np.float32)
        if hasattr(sub_x, "toarray")
        else np.asarray(sub_x, dtype=np.float32)
    )
    print(
        f"Controls: {real_log.shape[0]} cells x {len(gene_order)} GRN genes "
        f"({len(grn_edges)} edges, zero_frac={(real_log == 0).mean():.1%})"
    )
    return OUT_DIR, gene_order, grn_edges, real_log, tqdm


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We hold the GRN wiring fixed and let sbi infer 8 continuous knobs:  
    * SDE kinetics (4): decay, noise_s, a global multiplier k_scale on your inferred k weights, and mr_high (upper bound of MrProfile.from_random).  
    * Technical noise (4): sergio_rs only exposes discrete presets like NoiseSetting.DS6, so we take clean steady-state expression from sergio_rs and add a continuous SERGIO-style noise layer in NumPy: log-normal library multiplier (lib_log_mean, lib_log_std), logistic dropout (drop_midpoint, drop_shape), and Poisson UMI sampling, followed by log1p.
    """)


@app.cell
def _(
    BoxUniform,
    gene_order: list[str],
    grn_edges: list[tuple[str, str, float, int]],
    np,
    pl,
    pt,
    srs,
):
    PARAM_NAMES: list[str] = [
        "decay",
        "noise_s",
        "k_scale",
        "mr_high",
        "lib_log_mean",
        "lib_log_std",
        "drop_midpoint",
        "drop_shape",
    ]
    PRIOR_LOW: list[float] = [0.2, 0.05, 0.1, 0.5, -3.5, 0.05, -1.5, 0.5]
    PRIOR_HIGH: list[float] = [2.0, 1.5, 3.0, 6.0, 2.0, 1.0, 3.5, 8.0]

    prior = BoxUniform(
        low=pt.tensor(PRIOR_LOW, dtype=pt.float32),
        high=pt.tensor(PRIOR_HIGH, dtype=pt.float32),
    )


    def simulate_log_expr(
        theta: np.ndarray | pt.Tensor,
        *,
        n_cells: int = 500,
        seed: int = 0,
    ) -> np.ndarray:
        """Simulate a `(n_cells, n_genes)` log1p expression matrix aligned to `gene_order`.

        Parameters
        ----------
        theta : np.ndarray | pt.Tensor
            8-element parameter vector ordered as `PARAM_NAMES`.
        n_cells : int, default=500
            Number of cells to simulate.
        seed : int, default=0
            Random seed for `sergio_rs` and the technical noise layer.

        Returns
        -------
        np.ndarray
            Simulated log1p-transformed UMI expression of shape `(n_cells, n_genes)`.
        """
        (
            decay,
            noise_s,
            k_scale,
            mr_high,
            lib_log_mean,
            lib_log_std,
            drop_midpoint,
            drop_shape,
        ) = [float(v) for v in np.asarray(theta, dtype=np.float64)]

        # 1. Build the sergio_rs GRN with rescaled edge weights and decay.
        rs_grn = srs.GRN()
        for src, dst, base_k, hill_n in grn_edges:
            rs_grn.add_interaction(
                reg=srs.Gene(name=src, decay=decay),
                tar=srs.Gene(name=dst, decay=decay),
                k=base_k * k_scale,
                h=None,
                n=hill_n,
            )
        rs_grn.set_mrs()

        # 2. Sample master-regulator basal rates and run the SDE solver.
        mr_profile = srs.MrProfile.from_random(
            rs_grn,
            num_cell_types=1,
            low_range=(0.0, 0.5 * mr_high),
            high_range=(0.5 * mr_high, mr_high),
            seed=seed,
        )
        sim = srs.Sim(
            rs_grn,
            num_cells=n_cells,
            noise_s=noise_s,
            safety_iter=150,
            scale_iter=10,
            dt=0.01,
            seed=seed,
        )
        df_pl: pl.DataFrame = sim.simulate(mr_profile)
        sim_genes: list[str] = df_pl["Genes"].to_list()
        expr_g_x_c: np.ndarray = df_pl.drop("Genes").to_numpy()  # (n_genes, n_cells)

        # Align columns to `gene_order` and guard against rare SDE blowups.
        idx_map: dict[str, int] = {g: i for i, g in enumerate(sim_genes)}
        aligned: np.ndarray = np.asarray(
            [expr_g_x_c[idx_map[g]] for g in gene_order], dtype=np.float64
        ).T  # (n_cells, n_genes)
        aligned = np.clip(np.nan_to_num(aligned, nan=0.0, posinf=1e4, neginf=0.0), 0.0, 1e4)

        # 3. Continuous technical noise: capture scaling -> logistic dropout -> Poisson UMI.
        rng = np.random.default_rng(seed)
        lib_mult = rng.lognormal(mean=lib_log_mean, sigma=lib_log_std, size=(n_cells, 1))
        rate = np.clip(aligned * lib_mult, 0.0, 1e5)

        logits = np.clip(drop_shape * (np.log1p(rate) - drop_midpoint), -30.0, 30.0)
        p_keep = 1.0 / (1.0 + np.exp(-logits))
        keep_mask = rng.random(rate.shape) < p_keep
        counts = rng.poisson(rate * keep_mask).astype(np.float32)

        return np.log1p(counts)

    return PARAM_NAMES, PRIOR_HIGH, PRIOR_LOW, prior, simulate_log_expr


@app.cell
def _():
    return


@app.cell
def _(np, pt, real_log: "np.ndarray"):
    def compute_summary_stats(log_x: np.ndarray) -> np.ndarray:
        """Compress a `(n_cells, n_genes)` log1p expression matrix into 34 summary stats.

        Parameters
        ----------
        log_x : np.ndarray
            Log1p-transformed expression matrix of shape `(n_cells, n_genes)`.

        Returns
        -------
        np.ndarray
            1D float32 summary vector.
        """
        x = np.asarray(log_x, dtype=np.float64)
        q_grid = [0.1, 0.25, 0.5, 0.75, 0.9]

        gene_means = x.mean(axis=0)
        gene_stds = x.std(axis=0)
        gene_zeros = (x == 0.0).mean(axis=0)
        cell_totals = np.log1p(np.expm1(x).sum(axis=1))

        # Off-diagonal gene-gene correlations.
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.corrcoef(x, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        tri = corr[np.triu_indices(corr.shape[0], k=1)]
        corr_feats = np.concatenate(
            [
                np.array([tri.mean(), tri.std()]),
                np.quantile(tri, [0.05, 0.25, 0.5, 0.75, 0.95]),
                np.array([(np.abs(tri) > 0.1).mean(), (np.abs(tri) > 0.2).mean()]),
            ]
        )

        # Top-5 PCA explained variance ratios via SVD.
        centered = x - gene_means
        total_var = float(np.sum(centered**2))
        if total_var > 1e-12:
            sv = np.linalg.svd(centered, full_matrices=False, compute_uv=False)
            evr = (sv**2) / total_var
            top5 = np.pad(evr[:5], (0, max(0, 5 - len(evr))))
        else:
            top5 = np.zeros(5, dtype=np.float64)

        summary = np.concatenate(
            [
                np.quantile(gene_means, q_grid),
                np.quantile(gene_stds, q_grid),
                np.quantile(gene_zeros, q_grid),
                np.quantile(cell_totals, q_grid),
                corr_feats,
                top5,
            ]
        )
        return np.nan_to_num(summary, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


    x_obs: pt.Tensor = pt.from_numpy(compute_summary_stats(real_log))
    return (x_obs,)


@app.cell
def _():
    return


@app.cell
def _(OUT_DIR, np, plt, x_all, x_obs: "pt.Tensor"):
    def _():
        sim_np = x_all.numpy()
        obs_np = x_obs.numpy()[None, :]
    
        mu = sim_np.mean(axis=0, keepdims=True)
        sd = np.where(sim_np.std(axis=0, keepdims=True) > 1e-8, sim_np.std(axis=0, keepdims=True), 1.0)
        z_sim = (sim_np - mu) / sd
        z_obs = (obs_np - mu) / sd
    
        _, sv, vt = np.linalg.svd(z_sim, full_matrices=False)
        evr = (sv**2) / np.sum(sv**2)
        pcs_sim = z_sim @ vt[:2].T
        pcs_obs = z_obs @ vt[:2].T
    
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        ax.scatter(pcs_sim[:, 0], pcs_sim[:, 1], alpha=0.45, s=18, label="Prior simulations")
        ax.scatter(
            pcs_obs[:, 0],
            pcs_obs[:, 1],
            color="crimson",
            marker="*",
            s=220,
            edgecolor="black",
            zorder=5,
            label="Real Norman 2019 (controls)",
        )
        ax.set_title("Check 1: Prior Predictive Coverage (Summary-Stat PCA)")
        ax.set_xlabel(f"PC1 ({evr[0] * 100:.1f}%)")
        ax.set_ylabel(f"PC2 ({evr[1] * 100:.1f}%)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT_DIR / "check1_prior_coverage.png", dpi=150)
        return fig

    _()


@app.cell
def _(
    NPE,
    OUT_DIR,
    PARAM_NAMES: list[str],
    PRIOR_HIGH: list[float],
    PRIOR_LOW: list[float],
    np,
    plt,
    prior,
    pt,
    theta_train,
    theta_val,
    tqdm,
    x_train,
    x_val,
):
    pt.manual_seed(0)
    inference = NPE(prior=prior)
    density_estimator = inference.append_simulations(theta_train, x_train).train()
    posterior = inference.build_posterior(density_estimator)

    n_eval = min(40, len(x_val))
    val_pred_mean = pt.stack(
        [
            posterior.sample((250,), x=x_val[i], show_progress_bars=False).mean(dim=0)
            for i in tqdm(range(n_eval), desc="Evaluating validation recovery")
        ]
    )

    true_np = theta_val[:n_eval].numpy()
    pred_np = val_pred_mean.numpy()

    def _():
        fig, axes = plt.subplots(2, 4, figsize=(14, 6.5))
        for j, ax in enumerate(axes.ravel()):
            lo, hi = PRIOR_LOW[j], PRIOR_HIGH[j]
            r = float(np.corrcoef(true_np[:, j], pred_np[:, j])[0, 1])
            ax.scatter(true_np[:, j], pred_np[:, j], alpha=0.7, s=24)
            ax.plot([lo, hi], [lo, hi], ls="--", color="gray", lw=1)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_title(f"{PARAM_NAMES[j]} (r={r:.2f})")
            ax.set_xlabel("True")
            ax.set_ylabel("Posterior mean")
    
        fig.suptitle("Check 2: In-Distribution Parameter Recovery (Held-Out sergio_rs)", y=1.02)
        fig.tight_layout()
        fig.savefig(OUT_DIR / "check2_param_recovery.png", dpi=150)
        return fig
    
    _()
    return (posterior,)


@app.cell
def _(
    OUT_DIR,
    PARAM_NAMES: list[str],
    PRIOR_HIGH: list[float],
    PRIOR_LOW: list[float],
    np,
    pairplot,
    pd,
    posterior,
    pt,
    x_obs: "pt.Tensor",
):
    posterior_samples: pt.Tensor = posterior.sample((2000,), x=x_obs, show_progress_bars=False)
    samples_np = posterior_samples.numpy()
    posterior_median: pt.Tensor = posterior_samples.median(dim=0).values

    summary_df = pd.DataFrame(
        {
            "parameter": PARAM_NAMES,
            "q05": np.quantile(samples_np, 0.05, axis=0),
            "median": np.median(samples_np, axis=0),
            "q95": np.quantile(samples_np, 0.95, axis=0),
            "prior_low": PRIOR_LOW,
            "prior_high": PRIOR_HIGH,
        }
    )
    print("\nInferred posterior on Norman 2019 controls:")
    print(summary_df.round(3).to_string(index=False))

    limits = [[float(lo), float(hi)] for lo, hi in zip(PRIOR_LOW, PRIOR_HIGH, strict=True)]
    def _(): 
        fig, _ = pairplot(posterior_samples, limits=limits, labels=PARAM_NAMES, figsize=(10, 10))
        fig.savefig(OUT_DIR / "posterior_pairplot.png", dpi=150)
        return fig

    _()
    return (posterior_median,)


@app.cell
def _(
    N_CELLS,
    OUT_DIR,
    gene_order: list[str],
    np,
    pd,
    plt,
    posterior_median: "pt.Tensor",
    prior,
    real_log: "np.ndarray",
    simulate_log_expr,
    sns,
):
    prior_theta = prior.sample((1,))[0]
    prior_log = simulate_log_expr(prior_theta, n_cells=N_CELLS, seed=9001)
    post_log = simulate_log_expr(posterior_median, n_cells=N_CELLS, seed=9002)

    rng = np.random.default_rng(0)
    real_idx = rng.choice(len(real_log), size=min(N_CELLS, len(real_log)), replace=False)

    datasets: dict[str, np.ndarray] = {
        "Real (Controls)": real_log[real_idx],
        "Prior Draw": prior_log,
        "Posterior Median": post_log,
    }

    stats_df = pd.concat(
        [
            pd.DataFrame(
                {
                    "source": label,
                    "mean": mat.mean(axis=0),
                    "var": mat.var(axis=0),
                    "zero_frac": (mat == 0.0).mean(axis=0),
                }
            )
            for label, mat in datasets.items()
        ],
        ignore_index=True,
    )

    def _():
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    
        # 1. Mean vs. Variance
        sns.scatterplot(data=stats_df, x="mean", y="var", hue="source", alpha=0.6, s=24, ax=axes[0, 0])
        axes[0, 0].set_title("Gene Mean vs. Variance (log1p)")
    
        # 2. Mean vs. Zero Fraction
        sns.scatterplot(
            data=stats_df, x="mean", y="zero_frac", hue="source", alpha=0.6, s=24, ax=axes[0, 1]
        )
        axes[0, 1].set_title("Gene Mean vs. Zero Fraction")
    
        # 3. Off-diagonal Gene-Gene Correlations
        for label, mat in datasets.items():
            with np.errstate(divide="ignore", invalid="ignore"):
                corr = np.nan_to_num(np.corrcoef(mat, rowvar=False), nan=0.0)
            tri = corr[np.triu_indices(corr.shape[0], k=1)]
            style = {"color": "black", "ls": "--", "lw": 2} if label.startswith("Real") else {"lw": 2}
            sns.kdeplot(tri, label=label, ax=axes[1, 0], **style)
        axes[1, 0].set_title("Off-Diagonal Gene-Gene Correlations")
        axes[1, 0].set_xlabel("Pearson r")
        axes[1, 0].legend()
    
        # 4. Joint PCA on aligned GRN genes
        all_x = np.vstack(list(datasets.values()))
        all_labels = np.concatenate([np.full(len(mat), label) for label, mat in datasets.items()])
        centered = all_x - all_x.mean(axis=0, keepdims=True)
        u, sv, _ = np.linalg.svd(centered, full_matrices=False)
        coords = u[:, :2] * sv[:2]
        evr = (sv**2) / np.sum(sv**2)
    
        sns.scatterplot(x=coords[:, 0], y=coords[:, 1], hue=all_labels, alpha=0.45, s=16, ax=axes[1, 1])
        axes[1, 1].set_title(f"Joint PCA ({len(gene_order)} shared genes)")
        axes[1, 1].set_xlabel(f"PC1 ({evr[0] * 100:.1f}%)")
        axes[1, 1].set_ylabel(f"PC2 ({evr[1] * 100:.1f}%)")
    
        fig.tight_layout()
        fig.savefig(OUT_DIR / "check3_ppc.png", dpi=150)

        return fig

    _()


if __name__ == "__main__":
    app.run()
