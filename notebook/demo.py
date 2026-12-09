import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")

with app.setup:
    import logging
    import sys

    # Re-attach a handler pointing at marimo's active stderr stream
    pkg_logger = logging.getLogger("roche")  # or logging.getLogger() for everything
    pkg_logger.handlers.clear()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S")
    )
    pkg_logger.addHandler(handler)
    pkg_logger.setLevel(logging.INFO)  # use logging.DEBUG to see dropped regulators & cycle edges
    pkg_logger.propagate = False


@app.cell
def _():
    import marimo as mo

    from collections.abc import Mapping, Sequence
    from typing import Literal

    import anndata as ad
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import polars as pl
    import scanpy as sc
    import seaborn as sns
    import scanpy as sc

    from roche import data, grn, sergio

    return (
        Literal,
        Mapping,
        Sequence,
        ad,
        data,
        grn,
        np,
        pd,
        plt,
        sc,
        sergio,
        sns,
    )


@app.cell
def _(data):
    adata, singles = data.prep_norman2019(n_hvg=500)
    adata
    return (adata,)


@app.cell
def _(data):
    regulators = set(data.load_human_TF_list())
    print(len(regulators))
    regulators
    return (regulators,)


@app.cell
def _(adata, regulators):
    regulators_inter = set(adata.var_names).intersection(regulators)
    print(len(regulators_inter))
    regulators_inter
    return (regulators_inter,)


@app.cell
def _(adata, grn, regulators_inter):
    grn1 = grn.GRN.from_perturbed_de(
        adata,
        regulators=regulators_inter,
        show_progress=True,
        # lot more params that we can ignore here cause we did `prep_norman2019`
    )
    grn1
    return (grn1,)


@app.cell
def _(adata, grn, regulators_inter):
    grn2 = grn.GRN.from_ridge(
        adata,
        regulators=regulators_inter,
        show_progress=True,
        # lot more params that we can ignore here cause we did `prep_norman2019`
    )
    grn2
    return (grn2,)


@app.cell
def _(adata, grn, regulators_inter):
    grn3 = grn.GRN.from_regdiffusion(
        adata,
        regulators=regulators_inter,
        pert_col="pert",
        n_steps=250,
        max_edges=2000,
        show_progress=True,
        # lot more params that we can ignore here cause we did `prep_norman2019`
    )
    grn3
    return (grn3,)


@app.cell
def _(Literal, Mapping, Sequence, ad, np, pd, plt, sc, sns):
    def plot_joint_pca(
        real: ad.AnnData,
        simulated: Mapping[str, ad.AnnData] | Sequence[ad.AnnData],
        *,
        real_label: str = "Real",
        max_real_cells: int = 2000,
        genes: Sequence[str] | None = None,
        gene_join: Literal["intersection", "union"] = "intersection",
        scale: bool = False,
        n_comps: int = 10,
        seed: int = 0,
        figsize: tuple[float, float] = (7.5, 5.5),
    ) -> plt.Figure:
        """Plot a joint PCA comparing real scRNA-seq cells against simulated datasets.

        Subsamples `real` to `max_real_cells` so large reference datasets do not
        visually swamp simulated clouds, aligns gene panels across all datasets,
        computes PCA on the concatenated matrix, and plots PC1 vs. PC2.

        Parameters
        ----------
        real : ad.AnnData
            Reference scRNA-seq dataset on the same expression scale as `simulated`.
        simulated : Mapping[str, ad.AnnData] | Sequence[ad.AnnData]
            Simulated datasets to compare. If a mapping is given, keys are used as
            legend labels; if a sequence is given, labels are read from
            `adata.obs["source"]` when present.
        real_label : str, default="Real"
            Legend label used for `real`.
        max_real_cells : int, default=2000
            Maximum number of cells sampled from `real` before concatenation.
        genes : Sequence[str] | None, optional
            Optional subset of candidate genes to restrict the PCA feature space.
        gene_join : {"intersection", "union"}, default="intersection"
            How to align genes across `real` and all `simulated` datasets.
            `"intersection"` keeps only genes present in every dataset; `"union"`
            keeps all genes present in `real` and at least one simulation, filling
            absent genes in a simulation with `0.0`.
        scale : bool, default=False
            If True, standardize genes to zero mean and unit variance on the
            combined matrix before PCA (`scanpy.pp.scale`).
        n_comps : int, default=10
            Number of principal components to compute.
        seed : int, default=0
            Random seed for subsampling `real` and randomized SVD in PCA.
        figsize : tuple[float, float], default=(7.5, 5.5)
            Matplotlib figure size `(width, height)` in inches.

        Returns
        -------
        plt.Figure
            Matplotlib figure displaying PC1 vs. PC2 colored by dataset source.

        Raises
        ------
        ValueError
            If `simulated` is empty, `gene_join` is invalid, or fewer than 2 shared
            genes remain after alignment.
        """
        if isinstance(simulated, Mapping):
            sim_items: list[tuple[str, ad.AnnData]] = list(simulated.items())
        else:
            sim_items = []
            seen_labels: dict[str, int] = {}
            for idx, sim_ad in enumerate(simulated):
                base: str = (
                    str(sim_ad.obs["source"].iloc[0])
                    if "source" in sim_ad.obs and len(sim_ad) > 0
                    else f"Simulated {idx + 1}"
                )
                count: int = seen_labels.get(base, 0) + 1
                seen_labels[base] = count
                label: str = base if count == 1 else f"{base} #{count}"
                sim_items.append((label, sim_ad))

        if not sim_items:
            raise ValueError("`simulated` must contain at least one AnnData object.")

        real_genes: set[str] = {str(g) for g in real.var_names}
        if genes is not None:
            real_genes &= {str(g) for g in genes}

        sim_gene_sets: list[set[str]] = [
            {str(g) for g in ad_obj.var_names} for _, ad_obj in sim_items
        ]
        if gene_join == "intersection":
            panel_set: set[str] = real_genes.intersection(*sim_gene_sets)
        elif gene_join == "union":
            panel_set = real_genes.intersection(set().union(*sim_gene_sets))
        else:
            raise ValueError(f"Unsupported gene_join='{gene_join}'; use 'intersection' or 'union'.")

        panel: list[str] = sorted(panel_set)
        if len(panel) < 2:
            raise ValueError(
                f"Fewer than 2 genes available for PCA (found {len(panel)} with gene_join='{gene_join}')."
            )

        rng: np.random.Generator = np.random.default_rng(seed)
        if real.n_obs > max_real_cells:
            pick: np.ndarray = rng.choice(real.n_obs, size=max_real_cells, replace=False)
            real_sub: ad.AnnData = real[pick, panel].copy()
        else:
            real_sub = real[:, panel].copy()
        real_sub.obs["source"] = real_label

        parts: list[ad.AnnData] = [real_sub]
        for label, sim_ad in sim_items:
            if gene_join == "intersection":
                sub: ad.AnnData = sim_ad[:, panel].copy()
            else:
                # Reindex to the full panel so missing genes become 0.0 cleanly.
                present: list[str] = [g for g in panel if g in sim_ad.var_names]
                df: pd.DataFrame = sim_ad[:, present].to_df().reindex(columns=panel, fill_value=0.0)
                sub = ad.AnnData(X=df.to_numpy(dtype=np.float32), var=pd.DataFrame(index=panel))
            sub.obs["source"] = label
            parts.append(sub)

        combined: ad.AnnData = ad.concat(parts, join="inner", index_unique="-")
        if scale:
            sc.pp.scale(combined)

        comps: int = min(n_comps, combined.n_obs - 1, combined.n_vars - 1)
        sc.pp.pca(combined, n_comps=comps, random_state=seed)

        coords: np.ndarray = combined.obsm["X_pca"]
        var_ratio: np.ndarray = combined.uns["pca"]["variance_ratio"]

        fig, ax = plt.subplots(figsize=figsize)
        sns.scatterplot(
            x=coords[:, 0],
            y=coords[:, 1],
            hue=combined.obs["source"].to_numpy(),
            alpha=0.5,
            s=18,
            ax=ax,
        )
        ax.set_title(f"Joint PCA ({len(panel)} genes, {gene_join})")
        ax.set_xlabel(f"PC1 ({var_ratio[0] * 100.0:.1f}%)")
        ax.set_ylabel(f"PC2 ({var_ratio[1] * 100.0:.1f}%)")
        fig.tight_layout()
        return fig

    return (plot_joint_pca,)


@app.cell
def _(data, grn1, grn2, grn3, plot_joint_pca, sergio):
    # Compare against unperturbed controls, matching their subset library size
    adata2, _ = data.prep_norman2019(n_hvg=500)
    ctrl = adata2[adata2.obs["pert"] == "control"].copy()

    sims = {
        "SERGIO (DE)": sergio.simulate_adata(grn1, n_cells=100, target_sum=1e4, log1p=True),
        "SERGIO (Ridge)": sergio.simulate_adata(grn2, n_cells=100, target_sum=1e4, log1p=True),
        "SERGIO (RegDif)": sergio.simulate_adata(grn3, n_cells=100, target_sum=1e4, log1p=True),
    }

    fig = plot_joint_pca(ctrl, sims, max_real_cells=2000, seed=5)
    fig


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
