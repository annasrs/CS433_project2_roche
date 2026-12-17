import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    import anndata as ad
    import decoupler as dc
    import networkx as nx
    import numpy as np
    import pertpy as pt
    import pandas as pd
    import polars as pl
    import scanpy as sc
    import scipy as sp
    import h5py
    import hdf5plugin

    import pickle
    import re
    from dataclasses import dataclass, field
    from pathlib import Path
    from typing import Any, Self

    return (
        Any,
        Path,
        Self,
        ad,
        dataclass,
        field,
        mo,
        np,
        nx,
        pd,
        pickle,
        pl,
        pt,
        re,
        sc,
        sp,
    )


@app.cell
def _(Path, ad, pd, pt, re, sc):
    def prep_norman2019(
        pert_col: str = "pert",
        n_hvg: int = 2000,
        min_cells_per_gene: int = 100,
        path_dataset_opt: str | Path | None = "./data/norman_2019_raw.h5ad",
    ) -> tuple[ad.AnnData, list[str]]:
        """Load, normalize, and subset the Norman 2019 dataset to a fixed gene panel.

        Swaps the ENSG index for HGNC/locus gene symbols, parses the dual-guide
        identities into canonical (i.e. easier to use) perturbation labels, log1p-
        normalizes counts, and subsets `adata` to the union of all single-gene perturbation t
        argets and the top `n_hvg` highly variable genes.

        Args:
            path: Path to the raw Norman 2019 `.h5ad` file.
            pert_col: Column name to create in `adata.obs` for parsed labels.
            n_hvg: Number of highly variable genes to retain alongside perturbed
                regulators.
            min_cells_per_gene: Drop genes expressed in fewer than this many cells
                before HVG selection.

        Returns:
            A tuple `(adata, singles)` where `adata` is the normalized,
            gene-subsetted `AnnData` object and `singles` is the sorted list of
            single-gene perturbation names present in `adata.var_names`.
        """

        if path_dataset_opt is not None and Path(path_dataset_opt).exists():
            adata: ad.AnnData = ad.read_h5ad(path_dataset_opt)
        else:
            adata: ad.AnnData = pt.data.norman_2019_raw()

        adata.var["gene_symbols"] = adata.var["gene_symbols"].astype(str)
        # Swap ENSG index for gene symbols while keeping ENSG as a column.
        adata.var = (
            adata.var.reset_index()
            .rename(columns={"index": "ENSG", "gene_symbols": "gene"})
            .set_index("gene")
        )
        adata.var_names_make_unique()  # just in case

        # Parse dual-guide strings into 'control', 'GENE', or 'GENE_A+GENE_B'.
        pert_series: list[str | None] = []
        for raw in adata.obs["guide_identity"].astype(str):
            left, sep, right = raw.partition("__")
            left = left.strip()
            right_base: str = re.sub(r"_\d+$", "", right.strip())
            if sep and left != right_base:
                print("Invalid:", raw)
                pert_series.append(None)
                continue
            genes: list[str] = sorted(g for g in left.split("_") if not g.startswith("NegCtrl"))
            pert_series.append("control" if not genes else "+".join(genes))

        adata.obs[pert_col] = pd.Series(
            pert_series, index=adata.obs["guide_identity"].index, dtype="object"
        )
        # Drop cells with invalid/colliding guide calls.
        adata = adata[adata.obs[pert_col].notna()].copy()

        # Filter ultra-sparse genes, then library-size and log1p normalize.
        sc.pp.filter_genes(adata, min_cells=min_cells_per_gene)
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

        # Identify single-gene perturbations that exist in the expression matrix.
        var_set: set[str] = set(adata.var_names)
        singles: list[str] = sorted(
            str(p)
            for p in adata.obs[pert_col].unique()
            if p != "control" and "+" not in str(p) and str(p) in var_set
        )

        # Subset once here so every downstream GRN method sees the same gene panel.
        sc.pp.highly_variable_genes(adata, n_top_genes=n_hvg)
        hvgs: list[str] = [str(g) for g in adata.var_names[adata.var["highly_variable"]]]
        panel: list[str] = list(dict.fromkeys(singles + hvgs))
        adata = adata[:, panel].copy()

        return adata, singles

    adata, singles = prep_norman2019()
    return adata, singles


@app.cell
def _(adata):
    adata.obs


@app.cell
def _(Any, Path, Self, ad, dataclass, field, mo, nx, pd, pickle, sc):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    @dataclass
    class PerturbGRN:
        """Editable directed GRN inferred from Perturb-seq data, with SERGIO export.

        Attributes
        ----------
        graph: nx.DiGraph

            method: Name of the inference method used to build `graph` (e.g.,
                `"de"` or `"ridge"`).
            symbol_to_ensg: Mapping from gene symbols in `graph` back to their
                original ENSG identifiers.
        """

        graph: nx.DiGraph = field(default_factory=nx.DiGraph)
        method: str = "custom"
        symbol_to_ensg: dict[str, str] = field(default_factory=dict)

        @staticmethod
        def _extract_ensg_map(adata: ad.AnnData, nodes: list[str]) -> dict[str, str]:
            """Build a symbol -> ENSG lookup for nodes present in `adata.var`."""
            if "ENSG" not in adata.var:
                return {}
            ensg_col: pd.Series = adata.var["ENSG"]
            return {n: str(ensg_col[n]) for n in nodes if n in ensg_col.index}

        @classmethod
        def from_de(
            cls,
            adata: ad.AnnData,
            singles: list[str],
            *,
            pert_col: str = "pert",
            min_cells: int = 20,
            padj_thresh: float = 0.05,
            lfc_thresh: float = 0.5,
            max_targets_per_reg: int = 15,
            default_hill: float = 2.0,
            show_progress: bool = True,
        ) -> Self:
            """Infer a signed DAG directly from single-perturbation DE vs. controls.

            Runs `scanpy.tl.rank_genes_groups` (t-test) for each single-gene
            perturbation against `"control"` cells, keeps the top significant
            targets by absolute test score, and greedily drops any edge that would
            introduce a cycle.

            Args:
                adata: Preprocessed, log-normalized `AnnData` from `prep_norman2019` or similar.
                singles: Candidate single-gene perturbation names.
                pert_col: Column in `adata.obs` holding perturbation labels.
                min_cells: Minimum cell count required to include a perturbation.
                padj_thresh: Benjamini-Hochberg adjusted p-value cutoff.
                lfc_thresh: Minimum absolute log-fold change to keep an edge.
                max_targets_per_reg: Maximum outgoing edges kept per regulator.
                default_hill: Hill coefficient stored on each edge for SERGIO.
                show_progress: Whether to wrap the regulator loop in a marimo progress bar.

            Returns:
                A `PerturbGRN` instance built from differential expression hits.
            """
            counts: pd.Series = adata.obs[pert_col].value_counts()
            valid_singles: list[str] = [g for g in singles if int(counts.get(g, 0)) >= min_cells]
            if not valid_singles:
                raise ValueError(f"No perturbations have at least {min_cells} cells.")

            sc.tl.rank_genes_groups(
                adata,
                groupby=pert_col,
                groups=valid_singles,
                reference="control",
                method="t-test",
            )

            dag: nx.DiGraph = nx.DiGraph()
            iterator = mo.status.progress_bar(valid_singles) if show_progress else valid_singles
            for reg in iterator:
                df: pd.DataFrame = sc.get.rank_genes_groups_df(adata, group=reg)
                hits: pd.DataFrame = (
                    df[
                        (df["names"] != reg)
                        & (df["pvals_adj"] < padj_thresh)
                        & (df["logfoldchanges"].abs() > lfc_thresh)
                    ]
                    .assign(abs_score=lambda d: d["scores"].abs())
                    .nlargest(max_targets_per_reg, columns="abs_score")
                )
                for row in hits.itertuples(index=False):
                    dst: str = str(row.names)
                    dag.add_edge(
                        reg,
                        dst,
                        k=round(float(row.logfoldchanges), 3),
                        hill=float(default_hill),
                        score=float(row.abs_score),
                    )
                    if not nx.is_directed_acyclic_graph(dag):
                        dag.remove_edge(reg, dst)

            nodes: list[str] = [str(n) for n in dag.nodes()]
            return cls(
                graph=dag,
                method="de",
                symbol_to_ensg=cls._extract_ensg_map(adata, nodes),
            )

        @classmethod
        def from_ridge(
            cls,
            adata: ad.AnnData,
            regulators: list[str],
            *,
            alpha: float = 10.0,
            max_edges: int = 250,
            default_hill: float = 2.0,
            show_progress: bool = True,
        ) -> Self:
            """Infer a linear signed DAG using Ridge regression per target gene.

            Standardizes all genes in `adata` to zero mean and unit variance,
            fits a Ridge model predicting each gene from the remaining
            `regulators`, and greedily adds the strongest edges by absolute
            coefficient while keeping the graph acyclic.

            Args:
                adata: Preprocessed, gene-subsetted `AnnData` from
                    `prep_norman2019`.
                regulators: List of genes allowed to act as predictors (sources).
                alpha: L2 regularization strength passed to `sklearn.linear_model.Ridge`.
                max_edges: Target number of edges in the resulting DAG.
                default_hill: Hill coefficient stored on each edge for SERGIO.
                show_progress: Whether to wrap the target-gene loop in a marimo
                    progress bar.

            Returns:
                A `PerturbGRN` instance built from Ridge regression weights.
            """
            panel: list[str] = [str(g) for g in adata.var_names]
            valid_regs: list[str] = [r for r in regulators if r in adata.var_names]
            if not valid_regs:
                raise ValueError("None of the provided regulators exist in adata.var_names.")

            df: pd.DataFrame = adata.to_df()
            scaled: pd.DataFrame = pd.DataFrame(
                StandardScaler().fit_transform(df), index=df.index, columns=df.columns
            )

            candidates: list[tuple[str, str, float]] = []
            iterator = mo.status.progress_bar(panel) if show_progress else panel
            for target in iterator:
                preds: list[str] = [r for r in valid_regs if r != target]
                model: Ridge = Ridge(alpha=alpha).fit(scaled[preds], scaled[target])
                for reg, coef in zip(preds, model.coef_, strict=True):
                    candidates.append((reg, target, float(coef)))

            candidates.sort(key=lambda item: abs(item[2]), reverse=True)
            dag: nx.DiGraph = nx.DiGraph()
            for src, dst, coef in candidates:
                if dag.number_of_edges() >= max_edges:
                    break
                dag.add_edge(src, dst, k=round(coef, 3), hill=float(default_hill))
                if not nx.is_directed_acyclic_graph(dag):
                    dag.remove_edge(src, dst)

            nodes: list[str] = [str(n) for n in dag.nodes()]
            return cls(
                graph=dag,
                method="ridge",
                symbol_to_ensg=cls._extract_ensg_map(adata, nodes),
            )

        def roots(self) -> list[str]:
            """Return genes with no incoming edges (SERGIO master regulators)."""
            return [str(g) for g in self.graph.nodes() if self.graph.in_degree(g) == 0]

        def prune_cycles(self, weight_attr: str = "k") -> list[tuple[str, str]]:
            """Remove the weakest edges in any cycles introduced by manual edits.

            Args:
                weight_attr: Edge attribute whose absolute value is used to pick
                    the weakest edge in each detected cycle.

            Returns:
                List of `(source, target)` edges removed to restore acyclicity.
            """
            removed: list[tuple[str, str]] = []
            while not nx.is_directed_acyclic_graph(self.graph):
                cycle: list[tuple[Any, Any, Any]] = nx.find_cycle(
                    self.graph, orientation="original"
                )
                edges: list[tuple[str, str]] = [(str(u), str(v)) for u, v, _ in cycle]
                weakest: tuple[str, str] = min(
                    edges,
                    key=lambda e: abs(float(self.graph[e[0]][e[1]].get(weight_attr, 0.0))),
                )
                self.graph.remove_edge(*weakest)
                removed.append(weakest)
            return removed

        def save_pickle(self, path: str | Path) -> Path:
            """Serialize this `PerturbGRN` instance to a pickle file.

            Args:
                path: Destination file path (parent directories created if needed).

            Returns:
                The resolved `Path` written to disk.
            """
            out: Path = Path(path)
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("wb") as fh:
                pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)
            return out

        @classmethod
        def load_pickle(cls, path: str | Path) -> Self:
            """Load a previously pickled `PerturbGRN` instance from disk.

            Args:
                path: Path to the `.pkl` file.

            Returns:
                The deserialized `PerturbGRN` object.

            Raises:
                TypeError: If the unpickled object is not an instance of `cls`.
            """
            with Path(path).open("rb") as fh:
                obj: Any = pickle.load(fh)
            if not isinstance(obj, cls):
                raise TypeError(f"Expected {cls.__name__}, got {type(obj).__name__}.")
            return obj

    return (PerturbGRN,)


@app.cell
def _(PerturbGRN, adata, singles):
    grn_de = PerturbGRN.from_de(adata, singles)
    return (grn_de,)


@app.cell
def _(grn_de):
    grn_de.roots()


@app.cell
def _(PerturbGRN, adata, singles):
    grn_ridge = PerturbGRN.from_ridge(adata, singles, max_edges=250)
    return (grn_ridge,)


@app.cell
def _(grn_ridge):
    grn_ridge.roots()


@app.cell
def _(grn_de, grn_ridge):
    set(grn_de.roots()).intersection(set(grn_ridge.roots()))


@app.cell
def _(PerturbGRN, ad, grn_de, grn_ridge, np, nx, pd, pl, sc):
    import sergio_rs

    def simulate_sergio_rs(
        grn: PerturbGRN,
        *,
        n_cells: int = 2000,
        n_cell_types: int = 1,
        decay: float = 0.8,
        noise_s: float = 0.1,
        noise_profile: sergio_rs.NoiseSetting | None = sergio_rs.NoiseSetting.DS6,
        normalize: bool = True,
        seed: int = 42,
    ) -> ad.AnnData:
        """Simulate scRNA-seq counts from a PerturbGRN using sergio_rs.

        Args:
            grn: Fitted ``PerturbGRN`` instance (must be a DAG).
            n_cells: Number of cells to simulate per cell type.
            n_cell_types: Number of cell types for the master-regulator profile.
            decay: Gene decay rate passed to ``sergio_rs.Gene``.
            noise_s: Biological noise amplitude in SERGIO's SDE.
            noise_profile: Technical noise preset (e.g., ``sergio_rs.NoiseSetting.DS6``).
                Pass ``None`` to skip technical noise and return clean expression.
            normalize: If True, apply ``normalize_total(1e4)`` and ``log1p`` so the
                output matches ``prep_norman2019``. Raw counts stay in ``layers["counts"]``.
            seed: Random seed for MR profile, SDE simulation, and technical noise.

        Returns:
            Simulated ``AnnData`` with ``var_names`` matching the genes in ``grn.graph``.
        """
        if not nx.is_directed_acyclic_graph(grn.graph):
            raise ValueError("Graph has cycles. Call grn.prune_cycles() first.")

        # 1. Build the sergio_rs GRN directly from your NetworkX edges.
        rs_grn = sergio_rs.GRN()
        for src, dst, attrs in grn.graph.edges(data=True):
            reg = sergio_rs.Gene(name=str(src), decay=decay)
            tar = sergio_rs.Gene(name=str(dst), decay=decay)
            rs_grn.add_interaction(
                reg=reg,
                tar=tar,
                k=float(attrs["k"]),
                h=None,
                n=round(
                    attrs.get("hill", 2.0)
                ),  # not sure why it wants an int now, type sig says float...
            )
        rs_grn.set_mrs()

        # 2. Generate master-regulator basal rates (sergio_rs currently only supports random).
        mr_profile = sergio_rs.MrProfile.from_random(
            rs_grn,
            num_cell_types=n_cell_types,
            low_range=(0, 2),
            high_range=(2, 4),
            seed=seed,
        )

        # 3. Run the SDE simulation -> Polars DataFrame with a "Genes" column.
        sim = sergio_rs.Sim(
            rs_grn,
            num_cells=n_cells,
            noise_s=noise_s,
            safety_iter=150,
            scale_iter=10,
            dt=0.01,
            seed=seed,
        )
        df_pl: pl.DataFrame = sim.simulate(mr_profile)
        gene_names: list[str] = df_pl["Genes"].to_list()
        expr_np: np.ndarray = df_pl.drop("Genes").to_numpy()  # (n_genes, total_cells)

        # 4. Add technical noise (dropout, library size, UMI counts).
        if noise_profile is not None:
            expr_np = sergio_rs.add_technical_noise(expr_np, noise_profile, seed=seed)

        # Transpose to (cells, genes) for AnnData.
        counts: np.ndarray = expr_np.T.astype(np.float32)
        sim_adata: ad.AnnData = ad.AnnData(
            X=counts.copy(),
            var=pd.DataFrame(index=pd.Index(gene_names, name="gene")),
        )
        sim_adata.layers["counts"] = counts
        sim_adata.obs["source"] = f"sergio_rs ({grn.method})"

        if normalize:
            sc.pp.normalize_total(sim_adata, target_sum=1e4)
            sc.pp.log1p(sim_adata)

        return sim_adata

    sim_de = simulate_sergio_rs(grn_de, n_cells=500)
    sim_ridge = simulate_sergio_rs(grn_ridge, n_cells=500)
    return sim_de, sim_ridge


@app.cell
def _(ad, np, pd, sc, sp):
    import matplotlib.pyplot as plt
    import seaborn as sns

    def _to_dense(adata: ad.AnnData, genes: list[str]) -> np.ndarray:
        """Slice ``adata`` to ``genes`` and return a dense float array."""
        X = adata[:, genes].X
        return X.toarray() if sp.sparse.issparse(X) else np.asarray(X, dtype=float)

    def plot_gene_stats(
        real: ad.AnnData,
        sims: dict[str, ad.AnnData],
        max_real_cells: int = 2000,
        seed: int = 0,
    ) -> plt.Figure:
        """Compare gene-level mean-variance and mean-dropout curves across datasets.

        Args:
            real: Preprocessed real ``AnnData``.
            sims: Mapping of display label -> simulated ``AnnData``.
            max_real_cells: Subsample ``real`` to this many cells for speed.
            seed: Random seed for subsampling ``real``.

        Returns:
            A 2-panel matplotlib ``Figure``.
        """
        rng = np.random.default_rng(seed)
        if real.n_obs > max_real_cells:
            idx = rng.choice(real.n_obs, size=max_real_cells, replace=False)
            real_sub = real[idx]
        else:
            real_sub = real

        records: list[pd.DataFrame] = []
        for label, ad_obj in [("Real", real_sub), *sims.items()]:
            genes: list[str] = list(ad_obj.var_names)
            mat: np.ndarray = _to_dense(ad_obj, genes)
            records.append(
                pd.DataFrame(
                    {
                        "source": label,
                        "mean": mat.mean(axis=0),
                        "var": mat.var(axis=0),
                        "zero_frac": (mat == 0).mean(axis=0),
                    }
                )
            )
        df: pd.DataFrame = pd.concat(records, ignore_index=True)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        sns.scatterplot(data=df, x="mean", y="var", hue="source", alpha=0.55, s=25, ax=axes[0])
        axes[0].set_title("Gene Mean vs. Variance")
        axes[0].set_xlabel("Mean log1p expression")
        axes[0].set_ylabel("Variance")

        sns.scatterplot(
            data=df, x="mean", y="zero_frac", hue="source", alpha=0.55, s=25, ax=axes[1]
        )
        axes[1].set_title("Gene Mean vs. Zero Fraction (Dropout)")
        axes[1].set_xlabel("Mean log1p expression")
        axes[1].set_ylabel("Fraction of zeros")

        fig.tight_layout()
        return fig

    def plot_correlation_comparison(
        real: ad.AnnData,
        sims: dict[str, ad.AnnData],
        max_real_cells: int = 2000,
        seed: int = 0,
    ) -> plt.Figure:
        """Compare pairwise gene-gene correlation structure between real and simulated data.

        Left panel overlays the distribution of off-diagonal Pearson correlations.
        Right panel scatters real vs. simulated pairwise correlations on shared genes.

        Args:
            real: Preprocessed real ``AnnData``.
            sims: Mapping of display label -> simulated ``AnnData``.
            max_real_cells: Subsample ``real`` to this many cells.
            seed: Random seed for subsampling.

        Returns:
            A 2-panel matplotlib ``Figure``.
        """
        rng = np.random.default_rng(seed)
        real_sub = (
            real[rng.choice(real.n_obs, size=max_real_cells, replace=False)]
            if real.n_obs > max_real_cells
            else real
        )

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

        for label, sim_ad in sims.items():
            shared: list[str] = [g for g in sim_ad.var_names if g in real_sub.var_names]
            if len(shared) < 2:
                continue

            real_mat: np.ndarray = _to_dense(real_sub, shared)
            sim_mat: np.ndarray = _to_dense(sim_ad, shared)

            real_corr: np.ndarray = np.corrcoef(real_mat, rowvar=False)
            sim_corr: np.ndarray = np.corrcoef(sim_mat, rowvar=False)
            tri: tuple[np.ndarray, np.ndarray] = np.triu_indices(len(shared), k=1)

            r_real: np.ndarray = np.nan_to_num(real_corr[tri])
            r_sim: np.ndarray = np.nan_to_num(sim_corr[tri])

            sns.kdeplot(r_sim, label=label, ax=axes[0], lw=2)
            pearson: float = float(np.corrcoef(r_real, r_sim)[0, 1])
            axes[1].scatter(r_real, r_sim, alpha=0.25, s=10, label=f"{label} (r={pearson:.2f})")

        # Overlay real correlation distribution using the first sim's shared genes.
        first_sim = next(iter(sims.values()))
        shared_ref: list[str] = [g for g in first_sim.var_names if g in real_sub.var_names]
        ref_corr = np.corrcoef(_to_dense(real_sub, shared_ref), rowvar=False)
        ref_vals = np.nan_to_num(ref_corr[np.triu_indices(len(shared_ref), k=1)])
        sns.kdeplot(ref_vals, label="Real", color="black", ls="--", lw=2, ax=axes[0])

        axes[0].set_title("Off-Diagonal Gene-Gene Correlations")
        axes[0].set_xlabel("Pearson r")
        axes[0].legend()

        axes[1].axhline(0, color="gray", lw=0.8, ls=":")
        axes[1].axvline(0, color="gray", lw=0.8, ls=":")
        axes[1].set_title("Real vs. Simulated Pairwise Correlations")
        axes[1].set_xlabel("Real Pearson r")
        axes[1].set_ylabel("Simulated Pearson r")
        axes[1].legend()

        fig.tight_layout()
        return fig

    def plot_joint_pca(
        real: ad.AnnData,
        sims: dict[str, ad.AnnData],
        max_real_cells: int = 500,
        seed: int = 0,
    ) -> plt.Figure:
        """Project real and simulated cells into a shared PCA space on common genes.

        Args:
            real: Preprocessed real ``AnnData``.
            sims: Mapping of display label -> simulated ``AnnData``.
            max_real_cells: Number of real cells to include so one cloud doesn't
                visually swamp the others.
            seed: Random seed for subsampling ``real``.

        Returns:
            A matplotlib ``Figure`` showing PC1 vs. PC2 colored by dataset source.
        """
        shared: set[str] = set(real.var_names)
        for sim_ad in sims.values():
            shared &= set(sim_ad.var_names)
        shared_list: list[str] = sorted(shared)
        if len(shared_list) < 2:
            raise ValueError("Fewer than 2 shared genes across real and simulated datasets.")

        rng = np.random.default_rng(seed)
        real_sub = (
            real[rng.choice(real.n_obs, size=max_real_cells, replace=False), shared_list].copy()
            if real.n_obs > max_real_cells
            else real[:, shared_list].copy()
        )
        real_sub.obs["source"] = "Real"

        parts: list[ad.AnnData] = [real_sub]
        for label, sim_ad in sims.items():
            s = sim_ad[:, shared_list].copy()
            s.obs["source"] = label
            parts.append(s)

        combined: ad.AnnData = ad.concat(parts, join="inner", index_unique="-")
        sc.pp.pca(combined, n_comps=min(10, len(shared_list) - 1))

        coords: np.ndarray = combined.obsm["X_pca"]
        var_ratio: np.ndarray = combined.uns["pca"]["variance_ratio"]

        fig, ax = plt.subplots(figsize=(6.5, 5))
        sns.scatterplot(
            x=coords[:, 0],
            y=coords[:, 1],
            hue=combined.obs["source"].values,
            alpha=0.5,
            s=20,
            ax=ax,
        )
        ax.set_title(f"Joint PCA ({len(shared_list)} shared genes)")
        ax.set_xlabel(f"PC1 ({var_ratio[0] * 100:.1f}%)")
        ax.set_ylabel(f"PC2 ({var_ratio[1] * 100:.1f}%)")
        fig.tight_layout()
        return fig

    return plot_correlation_comparison, plot_gene_stats, plot_joint_pca


@app.cell
def _(adata, plot_gene_stats, sim_de, sim_ridge):
    sims = {"SERGIO (DE)": sim_de, "SERGIO (Ridge)": sim_ridge}

    fig_stats = plot_gene_stats(adata, sims)
    fig_stats
    return (sims,)


@app.cell
def _(adata, plot_correlation_comparison, sims):
    fig_corr = plot_correlation_comparison(adata, sims)
    fig_corr


@app.cell
def _(adata, plot_joint_pca, sims):
    fig_pca = plot_joint_pca(adata, sims)
    fig_pca


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
