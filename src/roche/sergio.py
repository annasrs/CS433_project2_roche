import logging

import anndata as ad
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import polars as pl
import scanpy as sc
import sergio_rs

from .grn import GRN

logger = logging.getLogger(__name__)
logging.basicConfig(format="[%(filename)s:%(lineno)s - %(funcName)20s() ] %(message)s")
logger.addHandler(logging.NullHandler())


def simulate_adata(
    grn: GRN,
    *,
    n_cells: int = 2000,
    n_cell_types: int = 1,
    decay: float = 0.8,
    noise_s: float = 0.1,
    noise_profile: sergio_rs.NoiseSetting | None = sergio_rs.NoiseSetting.DS6,
    mr_low_range: tuple[float, float] = (0.0, 2.0),
    mr_high_range: tuple[float, float] = (2.0, 4.0),
    safety_iter: int = 150,
    scale_iter: int = 10,
    dt: float = 0.01,
    target_sum: float | None = 1e4,
    log1p: bool = True,
    seed: int = 42,
) -> ad.AnnData:
    """Simulate scRNA-seq expression from a `GRN` using `sergio_rs`.

    Builds a `sergio_rs.GRN` from `grn.graph`, samples random basal production
    rates for master regulators, integrates the stochastic differential
    equations, and optionally applies technical noise, library-size scaling,
    and `log1p` transformation. Pre-normalized counts are always preserved in
    `adata.layers["counts"]`.

    Parameters
    ----------
    grn : GRN
        Directed acyclic `GRN` instance with `k` and `n` edge attributes.
    n_cells : int, default=2000
        Number of single cells to simulate per cell type.
    n_cell_types : int, default=1
        Number of steady-state cell types in the master-regulator profile.
    decay : float, default=0.8
        Gene mRNA decay rate passed to `sergio_rs.Gene`.
    noise_s : float, default=0.1
        Biological noise amplitude in SERGIO's SDE solver.
    noise_profile : sergio_rs.NoiseSetting | None, default=sergio_rs.NoiseSetting.DS6
        Technical noise preset (outlier, library-size, dropout, and UMI count
        conversion). Pass `None` to keep clean steady-state expression.
    mr_low_range : tuple[float, float], default=(0.0, 2.0)
        Lower uniform sampling range for master-regulator basal rates.
    mr_high_range : tuple[float, float], default=(2.0, 4.0)
        Upper uniform sampling range for master-regulator basal rates.
    safety_iter : int, default=150
        Burn-in iterations before sampling cells from the SDE.
    scale_iter : int, default=10
        Iteration scaling factor passed to `sergio_rs.Sim`.
    dt : float, default=0.01
        Euler-Maruyama integration step size.
    target_sum : float | None, default=1e4
        Target library size passed to `scanpy.pp.normalize_total`. Pass `None`
        to skip library-size normalization.
    log1p : bool, default=True
        Whether to apply `scanpy.pp.log1p` to `adata.X` after optional
        library-size normalization.
    seed : int, default=42
        Random seed used for master-regulator sampling, SDE integration, and
        technical noise.

    Returns
    -------
    ad.AnnData
        Simulated dataset of shape `(n_cells * n_cell_types, n_genes)` with
        pre-normalized counts in `layers["counts"]` and source metadata in
        `obs["source"]`.

    Raises
    ------
    ValueError
        If `grn.graph` is empty or contains directed cycles.
    """
    if grn.graph.number_of_edges() == 0:
        raise ValueError("Cannot simulate from an empty GRN (0 edges).")
    if not nx.is_directed_acyclic_graph(grn.graph):
        raise ValueError("Graph has cycles. Call grn.prune_cycles() first.")

    logger.info(
        "Simulating GRN (method=%s, %d nodes, %d edges) -> %d cells x %d cell types.",
        grn.method,
        grn.graph.number_of_nodes(),
        grn.graph.number_of_edges(),
        n_cells,
        n_cell_types,
    )

    # 1. Build the sergio_rs GRN directly from NetworkX edges.
    rs_grn = sergio_rs.GRN()
    for src, dst, attrs in grn.graph.edges(data=True):
        reg = sergio_rs.Gene(name=str(src), decay=decay)
        tar = sergio_rs.Gene(name=str(dst), decay=decay)
        rs_grn.add_interaction(
            reg=reg,
            tar=tar,
            k=float(attrs["k"]),
            h=None,
            # Rust binding expects an integer Hill coefficient despite float type stubs.
            n=int(round(float(attrs.get("n", 2.0)))),
        )
    rs_grn.set_mrs()
    logger.debug("Initialized %d master regulators in sergio_rs.", len(grn.roots()))

    # 2. Sample master-regulator basal rates.
    mr_profile = sergio_rs.MrProfile.from_random(
        rs_grn,
        num_cell_types=n_cell_types,
        low_range=mr_low_range,
        high_range=mr_high_range,
        seed=seed,
    )

    # 3. Integrate the SDE -> Polars DataFrame with a "Genes" column.
    sim = sergio_rs.Sim(
        rs_grn,
        num_cells=n_cells,
        noise_s=noise_s,
        safety_iter=safety_iter,
        scale_iter=scale_iter,
        dt=dt,
        seed=seed,
    )
    df_pl: pl.DataFrame = sim.simulate(mr_profile)
    gene_names: list[str] = df_pl["Genes"].to_list()
    expr_np: np.ndarray = df_pl.drop("Genes").to_numpy()  # (n_genes, total_cells)

    # 4. Optionally apply technical noise (outliers, library size, dropout, UMI counts).
    if noise_profile is not None:
        logger.debug("Applying technical noise preset: %s.", noise_profile)
        expr_np = sergio_rs.add_technical_noise(expr_np, noise_profile, seed=seed)
    else:
        logger.debug("Skipping technical noise (noise_profile=None).")

    # Transpose to (cells, genes) for AnnData.
    counts: np.ndarray = expr_np.T.astype(np.float32)
    sim_adata: ad.AnnData = ad.AnnData(
        X=counts.copy(),
        var=pd.DataFrame(index=pd.Index(gene_names, name="gene")),
    )
    sim_adata.layers["counts"] = counts
    sim_adata.obs["source"] = f"sergio_rs ({grn.method})"

    if target_sum is not None:
        logger.debug("Normalizing simulated counts to target_sum=%g.", target_sum)
        sc.pp.normalize_total(sim_adata, target_sum=target_sum)  # pyrefly: ignore
    if log1p:
        logger.debug("Applying log1p transform to simulated expression.")
        sc.pp.log1p(sim_adata)

    zero_frac: float = float((counts == 0).mean())
    logger.info(
        "Finished simulation (%s): shape=%s, raw zero_frac=%.1f%%, X mean=%.3f.",
        grn.method,
        sim_adata.shape,
        zero_frac * 100.0,
        float(np.asarray(sim_adata.X).mean()),
    )
    return sim_adata
