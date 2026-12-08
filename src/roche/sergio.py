import anndata as ad
import scanpy as sc
import numpy as np
import pandas as pd
import polars as pl
import networkx as nx
import sergio_rs  # https://github.com/rainx0r/sergio_rs

from .grn import GRN


def simulate_sergio_rs(
    grn: GRN,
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
                attrs.get("n", 2.0)
            ),  # not sure why it wants an int now, type sig says float...
        )
    rs_grn.set_mrs()

    # 2. Generate master-regulator basal rates (sergio_rs currently only supports random).
    # But we can probably implement something ourselves.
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

    return sim_adata
