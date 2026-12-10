import logging
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Self

import anndata as ad
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import polars as pl
import scanpy as sc
import scipy.sparse as sp
import sergio_rs

from .grn import GRN

logger = logging.getLogger(__name__)
logging.basicConfig(format="[%(filename)s:%(lineno)s - %(funcName)20s() ] %(message)s")
logger.addHandler(logging.NullHandler())


@dataclass(frozen=True)
class TechnicalNoise:
    """Custom SERGIO technical noise, passed to `sergio_rs.add_technical_noise_custom`.

    Applied to clean expression in SERGIO's order: outlier genes, library size, dropout,
    then Poisson sampling to integer UMI counts (checked empirically on sergio_rs 0.2.x).

    Attributes
    ----------
    library_mu : float
        Mean of log library size. Each cell's total expression is rescaled to a draw from
        LogNormal(library_mu, library_sigma) before dropout and Poisson sampling.
    library_sigma : float
        Standard deviation of log library size.
    outlier_mu : float, default=0.0
        Log-mean multiplier of outlier genes (outlier probability is fixed inside sergio_rs).
    dropout_k : float, default=100.0
        Steepness of the logistic dropout curve. With `dropout_q=0`, a steep curve keeps
        essentially every count, i.e. dropout off (zeros match Poisson alone within ~1%).
    dropout_q : float, default=0.0
        Percentile of log expression at which a count has a 50% chance of being dropped.
    """

    library_mu: float
    library_sigma: float
    outlier_mu: float = 0.0
    dropout_k: float = 100.0
    dropout_q: float = 0.0

    @classmethod
    def from_counts(cls, counts: np.ndarray | sp.spmatrix, **kwargs: float) -> Self:
        """Fit library size to real raw UMI counts (cells x genes).

        `counts` must hold the same genes that will be simulated: library size depends on
        the gene panel. Extra keyword arguments set the other fields.
        """
        lib: np.ndarray = np.asarray(counts.sum(axis=1), dtype=np.float64).ravel()
        lib = lib[lib > 0]
        if lib.size == 0:
            raise ValueError("All cells have zero counts; cannot estimate library size.")
        log_lib: np.ndarray = np.log(lib)
        return cls(library_mu=float(log_lib.mean()), library_sigma=float(log_lib.std()), **kwargs)


def calibrated_k(
    grn: GRN,
    gene_means: Mapping[str, float],
    *,
    decay: float,
    scale: float = 1.0,
    k_scale: float = 1.0,
    min_mean: float = 1e-3,
) -> dict[tuple[str, str], float]:
    """Edge strengths that put each target's mean-field steady state at its real mean.

    SERGIO's production rate of a target is `sum_i |K_i| * f_i(x_i)`, where `f_i` is a
    Hill function (or 1 - Hill for repression) whose half-response is the regulator's
    mean expression (`h=None` in `sergio_rs`). At the regulators' means every `f_i` is
    0.5, so the steady state is `0.5 * sum_i |K_i| / decay`, independent of how high
    the regulators themselves are. Setting

        K_i = sign(k_i) * k_scale * 2 * decay * scale * mean(target) * |k_i| / sum_j |k_j|

    gives a steady state of `k_scale * scale * mean(target)`. The GRN's own `k` keeps
    two roles: its sign (activation / repression) and its relative magnitude among the
    regulators of the same target (how the target's production is shared). With all
    `|k|` equal further tuned with.

    Parameters
    ----------
    grn : GRN
        Directed acyclic GRN with signed `k` on each edge.
    gene_means : Mapping[str, float]
        Real mean expression per gene (raw counts per cell), for every target gene.
    decay : float
        mRNA decay rate used in the simulation (same for all genes).
    scale : float, default=1.0
        Multiplier from real counts to SERGIO expression units.
    k_scale : float, default=1.0
        Global multiplier on all strengths (1.0 = targets at `scale * mean`).
    min_mean : float, default=1e-3
        Floor on target means, so unexpressed targets still get a positive strength.

    Returns
    -------
    dict[tuple[str, str], float]
        Signed strength per `(regulator, target)` edge.

    Raises
    ------
    KeyError
        If a target gene has no entry in `gene_means`.
    """
    out: dict[tuple[str, str], float] = {}
    for target in grn.graph.nodes():
        in_edges = list(grn.graph.in_edges(target, data=True))
        if not in_edges:
            continue
        if str(target) not in gene_means:
            raise KeyError(f"No real mean for target gene {target!r}.")
        level: float = scale * max(float(gene_means[str(target)]), min_mean)
        weights = np.array([abs(float(a["k"])) for _, _, a in in_edges])
        # Edges with k == 0 carry no information on sharing: fall back to an equal split.
        share = weights / weights.sum() if weights.sum() > 0 else np.full(len(in_edges), 1 / len(in_edges))
        for (src, dst, attrs), w in zip(in_edges, share, strict=True):
            sign: float = -1.0 if float(attrs["k"]) < 0 else 1.0
            out[(str(src), str(dst))] = sign * k_scale * 2.0 * decay * level * float(w)
    return out


def simulate_adata(
    grn: GRN,
    *,
    n_cells: int = 2000,
    n_cell_types: int = 1,
    decay: float = 0.8,
    noise_s: float = 0.1,
    noise_profile: sergio_rs.NoiseSetting | TechnicalNoise | None = sergio_rs.NoiseSetting.DS6,
    mr_low_range: tuple[float, float] = (0.0, 2.0),
    mr_high_range: tuple[float, float] = (2.0, 4.0),
    safety_iter: int = 150,
    scale_iter: int = 10,
    dt: float = 0.01,
    target_sum: float | None = None,
    log1p: bool = False,
    gene_means: Mapping[str, float] | None = None,
    scale: float = 1.0,
    k_scale: float = 1.0,
    seed: int = 42,
) -> ad.AnnData:
    """Simulate scRNA-seq expression from a `GRN` using `sergio_rs`.

    Builds a `sergio_rs.GRN` from `grn.graph`, samples random basal production
    rates for master regulators, integrates the stochastic differential
    equations, and optionally applies technical noise, library-size scaling,
    and `log1p` transformation. Pre-normalized counts are always preserved in
    `adata.layers["counts"]`.

    By default `adata.X` holds raw UMI counts and the realism metrics
    (`roche.metrics`) expect: library size and sparsity are part of what a
    simulation must match, normalization would hurt.
    Pass `target_sum=1e4, log1p=True` for normalized output, e.g. for PCA plots
    against normalized real data.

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
    noise_profile : sergio_rs.NoiseSetting | TechnicalNoise | None, default=sergio_rs.NoiseSetting.DS6
        Technical noise (outlier, library-size, dropout, and UMI count conversion).
        Either a fixed SERGIO-paper preset (`sergio_rs.NoiseSetting`), or a
        `TechnicalNoise` fitted to real data, e.g. `TechnicalNoise.from_counts(real)`.
        The presets are not calibrated to any real dataset: DS6 gives ~75 UMIs per
        cell, against ~1,500 for Norman 2019 control cells on 504 genes. Pass `None`
        to keep clean steady-state expression.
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
    target_sum : float | None, default=None
        Target library size passed to `scanpy.pp.normalize_total`. `None`
        (default) skips library-size normalization.
    log1p : bool, default=False
        Whether to apply `scanpy.pp.log1p` to `adata.X` after optional
        library-size normalization.
    gene_means : Mapping[str, float] | None, default=None
        Real mean raw counts per gene. If given, edge strengths are calibrated with
        `calibrated_k` so each target's steady state sits at `k_scale * scale *
        mean`; the GRN's `k` then only sets signs and how a target's production is
        shared among its regulators. If `None`, the GRN's `k` is used as is.
    scale : float, default=1.0
        Real counts to SERGIO units (only used with `gene_means`).
    k_scale : float, default=1.0
        Global multiplier on all edge strengths, calibrated or not.
    seed : int, default=42
        Random seed used for master-regulator sampling, SDE integration, and
        technical noise.

    Returns
    -------
    ad.AnnData
        Simulated dataset of shape `(n_cells * n_cell_types, n_genes)` with
        pre-normalized counts in `layers["counts"]` and source metadata in
        `obs["source"]`. With the defaults, `X` equals `layers["counts"]`.
        With `noise_profile=None` these are clean (non-integer) expression
        values, not UMI counts.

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
    edge_k: dict[tuple[str, str], float] = (
        calibrated_k(grn, gene_means, decay=decay, scale=scale, k_scale=k_scale)
        if gene_means is not None
        else {(str(u), str(v)): k_scale * float(a["k"]) for u, v, a in grn.graph.edges(data=True)}
    )
    rs_grn = sergio_rs.GRN()
    for src, dst, attrs in grn.graph.edges(data=True):
        reg = sergio_rs.Gene(name=str(src), decay=decay)
        tar = sergio_rs.Gene(name=str(dst), decay=decay)
        rs_grn.add_interaction(
            reg=reg,
            tar=tar,
            k=edge_k[(str(src), str(dst))],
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
    if isinstance(noise_profile, TechnicalNoise):
        logger.debug("Applying custom technical noise: %s.", noise_profile)
        expr_np = sergio_rs.add_technical_noise_custom(expr_np, **asdict(noise_profile), seed=seed)
    elif noise_profile is not None:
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
        sc.pp.normalize_total(sim_adata, target_sum=target_sum) # pyrefly: ignore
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
