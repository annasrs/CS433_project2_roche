import logging
from collections.abc import Mapping, Sequence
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

# Name prefix of hidden driver genes (see `simulate_adata(hidden_drivers=True)`).
DRIVER_PREFIX: str = "__driver__"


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
    hill_n: int | None = None,
    hidden_drivers: bool = False,
    extra_genes: Sequence[str] | None = None,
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
    hill_n : int | None, default=None
        Hill coefficient for every edge, overriding the GRN's per-edge `n`. Must be an
        integer: `sergio_rs` rejects non-integer coefficients.
    hidden_drivers : bool, default=False
        Give every master regulator (gene without a regulator in `grn`) its own hidden
        driver gene, with one edge driver -> gene calibrated like any other edge. The
        drivers become `sergio_rs`'s master regulators (whose basal rates can only be
        drawn at random), and every real gene becomes a target whose mean is set by
        `calibrated_k`. Drivers are removed before technical noise, so they take no
        part of the library size and never appear in the output. One driver per gene,
        never shared, so drivers create no co-variation between real genes. Requires
        `gene_means`.
    extra_genes : Sequence[str] | None, default=None
        Genes to simulate that have no edge in `grn` (only with `hidden_drivers`): each
        gets its own driver, so it is simulated independently at its real mean.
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
    extra: list[str] = [str(g) for g in (extra_genes or []) if g not in grn.graph]
    if (hidden_drivers or extra) and gene_means is None:
        raise ValueError("hidden_drivers and extra_genes require gene_means.")
    if extra and not hidden_drivers:
        raise ValueError("extra_genes (genes without edges) can only be simulated with hidden_drivers.")
    if grn.graph.number_of_edges() == 0 and not extra:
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
            n=hill_n if hill_n is not None else int(round(float(attrs.get("n", 2.0)))),
        )
    if hidden_drivers:
        # One driver per master regulator and per extra gene; its edge gets the full
        # calibrated budget of the gene (single regulator, share 1).
        driven: list[str] = grn.roots() + extra
        for gene in driven:
            level: float = scale * max(float(gene_means[gene]), 1e-3)  # type: ignore[index]
            rs_grn.add_interaction(
                reg=sergio_rs.Gene(name=f"{DRIVER_PREFIX}{gene}", decay=decay),
                tar=sergio_rs.Gene(name=gene, decay=decay),
                k=k_scale * 2.0 * decay * level,
                h=None,
                n=hill_n if hill_n is not None else 2,
            )
        logger.debug("Added %d hidden drivers (%d extra genes).", len(driven), len(extra))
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
    if hidden_drivers:
        # Drop drivers before technical noise: library-size scaling shares each cell's
        # total among all rows, so drivers left in would take counts from real genes.
        df_pl = df_pl.filter(~pl.col("Genes").str.starts_with(DRIVER_PREFIX))
    gene_names: list[str] = df_pl["Genes"].to_list()
    expr_np: np.ndarray = df_pl.drop("Genes").to_numpy()  # (n_genes, total_cells)

    # 4. Optionally apply technical noise (outliers, library size, dropout, UMI counts).
    if noise_profile is not None:
        # sergio_rs's count sampling returns -1 instead of 0 for expression below ~1e-16
        # (repressed genes reach 1e-20 with Hill n >= 3). A rate of 1e-12 gives 0 counts with
        # probability 1 - 1e-12, so zeroing below it changes no distribution.
        expr_np = np.where(expr_np < 1e-12, 0.0, expr_np)
    if isinstance(noise_profile, TechnicalNoise):
        logger.debug("Applying custom technical noise: %s.", noise_profile)
        expr_np = sergio_rs.add_technical_noise_custom(expr_np, **asdict(noise_profile), seed=seed)
    elif noise_profile is not None:
        logger.debug("Applying technical noise preset: %s.", noise_profile)
        expr_np = sergio_rs.add_technical_noise(expr_np, noise_profile, seed=seed)
    else:
        logger.debug("Skipping technical noise (noise_profile=None).")
    if noise_profile is not None and (np.asarray(expr_np) < 0).any():
        raise FloatingPointError("sergio_rs technical noise returned negative counts.")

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


@dataclass(frozen=True)
class SimParams:
    """Global SERGIO parameters: the single parameter set that Bayesian optimization tunes.

    Per-edge strengths are not tuned: with `gene_means`, `calibrated_k` derives every edge's
    `K` from the target's real mean, the edge's sign and its share among the target's
    regulators, and `k_scale` / `scale` rescale them all at once. Library size is not here
    either: it is fitted to the real cells (`TechnicalNoise.from_counts`), not tuned.

    Attributes
    ----------
    scale : float, default=1.0
        Real counts to SERGIO expression units. Multiplies calibrated target levels and the
        master-regulator rate ranges alike, so it changes absolute levels (hence the relative
        size of SERGIO's intrinsic noise and the effect of clipping at 0) but not the ratio
        of targets to master regulators.
    k_scale : float, default=1.0
        Global multiplier on all edge strengths (1.0 = targets at their calibrated means).
    mr_scale : float, default=1.0
        Extra multiplier on the master-regulator rate ranges, relative to the targets. Rates
        are drawn by `sergio_rs.MrProfile.from_random` from `(0, 2)` and `(2, 4)` times
        `scale * mr_scale`; per-gene rates are not possible in `sergio_rs`.
    decay : float, default=0.8
        mRNA decay rate of every gene. Calibrated target means do not depend on it (it is
        part of the `K` rule); master-regulator levels and the dynamics do.
    noise_s : float, default=0.1
        Intrinsic (biological) noise amplitude of SERGIO's SDE.
    hill_n : int, default=2
        Hill coefficient of every edge (integer, enforced by `sergio_rs`).
    dropout_k : float, default=100.0
        Steepness of logistic dropout (100 with `dropout_q=0` = dropout off).
    dropout_q : float, default=0.0
        Percentile of log expression with 50% dropout probability.
    outlier_mu : float, default=0.0
        Log-mean multiplier of outlier genes in technical noise.
    safety_iter, scale_iter, dt
        SDE burn-in iterations, sampling factor and step size; fixed, not tuned.
    """

    scale: float = 1.0
    k_scale: float = 1.0
    mr_scale: float = 1.0
    decay: float = 0.8
    noise_s: float = 0.1
    hill_n: int = 2
    dropout_k: float = 100.0
    dropout_q: float = 0.0
    outlier_mu: float = 0.0
    safety_iter: int = 150
    scale_iter: int = 10
    dt: float = 0.01

    def updated(self, **changes: float) -> Self:
        """Copy with some fields changed (e.g. a BO trial's suggestions); ints are rounded."""
        unknown = set(changes) - set(asdict(self))
        if unknown:
            raise KeyError(f"Unknown SimParams fields: {sorted(unknown)}")
        ints = {"hill_n", "safety_iter", "scale_iter"}
        fixed = {k: int(round(v)) if k in ints else float(v) for k, v in changes.items()}
        return type(self)(**(asdict(self) | fixed))

    def mr_ranges(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Master-regulator (low, high) rate ranges for `MrProfile.from_random`."""
        m: float = self.scale * self.mr_scale
        return (0.0, 2.0 * m), (2.0 * m, 4.0 * m)


@dataclass(frozen=True)
class Dim:
    """One search-space dimension for Bayesian optimization."""

    low: float
    high: float
    log: bool = True
    integer: bool = False


# Proposed BO search space. 
SEARCH_SPACE: dict[str, Dim] = {
    "scale": Dim(1.0, 1000.0),
    "k_scale": Dim(0.25, 4.0),
    "mr_scale": Dim(0.1, 10.0),
    "decay": Dim(0.2, 5.0),
    "noise_s": Dim(0.01, 3.0),
    "hill_n": Dim(1, 4, log=False, integer=True),
}
# Technical dropout, off by default; add to the search to test it.
DROPOUT_SPACE: dict[str, Dim] = {
    "dropout_k": Dim(0.5, 100.0),
    "dropout_q": Dim(0.0, 90.0, log=False),
}


def simulate_with_params(
    grn: GRN,
    params: SimParams,
    *,
    n_cells: int,
    library: TechnicalNoise,
    gene_means: Mapping[str, float] | None = None,
    genes: list[str] | None = None,
    hidden_drivers: bool = False,
    seed: int = 0,
) -> ad.AnnData:
    """Simulate raw UMI counts from a `SimParams` (the entry point for optimization).

    Parameters
    ----------
    grn : GRN
        Directed acyclic GRN with signed `k` on each edge.
    params : SimParams
        Global parameters (see `SEARCH_SPACE` for the tuned ones).
    n_cells : int
        Number of cells (use the size of the real sample it is compared against).
    library : TechnicalNoise
        Library size fitted to real cells; its dropout and outlier fields are replaced by
        those of `params`.
    gene_means : Mapping[str, float] | None, optional
        Real mean counts per gene for `calibrated_k`. `None` uses the GRN's raw `k`.
    genes : list[str] | None, optional
        Return the genes in this order; default: `sergio_rs` order. Without hidden
        drivers they must all be GRN nodes; with them, genes outside the GRN are
        simulated too (each through its own driver, at its real mean).
    hidden_drivers : bool, default=False
        See `simulate_adata`. Requires `gene_means`.
    seed : int, default=0
        Simulation seed (also redraws master-regulator rates).

    Returns
    -------
    ad.AnnData
        Raw UMI counts in `X` (cells x genes).
    """
    low, high = params.mr_ranges()
    noise = TechnicalNoise(
        library_mu=library.library_mu,
        library_sigma=library.library_sigma,
        outlier_mu=params.outlier_mu,
        dropout_k=params.dropout_k,
        dropout_q=params.dropout_q,
    )
    sim = simulate_adata(
        grn,
        n_cells=n_cells,
        decay=params.decay,
        noise_s=params.noise_s,
        noise_profile=noise,
        mr_low_range=low,
        mr_high_range=high,
        safety_iter=params.safety_iter,
        scale_iter=params.scale_iter,
        dt=params.dt,
        gene_means=gene_means,
        scale=params.scale,
        k_scale=params.k_scale,
        hill_n=params.hill_n,
        hidden_drivers=hidden_drivers,
        extra_genes=genes if hidden_drivers else None,
        seed=seed,
    )
    return sim if genes is None else sim[:, genes].copy()
