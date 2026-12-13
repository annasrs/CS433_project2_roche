from collections.abc import Sequence
from dataclasses import dataclass, fields
import logging
from typing import Self

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd
import polars as pl
import scanpy as sc
import scipy.sparse as sp
import sergio_rs

from roche.grn import GRN

logger: logging.Logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


@dataclass(frozen=True)
class SimParams:
    """Six continuous parameters inferred by SBI for a fixed GRN topology.

    Attributes
    ----------
    k_scale : float
        Global multiplier applied to all GRN edge weights `k`.
    noise_s : float
        Biological SDE noise amplitude passed to `sergio_rs.Sim`.
    lib_log_mean : float
        Mean of the log-normal per-cell capture/library multiplier.
    lib_log_std : float
        Standard deviation of the log-normal per-cell capture multiplier.
    drop_midpoint : float
        Inflection point (in `log1p(rate)` space) of the logistic dropout curve.
    drop_shape : float
        Steepness of the logistic dropout curve.
    """

    k_scale: float
    noise_s: float
    lib_log_mean: float
    lib_log_std: float
    drop_midpoint: float
    drop_shape: float

    @classmethod
    def names(cls) -> tuple[str, ...]:
        """Return parameter names in canonical vector order."""
        return tuple(f.name for f in fields(cls))

    @classmethod
    def from_vector(cls, values: Sequence[float] | np.ndarray) -> Self:
        """Construct `SimParams` from a 1D array ordered as `SimParams.names()`."""
        arr = [float(v) for v in np.asarray(values, dtype=np.float64).ravel()]
        names = cls.names()
        if len(arr) != len(names):
            raise ValueError(f"Expected {len(names)} values ({names}), got {len(arr)}.")
        return cls(*arr)

    def to_vector(self) -> np.ndarray:
        """Convert parameters to a 1D `float32` array in canonical order."""
        return np.asarray([getattr(self, n) for n in self.names()], dtype=np.float32)


@dataclass
class SergioSimulator:
    """Fixed-topology `sergio_rs` simulator with a continuous technical noise layer.

    `decay` and `mr_high` are held fixed here because scaling them globally is
    largely degenerate with `k_scale` and `lib_log_mean`.

    Attributes
    ----------
    edges : list[tuple[str, str, float, int]]
        Directed edges as `(source, target, base_k, hill_n)`.
    genes : list[str]
        Canonical gene order for columns of all returned matrices.
    method : str, default="unknown"
        Source GRN method label carried into `AnnData.obs["source"]`.
    decay : float, default=0.8
        Fixed mRNA decay rate assigned to every gene.
    mr_high : float, default=3.0
        Fixed upper bound for `MrProfile.from_random` (`low_range=(0, mr_high/2)`,
        `high_range=(mr_high/2, mr_high)`).
    safety_iter : int, default=150
        Burn-in iterations in `sergio_rs.Sim`.
    scale_iter : int, default=10
        Iteration scaling factor in `sergio_rs.Sim`.
    dt : float, default=0.01
        Euler-Maruyama integration step size.
    """

    edges: list[tuple[str, str, float, int]]
    genes: list[str]
    method: str = "unknown"
    decay: float = 0.8
    mr_high: float = 3.0
    safety_iter: int = 150
    scale_iter: int = 10
    dt: float = 0.01

    @classmethod
    def from_grn(
        cls,
        grn: GRN,
        *,
        valid_genes: Sequence[str] | None = None,
        decay: float = 0.8,
        mr_high: float = 3.0,
        safety_iter: int = 150,
        scale_iter: int = 10,
        dt: float = 0.01,
    ) -> Self:
        """Build a simulator by freezing the topology of an acyclic `GRN`.

        Parameters
        ----------
        grn : GRN
            Directed acyclic `GRN` instance.
        valid_genes : Sequence[str] | None, optional
            If provided (e.g., `adata.var_names`), drop edges touching genes
            outside this set.
        decay : float, default=0.8
            Fixed gene mRNA decay rate.
        mr_high : float, default=3.0
            Fixed upper bound for master-regulator basal rates.
        safety_iter : int, default=150
            Burn-in iterations for `sergio_rs.Sim`.
        scale_iter : int, default=10
            Iteration scaling factor for `sergio_rs.Sim`.
        dt : float, default=0.01
            Euler-Maruyama integration step size.

        Returns
        -------
        SergioSimulator
            Ready-to-run simulator with canonical column ordering.
        """
        if not nx.is_directed_acyclic_graph(grn.graph):
            raise ValueError("GRN contains cycles. Call grn.prune_cycles() first.")

        allowed = {str(g) for g in valid_genes} if valid_genes is not None else None
        edges: list[tuple[str, str, float, int]] = [
            (
                str(u),
                str(v),
                float(attrs.get("k", 1.0)),
                # Rust binding expects an integer Hill coefficient despite float stubs.
                int(round(float(attrs.get("n", 2.0)))),
            )
            for u, v, attrs in grn.graph.edges(data=True)
            if allowed is None or (str(u) in allowed and str(v) in allowed)
        ]
        if not edges:
            raise ValueError("No GRN edges remain after filtering to `valid_genes`.")

        genes = sorted({g for u, v, _, _ in edges for g in (u, v)})
        logger.info(
            "Initialized SergioSimulator (%s): %d genes, %d edges (decay=%.2f, mr_high=%.2f).",
            grn.method,
            len(genes),
            len(edges),
            decay,
            mr_high,
        )
        return cls(
            edges=edges,
            genes=genes,
            method=grn.method,
            decay=decay,
            mr_high=mr_high,
            safety_iter=safety_iter,
            scale_iter=scale_iter,
            dt=dt,
        )

    def extract_real_counts(
        self,
        adata: ad.AnnData,
        *,
        layer: str | None = "counts",
    ) -> np.ndarray:
        """Slice `adata` to `self.genes` in canonical order and return dense `float32` counts.

        Parameters
        ----------
        adata : ad.AnnData
            Reference dataset containing all genes in `self.genes`.
        layer : str | None, default="counts"
            Layer holding raw UMI counts. Pass `None` to read `adata.X`.

        Returns
        -------
        np.ndarray
            Dense matrix of shape `(adata.n_obs, len(self.genes))`.
        """
        sub = adata[:, self.genes]
        mat = sub.layers[layer] if layer is not None else sub.X
        if sp.issparse(mat):
            return mat.toarray().astype(np.float32)
        return np.asarray(mat, dtype=np.float32)

    def simulate_counts(
        self,
        params: SimParams | Sequence[float] | np.ndarray,
        *,
        n_cells: int = 500,
        seed: int = 0,
    ) -> np.ndarray:
        """Simulate raw UMI counts of shape `(n_cells, len(self.genes))`.

        Parameters
        ----------
        params : SimParams | Sequence[float] | np.ndarray
            Parameter instance or 1D vector ordered as `SimParams.names()`.
        n_cells : int, default=500
            Number of cells to simulate.
        seed : int, default=0
            Random seed for `sergio_rs` and the technical noise layer.

        Returns
        -------
        np.ndarray
            Integer-valued UMI count matrix (`float32`) aligned to `self.genes`.
        """
        p = params if isinstance(params, SimParams) else SimParams.from_vector(params)

        # 1. Build the sergio_rs graph with rescaled interaction weights.
        rs_grn = sergio_rs.GRN()
        for src, dst, base_k, hill_n in self.edges:
            rs_grn.add_interaction(
                reg=sergio_rs.Gene(name=src, decay=self.decay),
                tar=sergio_rs.Gene(name=dst, decay=self.decay),
                k=base_k * p.k_scale,
                h=None,
                n=hill_n,
            )
        rs_grn.set_mrs()

        # 2. Sample master-regulator basal rates and integrate the SDE.
        mr_profile = sergio_rs.MrProfile.from_random(
            rs_grn,
            num_cell_types=1,
            low_range=(0.0, 0.5 * self.mr_high),
            high_range=(0.5 * self.mr_high, self.mr_high),
            seed=seed,
        )
        sim = sergio_rs.Sim(
            rs_grn,
            num_cells=n_cells,
            noise_s=p.noise_s,
            safety_iter=self.safety_iter,
            scale_iter=self.scale_iter,
            dt=self.dt,
            seed=seed,
        )
        df_pl: pl.DataFrame = sim.simulate(mr_profile)
        sim_genes: list[str] = df_pl["Genes"].to_list()
        expr_g_x_c: np.ndarray = df_pl.drop("Genes").to_numpy()

        # Align columns to `self.genes` and guard against rare SDE numerical blowups.
        idx_map = {g: i for i, g in enumerate(sim_genes)}
        aligned = np.asarray(
            [expr_g_x_c[idx_map[g]] for g in self.genes], dtype=np.float64
        ).T
        aligned = np.clip(np.nan_to_num(aligned, nan=0.0, posinf=1e4, neginf=0.0), 0.0, 1e4)

        # 3. Continuous technical noise: capture scaling -> logistic dropout -> Poisson UMI.
        rng = np.random.default_rng(seed)
        lib_mult = rng.lognormal(mean=p.lib_log_mean, sigma=p.lib_log_std, size=(n_cells, 1))
        rate = np.clip(aligned * lib_mult, 0.0, 1e5)

        logits = np.clip(p.drop_shape * (np.log1p(rate) - p.drop_midpoint), -30.0, 30.0)
        p_keep = 1.0 / (1.0 + np.exp(-logits))
        keep_mask = rng.random(rate.shape) < p_keep
        return rng.poisson(rate * keep_mask).astype(np.float32)

    def simulate_anndata(
        self,
        params: SimParams | Sequence[float] | np.ndarray,
        *,
        n_cells: int = 500,
        seed: int = 0,
        log1p: bool = True,
        label: str | None = None,
    ) -> ad.AnnData:
        """Simulate counts and wrap them in an `AnnData` for plotting or Scanpy.

        Raw UMI counts stay in `layers["counts"]`; if `log1p=True`, `adata.X`
        holds `log1p(counts)` without small-panel `normalize_total` distortion.
        """
        counts = self.simulate_counts(params, n_cells=n_cells, seed=seed)
        sim_ad = ad.AnnData(
            X=counts.copy(),
            var=pd.DataFrame(index=pd.Index(self.genes, name="gene")),
        )
        sim_ad.layers["counts"] = counts
        sim_ad.obs["source"] = label or f"sergio_rs ({self.method})"
        if log1p:
            sc.pp.log1p(sim_ad)
        return sim_ad
