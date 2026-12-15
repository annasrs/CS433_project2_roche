# src/roche/sim.py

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
    """Seven continuous parameters inferred by SBI for a fixed GRN topology.

    Attributes
    ----------
    k_scale : float
        Global multiplier applied to all GRN edge weights `k`.
    noise_s : float
        Biological SDE noise amplitude passed to `sergio_rs.Sim`.
    outlier_mu : float
        Log-normal mean for SERGIO outlier-gene amplification.
    library_mu : float
        Log-normal mean of per-cell target library size (sum across panel genes).
    library_sigma : float
        Log-normal standard deviation of per-cell target library size.
    dropout_k : float
        Shape (steepness) of SERGIO's logistic dropout curve.
    dropout_q : float
        Percentile/quantile setting the logistic dropout inflection point.
    """

    k_scale: float
    noise_s: float
    outlier_mu: float
    library_mu: float
    library_sigma: float
    dropout_k: float
    dropout_q: float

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
    """Fixed-topology `sergio_rs` simulator using Rust's custom technical noise.

    `decay` and `mr_high` are held fixed because global expression scaling is
    absorbed by `library_mu` inside `sergio_rs.add_technical_noise_custom`.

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
    safety_iter : int, default=80
        Burn-in iterations in `sergio_rs.Sim`.
    scale_iter : int, default=6
        Iteration scaling factor in `sergio_rs.Sim`.
    dt : float, default=0.01
        Euler-Maruyama integration step size.
    """

    edges: list[tuple[str, str, float, int]]
    genes: list[str]
    method: str = "unknown"
    decay: float = 0.8
    mr_high: float = 3.0
    safety_iter: int = 80
    scale_iter: int = 6
    dt: float = 0.01

    @classmethod
    def from_grn(
        cls,
        grn: GRN,
        *,
        valid_genes: Sequence[str] | None = None,
        decay: float = 0.8,
        mr_high: float = 3.0,
        safety_iter: int = 80,
        scale_iter: int = 6,
        dt: float = 0.01,
    ) -> Self:
        """Build a simulator by freezing the topology of an acyclic `GRN`."""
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
        """Slice `adata` to `self.genes` in canonical order and return dense `float32` counts."""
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
        """Simulate raw UMI counts of shape `(n_cells, len(self.genes))`."""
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

        # Align rows to `self.genes` in (n_genes, n_cells) C-contiguous float64 for Rust.
        idx_map = {g: i for i, g in enumerate(sim_genes)}
        aligned = np.ascontiguousarray(
            [expr_g_x_c[idx_map[g]] for g in self.genes], dtype=np.float64
        )
        aligned = np.clip(
            np.nan_to_num(aligned, nan=0.0, posinf=1e4, neginf=0.0), 0.0, 1e4
        )
        # sergio_rs's count sampling returns -1 instead of 0 for expression below ~1e-16
        # (strongly repressed genes reach 1e-20). A rate of 1e-12 gives 0 counts with
        # probability 1 - 1e-12, so zeroing below it changes no distribution.
        aligned = np.ascontiguousarray(np.where(aligned < 1e-12, 0.0, aligned))

        # 3. Apply SERGIO's native Rust technical noise (outliers, library size, dropout, UMI).
        counts_g_x_c = sergio_rs.add_technical_noise_custom(
            aligned,
            p.outlier_mu,
            p.library_mu,
            p.library_sigma,
            p.dropout_k,
            p.dropout_q,
            seed,
        )
        counts = np.asarray(counts_g_x_c, dtype=np.float32).T
        if (counts < 0).any():
            raise FloatingPointError("sergio_rs technical noise returned negative counts.")
        return counts

    def simulate_anndata(
        self,
        params: SimParams | Sequence[float] | np.ndarray,
        *,
        n_cells: int = 500,
        seed: int = 0,
        log1p: bool = True,
        label: str | None = None,
    ) -> ad.AnnData:
        """Simulate counts and wrap them in an `AnnData` for plotting or Scanpy."""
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
