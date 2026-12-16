# src/roche/grn.py

import logging
import pickle
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self, TypeVar

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd
import scanpy as sc
import scipy as sp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

T = TypeVar("T")


def _iter_progress(
    items: Iterable[T],
    *,
    description: str,
    total: int | None = None,
    enabled: bool = False,
) -> Iterator[T]:
    """Iterate with an optional Lightning-style Rich progress bar or marimo bar."""
    if not enabled:
        yield from items
        return

    if total is None and hasattr(items, "__len__"):
        total = len(items)  # type: ignore[arg-type]

    # Use marimo's native progress bar inside notebooks so updates stream live.
    try:
        import marimo as mo

        if mo.running_in_notebook():
            yield from mo.status.progress_bar(
                items,
                title=description,
                total=total,
                show_rate=True,
                show_eta=True,
            )
            return
    except ImportError:
        pass

    # Fall back to PyTorch Lightning-style Rich progress bar in terminals.
    try:
        from rich.progress import (
            BarColumn,
            MofNCompleteColumn,
            Progress,
            SpinnerColumn,
            TaskProgressColumn,
            TextColumn,
            TimeElapsedColumn,
            TimeRemainingColumn,
        )

        progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(bar_width=30),
            MofNCompleteColumn(),
            TaskProgressColumn(),
            TextColumn("•"),
            TimeElapsedColumn(),
            TextColumn("<"),
            TimeRemainingColumn(),
        )
        with progress:
            task_id = progress.add_task(description, total=total)
            for item in items:
                yield item
                progress.advance(task_id)
    except ImportError:
        yield from items


@dataclass
class GRN:
    """Editable directed GRN. Potentially inferred from scRNAseq data.

    Attributes
    ----------
    graph: nx.DiGraph
        Directed acyclic graph where nodes are gene symbols and edges carry
        `k` (signed interaction weight) and `n` (Hill coefficient) attributes.
    method: str
        Name of the method used to build the GRN.
    symbol_to_ensg: dict[str, str] | None
        Mapping from gene symbols in `graph` back to their original ENSG identifiers.
    """

    graph: nx.DiGraph = field(default_factory=nx.DiGraph)
    method: str = "unknown"
    symbol_to_ensg: dict[str, str] | None = field(default_factory=dict)

    @staticmethod
    def _extract_ensg_map(
        adata: ad.AnnData,
        nodes: list[str],
        ensg_col: str = "ENSG",
    ) -> dict[str, str] | None:
        """Extract a gene-symbol to ENSG mapping from `adata.var` if available."""
        if ensg_col not in adata.var:
            return None
        col: pd.Series = adata.var[ensg_col]
        return {node: str(col[node]) for node in nodes if node in col.index}

    @staticmethod
    def _build_dag(
        candidates: list[tuple[str, str, float, dict[str, Any]]],
        *,
        max_edges: int | None = None,
        default_n: float = 2.0,
    ) -> nx.DiGraph:
        """Greedily construct a DAG from pre-sorted candidate edges.

        Parameters
        ----------
        candidates : list[tuple[str, str, float, dict[str, Any]]]
            Edges ordered from strongest to weakest as `(src, dst, k, extra_attrs)`.
        max_edges : int | None, optional
            Stop once the DAG reaches this many edges. If None, try all candidates.
        default_n : float, default=2.0
            Default Hill coefficient `n` assigned to each edge.

        Returns
        -------
        nx.DiGraph
            A directed acyclic graph with `k` and `n` attributes on every edge.
        """
        dag: nx.DiGraph = nx.DiGraph()
        for src, dst, k, extra in candidates:
            if max_edges is not None and dag.number_of_edges() >= max_edges:
                break
            if src == dst:
                continue
            dag.add_edge(src, dst, k=round(float(k), 3), n=float(default_n), **extra)
            if not nx.is_directed_acyclic_graph(dag):
                dag.remove_edge(src, dst)
        return dag

    def roots(self) -> list[str]:
        """Return genes with no incoming edges (master regulators).

        Returns
        -------
        list[str]
            Gene symbols with in-degree 0 in `self.graph`.
        """
        return [str(g) for g in self.graph.nodes() if self.graph.in_degree(g) == 0]

    def prune_cycles(self, weight_attr: str = "k") -> list[tuple[str, str]]:
        """Remove the weakest edges in any cycles introduced by manual edits.

        Parameters
        ----------
        weight_attr : str, default="k"
            Edge attribute whose absolute value determines the weakest edge in
            each detected cycle.

        Returns
        -------
        list[tuple[str, str]]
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
        """Serialize this `GRN` instance to a pickle file.

        Parameters
        ----------
        path : str | Path
            Destination file path (parent directories are created if needed).

        Returns
        -------
        Path
            Path to the written pickle file.
        """
        out: Path = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)
        return out

    @classmethod
    def load_pickle(cls, path: str | Path) -> Self:
        """Load a pickled `GRN` instance from disk.

        Parameters
        ----------
        path : str | Path
            Path to the `.pkl` file.

        Returns
        -------
        GRN
            Deserialized `GRN` instance.

        Raises
        ------
        TypeError
            If the unpickled object is not an instance of `cls`.
        """
        with Path(path).open("rb") as fh:
            obj: Any = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(obj).__name__}.")
        return obj

    @classmethod
    def from_perturbed_de(
        cls,
        adata: ad.AnnData,
        pert_colname: str = "pert",
        *,
        control_label: str = "control",
        regulators: list[str] | None = None,
        min_cells: int = 20,
        padj_thresh: float = 0.05,
        lfc_thresh: float = 0.5,
        max_targets_per_reg: int = 15,
        default_n: float = 2.0,
        ensg_col: str = "ENSG",
        show_progress: bool = False,
    ) -> Self:
        """Infer a signed DAG from single-gene perturbation differential expression.

        Runs a t-test via `scanpy.tl.rank_genes_groups` comparing each single-gene
        perturbation against control cells, keeps the top significant targets by
        absolute test score, and greedily drops cycle-forming edges.

        Parameters
        ----------
        adata : ad.AnnData
            Library-size normalized and log1p-transformed `AnnData` containing
            perturbation labels in `adata.obs`.
        pert_colname : str, default="pert"
            Name of the column in `adata.obs` holding perturbation identities.
        control_label : str, default="control"
            Value in in the perturbed info column identifying unperturbed control cells.
        regulators : list[str] | None, optional
            Single-gene perturbations to test. If `None`, inferred from unique
            non-control, non-combinatorial labels present in `adata.var_names`.
        min_cells : int, default=20
            Minimum number of cells required for a perturbation group to be tested.
        padj_thresh : float, default=0.05
            Benjamini-Hochberg adjusted p-value cutoff.
        lfc_thresh : float, default=0.5
            Minimum absolute log2 fold change required to keep an edge.
        max_targets_per_reg : int, default=15
            Maximum number of outgoing edges retained per regulator.
        default_n : float, default=2.0
            Hill coefficient `n` stored on each edge.
        ensg_col : str, default="ENSG"
            Optional column in `adata.var` containing ENSG identifiers.
        show_progress : bool, default=False
                    Whether to display a progress bar while collecting DE target hits.

        Returns
        -------
        GRN
            Inferred GRN with `method="perturbed_de"`.

        Raises
        ------
        ValueError
            If `pert_colname` is missing or no perturbations meet `min_cells`.
        """
        if pert_colname not in adata.obs:
            raise ValueError(f"Column '{pert_colname}' not found in adata.obs.")

        logger.info(
            "Starting perturbed DE inference on %d cells x %d genes.",
            adata.n_obs,
            adata.n_vars,
        )

        # Discover candidate regulators: Builds a set of valid gene names in adata.var_names. If the caller didn't pass an explicit regulators list, it scans adata.obs[pert_colname] for single-gene perturbations—excluding control_label, any combinatorial perturbation containing "+", and any guide target not actually measured in adata.var_names.
        var_set: set[str] = {str(g) for g in adata.var_names}
        if regulators is None:
            regulators = sorted(
                str(p)
                for p in adata.obs[pert_colname].unique()
                if p != control_label and "+" not in str(p) and str(p) in var_set
            )
        logger.debug(f"Number of regulators: {len(regulators)}")

        # Filter out under-sampled perturbations: Counts cells per perturbation and drops anything below min_cells (default 20). Groups with only a handful of cells produce noisy variance estimates in a t-test and can generate unstable fold changes or NaN test scores.
        counts: pd.Series = adata.obs[pert_colname].value_counts()
        valid_regs: list[str] = [
            g for g in regulators if g in var_set and int(counts.get(g, 0)) >= min_cells
        ]
        if not valid_regs:
            raise ValueError(f"No valid regulators with at least {min_cells} cells.")

        logger.debug(
            "Filtered out regulators with too few perturbed cells, %d/%d left.",
            len(valid_regs),
            len(regulators),
        )

        # Work on a copy of only the tested groups + controls so caller's adata (or view) is untouched.
        keep_groups = set(valid_regs) | {control_label}
        de_adata = adata[adata.obs[pert_colname].isin(keep_groups)].copy()
        logger.info(
            "Running t-test DE for %d/%d regulators against '%s' (%d control cells).",
            len(valid_regs),
            len(regulators),
            control_label,
            int(counts.get(control_label, 0)),
        )

        # Run differential expression against controls
        sc.tl.rank_genes_groups(
            de_adata,
            groupby=pert_colname,
            groups=valid_regs,
            reference=control_label,
            method="t-test",
        )

        # Filter and cap targets per regulator: Loops over each regulator and pulls its DE table via `sc.get.rank_genes_groups_df`. It strips out self-loops (df["names"] != reg, in CRISPRa, the perturbed gene itself is almost always the strongest hit, which would create a self-edge), applies the padj_thresh and lfc_thresh cutoffs, and takes the top max_targets_per_reg genes ranked by scores.abs(). Sorting by absolute score ensures both upregulated (positive) and downregulated (negative) targets are retained. Each surviving hit is stored as (reg, target, logfoldchange, metadata).
        candidates: list[tuple[str, str, float, dict[str, Any]]] = []
        for reg in _iter_progress(
            valid_regs,
            description="Extracting DE edges",
            total=len(valid_regs),
            enabled=show_progress,
        ):
            df: pd.DataFrame = sc.get.rank_genes_groups_df(de_adata, group=reg)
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
                candidates.append(
                    (
                        reg,
                        str(row.names),
                        float(row.logfoldchanges),
                        {"score": float(row.abs_score), "padj": float(row.pvals_adj)},
                    )
                )

        logger.info(
            "Collected %d candidate DE edges (padj < %.3g, |lfc| > %.2f).",
            len(candidates),
            padj_thresh,
            lfc_thresh,
        )

        # Resolve cycles globally, and instantiate GRN: Sorts all candidate edges across all regulators by score descending before calling _build_dag. Sorting globally means that if two edges conflict and form a cycle (A → B and B → A), the statistically stronger edge wins regardless of alphabetical regulator order. Finally, it extracts any available ENSG mappings for the surviving nodes and returns the GRN dataclass.
        candidates.sort(key=lambda item: item[3]["score"], reverse=True)
        dag: nx.DiGraph = cls._build_dag(candidates, default_n=default_n)
        nodes: list[str] = [str(node) for node in dag.nodes()]
        roots: int = sum(1 for n in nodes if dag.in_degree(n) == 0)
        logger.info(
            "Built perturbed_de GRN: %d nodes, %d edges, %d roots.",
            len(nodes),
            dag.number_of_edges(),
            roots,
        )
        return cls(
            graph=dag,
            method="perturbed_de",
            symbol_to_ensg=cls._extract_ensg_map(adata, nodes, ensg_col=ensg_col),
        )

    @classmethod
    def from_ridge(
        cls,
        adata: ad.AnnData,
        *,
        regulators: list[str] | None = None,
        alpha: float = 10.0,
        max_edges: int = 1000,
        default_n: float = 2.0,
        ensg_col: str = "ENSG",
        show_progress: bool = False,
    ) -> Self:
        """Infer a signed DAG using L2-regularized linear regression per target gene.

        This approach is the linear regression core behind CellOracle, and classic regularized network
        inference methods like Inferelator. For each target gene y_j, it models expression across cells
        as a weighted linear combination of candidate regulators X_{-j}:

        Works on both observational and perturbed scRNA-seq data. Standardizes
        all genes to zero mean and unit variance, fits a Ridge model predicting
        each target gene from `regulators`, and greedily adds the strongest edges
        by absolute coefficient while maintaining acyclicity.

        Parameters
        ----------
        adata : ad.AnnData
            Library-size normalized, log1p-transformed, and gene-subsetted
            AnnData.
        regulators : list[str] | None, optional
            Genes allowed to act as predictors (sources). If None, all genes in
            `adata.var_names` are treated as candidate regulators.
        alpha : float, default=10.0
            L2 regularization strength passed to `sklearn.linear_model.Ridge`.
        max_edges : int, default=1000
            Target number of edges in the resulting DAG.
        default_n : float, default=2.0
            Hill coefficient `n` stored on each edge.
        ensg_col : str, default="ENSG"
            Optional column in `adata.var` containing ENSG identifiers.
        show_progress : bool, default=False
                    Whether to display a progress bar over target-gene regressions.

        Returns
        -------
        GRN
            Inferred GRN with `method="ridge"`.

        Raises
        ------
        ValueError
            If fewer than 2 genes are present or no `regulators` overlap with
            `adata.var_names`.
        """
        # Validate gene panel and resolve regulators: Extracts adata.var_names and ensures at least two genes exist. If regulators is None, every gene in panel is allowed to act as a predictor; otherwise, it filters regulators to genes actually present in adata.var_names while deduplicating with dict.fromkeys so no predictor column is duplicated in the design matrix.
        panel: list[str] = [str(g) for g in adata.var_names]
        if len(panel) < 2:
            raise ValueError("Need at least 2 genes in adata.var_names.")

        valid_regs: list[str] = (
            panel
            if regulators is None
            else list(dict.fromkeys(r for r in regulators if r in panel))
        )
        if not valid_regs:
            raise ValueError(
                "None of the provided regulators exist in adata.var_names."
            )

        logger.info(
            "Starting Ridge GRN inference: %d cells, %d target genes, %d regulators (alpha=%.2f).",
            adata.n_obs,
            len(panel),
            len(valid_regs),
            alpha,
        )

        # Densify and standardize expression: Converts adata.X to a DataFrame and applies StandardScaler across cells (axis=0). Standardizing puts high-expression housekeeping genes and low-expression transcription factors on the exact same unit-variance scale, which is essential because _build_dag ranks edges globally by abs(coef). (If a gene happens to have zero variance across cells, scikit-learn sets its scaled column to 0.0, safely yielding a 0.0 coeff rather than NaN.)
        if sp.sparse.issparse(adata.X):
            logger.debug(
                "Densifying sparse adata.X (%s) for StandardScaler.", adata.X.shape
            )
            raw_x: np.ndarray = adata.X.toarray()
        else:
            raw_x = np.asarray(adata.X, dtype=np.float64)
        scaled_x: np.ndarray = StandardScaler().fit_transform(raw_x)
        scaled: pd.DataFrame = pd.DataFrame(
            scaled_x, index=adata.obs_names, columns=panel
        )

        # Fit per-target Ridge regressions: Iterates over every target in panel, excludes target itself from preds to prevent self-loops, fits Ridge(alpha=alpha), and records (reg, target, coef, {}) for every predictor. Note that the metadata dictionary is empty here because Ridge coefficients themselves serve as the edge weights, unlike from_perturbed_de which stores separate test scores and p-values.
        candidates: list[tuple[str, str, float, dict[str, Any]]] = []
        for target in _iter_progress(
            panel,
            description="Fitting Ridge models",
            total=len(panel),
            enabled=show_progress,
        ):
            preds: list[str] = [r for r in valid_regs if r != target]
            if not preds:
                continue
            model: Ridge = Ridge(alpha=alpha).fit(scaled[preds], scaled[target])
            for reg, coef in zip(preds, model.coef_, strict=True):
                candidates.append((reg, target, float(coef), {}))

        # Sort globally, enforce acyclicity, and instantiate GRN: Sorts all candidate pairs across the entire panel by abs(coef) descending and passes them to _build_dag with max_edges. Because candidates are sorted by magnitude, whenever two directed edges would close a loop, the stronger association is kept and the weaker reverse or feedback edge is dropped. Finally, it attaches any available ENSG IDs for the surviving nodes and returns the GRN instance.
        candidates.sort(key=lambda item: abs(item[2]), reverse=True)
        dag: nx.DiGraph = cls._build_dag(
            candidates, max_edges=max_edges, default_n=default_n
        )
        nodes: list[str] = [str(node) for node in dag.nodes()]
        roots: int = sum(1 for n in nodes if dag.in_degree(n) == 0)
        logger.info(
            "Built ridge GRN: %d nodes, %d edges, %d roots.",
            len(nodes),
            dag.number_of_edges(),
            roots,
        )
        return cls(
            graph=dag,
            method="ridge",
            symbol_to_ensg=cls._extract_ensg_map(adata, nodes, ensg_col=ensg_col),
        )

    @classmethod
    def from_regdiffusion(
        cls,
        adata: ad.AnnData,
        *,
        regulators: list[str] | None = None,
        pert_col: str | None = None,
        control_label: str = "control",
        min_cells: int = 20,
        sign_from_corr: bool = True,
        n_steps: int = 400,
        device: str | None = None,
        max_edges: int = 1000,
        k_range: tuple[float, float] = (0.5, 3.0),
        default_n: float = 2.0,
        ensg_col: str = "ENSG",
        layer: str | None = "counts",
        seed: int = 0,
        show_progress: bool = False,
    ) -> Self:
        """Infer a signed DAG using a denoising diffusion model (RegDiffusion).

        Trains `RegDiffusionTrainer` on `adata` to learn a non-negative gene
        adjacency matrix. Edge signs (+1 activation, -1 repression) are assigned
        from single-gene perturbation shifts when `pert_col` is provided, and
        optionally fall back to pairwise Pearson correlation signs otherwise.

        Parameters
        ----------
        adata : ad.AnnData
            Log1p-transformed, gene-subsetted AnnData. Both dense arrays and
            SciPy sparse matrices in `adata.X` are supported.
        regulators : list[str] | None, optional
            Genes allowed to act as sources. If None, all genes in
            `adata.var_names` are treated as candidate regulators.
        pert_col : str | None, optional
            Column in `adata.obs` holding perturbation labels. When provided,
            single-gene perturbation shifts relative to `control_label` orient
            edge signs for perturbed regulators.
        control_label : str, default="control"
            Value in `pert_col` identifying unperturbed control cells.
        min_cells : int, default=20
            Minimum cells required for a perturbation group to determine edge
            signs when `pert_col` is used.
        sign_from_corr : bool, default=True
            If True, use the sign of pairwise Pearson correlation across cells
            for any regulator without perturbation shift data. If False, those
            edges default to positive (+1.0).
        n_steps : int, default=400
            Number of training iterations passed to `RegDiffusionTrainer`.
        device : str | None, optional
            PyTorch device (`"cuda"`, `"mps"`, or `"cpu"`). If None, uses
            `"cuda"` when available and `"cpu"` otherwise.
        max_edges : int, default=1000
            Target number of edges in the resulting DAG.
        k_range : tuple[float, float], default=(0.5, 3.0)
            Min and max magnitude used when linearly rescaling raw diffusion
            adjacency weights into SERGIO `k` values.
        default_n : float, default=2.0
            Hill coefficient `n` stored on each edge.
        ensg_col : str, default="ENSG"
            Optional column in `adata.var` containing ENSG identifiers.
        seed : int, default=0
            Random seed for PyTorch initialization.
        show_progress : bool, default=False
            Whether to display status/progress indicators during edge extraction.

        Returns
        -------
        GRN
            Inferred GRN with `method="regdiffusion"`.

        Raises
        ------
        ImportError
            If `regdiffusion` or `torch` is not installed.
        ValueError
            If fewer than 2 genes are present, no `regulators` overlap with
            `adata.var_names`, or `pert_col` is specified but missing.
        """
        try:
            import regdiffusion as rd
            import torch
        except ImportError as exc:
            raise ImportError(
                "RegDiffusion inference requires `regdiffusion` and `torch`."
            ) from exc

        panel: list[str] = [str(g) for g in adata.var_names]
        if len(panel) < 2:
            raise ValueError("Need at least 2 genes in adata.var_names.")

        valid_regs: list[str] = (
            panel
            if regulators is None
            else list(dict.fromkeys(r for r in regulators if r in panel))
        )
        if not valid_regs:
            raise ValueError(
                "None of the provided regulators exist in adata.var_names."
            )

        resolved_device: str = (
            device
            if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        torch.manual_seed(seed)

        # RegDiffusion expects log1p(raw counts); fall back to adata.X if layer is absent.
        from_layer = layer is not None and layer in adata.layers
        if from_layer:
            mat = adata.layers[layer]
            x_dense = mat.toarray() if sp.sparse.issparse(mat) else np.asarray(mat)
            x_rd = np.log1p(x_dense.astype(np.float32))
        else:
            x_dense = (
                adata.X.toarray()
                if sp.sparse.issparse(adata.X)
                else np.asarray(adata.X)
            )
            x_rd = x_dense.astype(np.float32)

        # Guard against all-zero genes (e.g. after subsetting to controls).
        nonzero_mask = x_rd.sum(axis=0) > 0
        if not bool(nonzero_mask.all()):
            logger.warning(
                "Dropping %d all-zero genes before RegDiffusion.",
                int((~nonzero_mask).sum()),
            )
            x_rd = x_rd[:, nonzero_mask]
            panel = [g for g, keep in zip(panel, nonzero_mask, strict=True) if keep]
            valid_regs = [r for r in valid_regs if r in panel]
        # With `X` and no gene dropped, train and sign on `adata.X` exactly as the reported
        # BO runs did: RegDiffusion preprocesses sparse and dense input along different code
        # paths, and the edge weights differ in the last digits between the two.
        use_x = not from_layer and bool(nonzero_mask.all())

        trainer = rd.RegDiffusionTrainer(
            adata.X if use_x else x_rd, n_steps=n_steps, device=resolved_device
        )
        trainer.train()

        adj: np.ndarray = np.asarray(trainer.get_adj(), dtype=float)
        logger.info(
            "RegDiffusion training complete (adj range: [%.4g, %.4g]).",
            float(adj.min()),
            float(adj.max()),
        )

        # Optional perturbation shifts for causal sign orientation.
        shifts: dict[str, np.ndarray] = {}
        if pert_col is not None:
            if pert_col not in adata.obs:
                raise ValueError(f"Column '{pert_col}' not found in adata.obs.")
            perts: pd.Series = adata.obs[pert_col]
            ctrl_mask: np.ndarray = (perts == control_label).to_numpy()
            if not bool(ctrl_mask.any()):
                raise ValueError(
                    f"Control label '{control_label}' not found in '{pert_col}'."
                )
            if use_x:
                expr_df: pd.DataFrame = adata.to_df()
                ctrl_mean = expr_df.iloc[ctrl_mask].mean(axis=0).to_numpy()
            else:
                ctrl_mean = x_rd[ctrl_mask].mean(axis=0)
            for reg in valid_regs:
                reg_mask: np.ndarray = (perts == reg).to_numpy()
                if int(reg_mask.sum()) >= min_cells:
                    shifts[reg] = (
                        expr_df.iloc[reg_mask].mean(axis=0).to_numpy()
                        if use_x
                        else x_rd[reg_mask].mean(axis=0)
                    ) - ctrl_mean
            logger.info(
                "Computed CRISPR shift signs for %d/%d regulators.",
                len(shifts),
                len(valid_regs),
            )

        # Correlation matrix fallback for regulators without perturbation shifts.
        corr: np.ndarray | None = None
        if sign_from_corr and len(shifts) < len(valid_regs):
            logger.info(
                "Computing Pearson correlation fallback signs for %d regulators.",
                len(valid_regs) - len(shifts),
            )
            if use_x:  # as in the reported runs: sparse X keeps its dtype, dense X is float64
                x_corr = x_dense if sp.sparse.issparse(adata.X) else np.asarray(adata.X, dtype=float)
            else:
                x_corr = x_rd
            corr = np.nan_to_num(np.corrcoef(x_corr, rowvar=False), nan=0.0)

        gene_to_idx: dict[str, int] = {g: i for i, g in enumerate(panel)}
        raw_edges: list[tuple[str, str, float, float]] = []
        for src in _iter_progress(
            valid_regs,
            description="Scoring RegDiffusion edges",
            total=len(valid_regs),
            enabled=show_progress,
        ):
            i: int = gene_to_idx[src]
            for j, dst in enumerate(panel):
                if i == j:
                    continue
                weight: float = float(adj[i, j])
                if weight <= 0.0:
                    continue

                if src in shifts:
                    sign: float = float(np.sign(shifts[src][j])) or 1.0
                elif corr is not None:
                    sign = float(np.sign(corr[i, j])) or 1.0
                else:
                    sign = 1.0

                raw_edges.append((src, dst, weight, sign))

        raw_edges.sort(key=lambda item: item[2], reverse=True)
        max_w: float = raw_edges[0][2] if raw_edges else 1.0
        k_min, k_max = k_range

        logger.info(
            "Extracted %d positive diffusion edges; rescaling weights into [%.2f, %.2f].",
            len(raw_edges),
            k_min,
            k_max,
        )

        candidates: list[tuple[str, str, float, dict[str, Any]]] = [
            (
                src,
                dst,
                sign * (k_min + (k_max - k_min) * (w / max_w)),
                {"weight": w},
            )
            for src, dst, w, sign in raw_edges
        ]

        dag: nx.DiGraph = cls._build_dag(
            candidates, max_edges=max_edges, default_n=default_n
        )
        nodes: list[str] = [str(node) for node in dag.nodes()]
        roots: int = sum(1 for n in nodes if dag.in_degree(n) == 0)
        logger.info(
            "Built regdiffusion GRN: %d nodes, %d edges, %d roots.",
            len(nodes),
            dag.number_of_edges(),
            roots,
        )

        return cls(
            graph=dag,
            method="regdiffusion",
            symbol_to_ensg=cls._extract_ensg_map(adata, nodes, ensg_col=ensg_col),
        )
