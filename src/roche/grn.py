import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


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

    @classmethod
    def from_de(
        cls,
        adata: ad.AnnData,
        pert_col: str = "pert",
        *,
        control_label: str = "control",
        regulators: list[str] | None = None,
        min_cells: int = 20,
        padj_thresh: float = 0.05,
        lfc_thresh: float = 0.5,
        max_targets_per_reg: int = 15,
        default_n: float = 2.0,
        ensg_col: str = "ENSG",
    ) -> Self:
        """Infer a signed DAG from single-gene perturbation differential expression.

        Runs a t-test via `scanpy.tl.rank_genes_groups` comparing each single-gene
        perturbation against control cells, keeps the top significant targets by
        absolute test score, and greedily drops cycle-forming edges.

        Parameters
        ----------
        adata : ad.AnnData
            Log-normalized AnnData containing perturbation labels in `adata.obs`.
        pert_col : str, default="pert"
            Column in `adata.obs` holding perturbation identities.
        control_label : str, default="control"
            Value in `pert_col` identifying unperturbed control cells.
        regulators : list[str] | None, optional
            Single-gene perturbations to test. If None, inferred from unique
            non-control, non-combinatorial labels present in `adata.var_names`.
        min_cells : int, default=20
            Minimum number of cells required for a perturbation group to be tested.
        padj_thresh : float, default=0.05
            Benjamini-Hochberg adjusted p-value cutoff.
        lfc_thresh : float, default=0.5
            Minimum absolute log-fold change required to keep an edge.
        max_targets_per_reg : int, default=15
            Maximum number of outgoing edges retained per regulator.
        default_n : float, default=2.0
            Hill coefficient `n` stored on each edge.
        ensg_col : str, default="ENSG"
            Optional column in `adata.var` containing ENSG identifiers.

        Returns
        -------
        GRN
            Inferred GRN with `method="de"`.

        Raises
        ------
        ValueError
            If `pert_col` is missing or no perturbations meet `min_cells`.
        """
        if pert_col not in adata.obs:
            raise ValueError(f"Column '{pert_col}' not found in adata.obs.")

        var_set: set[str] = {str(g) for g in adata.var_names}
        if regulators is None:
            regulators = sorted(
                str(p)
                for p in adata.obs[pert_col].unique()
                if p != control_label and "+" not in str(p) and str(p) in var_set
            )

        counts: pd.Series = adata.obs[pert_col].value_counts()
        valid_regs: list[str] = [
            g for g in regulators if g in var_set and int(counts.get(g, 0)) >= min_cells
        ]
        if not valid_regs:
            raise ValueError(f"No valid regulators with at least {min_cells} cells.")

        sc.tl.rank_genes_groups(
            adata,
            groupby=pert_col,
            groups=valid_regs,
            reference=control_label,
            method="t-test",
        )

        candidates: list[tuple[str, str, float, dict[str, Any]]] = []
        for reg in valid_regs:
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
                candidates.append(
                    (
                        reg,
                        str(row.names),
                        float(row.logfoldchanges),
                        {"score": float(row.abs_score), "padj": float(row.pvals_adj)},
                    )
                )

        # Sort globally by |score| so stronger edges win if a cycle conflict occurs.
        candidates.sort(key=lambda item: item[3]["score"], reverse=True)
        dag: nx.DiGraph = cls._build_dag(candidates, default_n=default_n)
        nodes: list[str] = [str(node) for node in dag.nodes()]
        return cls(
            graph=dag,
            method="de",
            symbol_to_ensg=cls._extract_ensg_map(adata, nodes, ensg_col=ensg_col),
        )

    @classmethod
    def from_ridge(
        cls,
        adata: ad.AnnData,
        *,
        regulators: list[str] | None = None,
        alpha: float = 10.0,
        max_edges: int = 250,
        default_n: float = 2.0,
        ensg_col: str = "ENSG",
    ) -> Self:
        """Infer a signed DAG using L2-regularized linear regression per target gene.

        Works on both observational and perturbed scRNA-seq data. Standardizes
        all genes to zero mean and unit variance, fits a Ridge model predicting
        each gene from `regulators`, and keeps the strongest edges by absolute
        coefficient while maintaining acyclicity.

        Parameters
        ----------
        adata : ad.AnnData
            Log-normalized, gene-subsetted AnnData.
        regulators : list[str] | None, optional
            Genes allowed to act as predictors (sources). If None, all genes in
            `adata.var_names` are treated as candidate regulators.
        alpha : float, default=10.0
            L2 regularization strength passed to `sklearn.linear_model.Ridge`.
        max_edges : int, default=250
            Target number of edges in the resulting DAG.
        default_n : float, default=2.0
            Hill coefficient `n` stored on each edge.
        ensg_col : str, default="ENSG"
            Optional column in `adata.var` containing ENSG identifiers.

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
        panel: list[str] = [str(g) for g in adata.var_names]
        if len(panel) < 2:
            raise ValueError("Need at least 2 genes in adata.var_names.")

        valid_regs: list[str] = (
            panel if regulators is None else [r for r in regulators if r in panel]
        )
        if not valid_regs:
            raise ValueError(
                "None of the provided regulators exist in adata.var_names."
            )

        df: pd.DataFrame = adata.to_df()
        scaled: pd.DataFrame = pd.DataFrame(
            StandardScaler().fit_transform(df), index=df.index, columns=df.columns
        )

        candidates: list[tuple[str, str, float, dict[str, Any]]] = []
        for target in panel:
            preds: list[str] = [r for r in valid_regs if r != target]
            if not preds:
                continue
            model: Ridge = Ridge(alpha=alpha).fit(scaled[preds], scaled[target])
            for reg, coef in zip(preds, model.coef_, strict=True):
                candidates.append((reg, target, float(coef), {}))

        candidates.sort(key=lambda item: abs(item[2]), reverse=True)
        dag: nx.DiGraph = cls._build_dag(
            candidates, max_edges=max_edges, default_n=default_n
        )
        nodes: list[str] = [str(node) for node in dag.nodes()]
        return cls(
            graph=dag,
            method="ridge",
            symbol_to_ensg=cls._extract_ensg_map(adata, nodes, ensg_col=ensg_col),
        )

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
