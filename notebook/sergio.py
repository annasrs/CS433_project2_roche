import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Working with Sergio demonstration notebook
    """)


@app.cell
def _():
    import marimo as mo

    import decoupler as dc
    import networkx as nx
    import numpy as np
    import pertpy as pt
    import pandas as pd
    import polars as pl
    import scanpy as sc
    import scipy as sp
    import SERGIO as ser
    import h5py
    import hdf5plugin
    from arboreto.algo import grnboost2

    import pickle
    from dataclasses import dataclass, field
    from pathlib import Path
    from typing import Any, Self

    return (
        Any,
        Path,
        Self,
        dataclass,
        field,
        grnboost2,
        mo,
        np,
        nx,
        pd,
        pickle,
        pt,
        sc,
    )


@app.cell
def _(Any, Path, Self, dataclass, field, grnboost2, np, nx, pd, pickle, sc):
    def parse_guides(series: pd.Series) -> pd.Series:
        """Collapse Norman 2019 dual-guide strings into 'control', 'GENE', or 'A+B'."""
        out: list[str | None] = []
        for raw in series.astype(str):
            left, sep, right = raw.partition("__")
            # Mismatched halves usually mean a doublet or barcode collision.
            if sep and left != right:
                out.append(None)
                continue
            # Sort so A_B and B_A land in the same bucket.
            genes: list[str] = sorted(g for g in left.split("_") if not g.startswith("NegCtrl"))
            out.append("control" if not genes else "+".join(genes))
        return pd.Series(out, index=series.index, dtype="object")

    def split_by_perturbation(
        adata: sc.AnnData,
        guide_col: str = "guide_identity",
        holdout_frac: float = 0.2,
        seed: int = 0,
    ) -> tuple[sc.AnnData, sc.AnnData, set[str]]:
        """Hold out single genes and any double perturbation that touches them."""
        clean: sc.AnnData = adata.copy()
        clean.obs["pert"] = parse_guides(clean.obs[guide_col])
        clean = clean[clean.obs["pert"].notna()].copy()

        singles: list[str] = sorted(
            str(p) for p in clean.obs["pert"].unique() if p != "control" and "+" not in str(p)
        )
        rng: np.random.Generator = np.random.default_rng(seed)
        n_hold: int = max(1, int(round(len(singles) * holdout_frac)))
        held_out: set[str] = {str(g) for g in rng.choice(singles, size=n_hold, replace=False)}

        in_holdout: pd.Series = clean.obs["pert"].apply(
            lambda p: any(g in held_out for g in str(p).split("+"))
        )
        return clean[~in_holdout].copy(), clean[in_holdout].copy(), held_out

    def resolve_gene_names(adata: sc.AnnData, symbol_col: str = "gene_symbols") -> pd.Index:
        """Build unique gene labels from adata.var[symbol_col], falling back to ENSG IDs."""
        ensg_ids: list[str] = [str(x) for x in adata.var_names]
        if symbol_col not in adata.var:
            return pd.Index(ensg_ids, name="gene")

        raw_symbols: pd.Series = adata.var[symbol_col]
        cleaned: list[str] = []
        for ensg, sym in zip(ensg_ids, raw_symbols, strict=True):
            sym_str: str = "" if pd.isna(sym) else str(sym).strip()
            cleaned.append(sym_str if sym_str else ensg)

        # Keep duplicate symbols distinct instead of letting pandas collide on them.
        counts: pd.Series = pd.Series(cleaned).value_counts()
        unique_names: list[str] = [
            f"{name} ({ensg})" if int(counts[name]) > 1 else name
            for name, ensg in zip(cleaned, ensg_ids, strict=True)
        ]
        return pd.Index(unique_names, name="gene")

    @dataclass
    class PerturbGRN:
        """Editable directed GRN inferred from Perturb-seq, with SERGIO export."""

        graph: nx.DiGraph = field(default_factory=nx.DiGraph)
        held_out: set[str] = field(default_factory=set)
        symbol_to_ensg: dict[str, str] = field(default_factory=dict)

        @classmethod
        def from_adata(
            cls,
            adata: sc.AnnData,
            *,
            pert_col: str = "pert",
            symbol_col: str = "gene_symbols",
            n_hvg: int = 80,
            max_genes: int = 100,
            max_edges: int = 250,
            min_cells: int = 20,
            min_abs_shift: float = 0.15,
            default_hill: float = 2.0,
            held_out: set[str] | None = None,
            seed: int = 0,
        ) -> Self:
            """Infer a signed DAG from an already-split training AnnData."""
            if pert_col not in adata.obs:
                raise ValueError(f"Missing '{pert_col}' in adata.obs; parse guides first.")

            # Work on a log-normalized copy so caller's raw counts and var_names stay intact.
            work: sc.AnnData = adata.copy()
            ensg_ids: list[str] = [str(x) for x in work.var_names]
            gene_labels: pd.Index = resolve_gene_names(work, symbol_col=symbol_col)
            work.var["ensg_id"] = ensg_ids
            work.var_names = gene_labels

            sc.pp.normalize_total(work, target_sum=1e4)
            sc.pp.log1p(work)

            var_name_set: set[str] = {str(g) for g in work.var_names}
            singles: list[str] = sorted(
                str(p)
                for p in work.obs[pert_col].unique()
                if p != "control" and "+" not in str(p) and str(p) in var_name_set
            )
            sc.pp.highly_variable_genes(work, n_top_genes=n_hvg)
            hvg: list[str] = [str(g) for g in work.var_names[work.var["highly_variable"]]]

            # Keep perturbed genes first so regulators don't get truncated out.
            panel: list[str] = list(dict.fromkeys(singles + hvg))[:max_genes]
            expr: pd.DataFrame = work[:, panel].to_df()
            regulators: list[str] = [g for g in singles if g in panel]
            if not regulators:
                raise ValueError(
                    f"No single-gene perturbations matched '{symbol_col}' or var_names."
                )

            edges: pd.DataFrame = grnboost2(
                expression_data=expr,
                tf_names=regulators,
                seed=seed,
            )
            shifts: dict[str, pd.Series] = cls._single_pert_shifts(
                expr=expr,
                perts=work.obs[pert_col],
                regulators=regulators,
                min_cells=min_cells,
            )
            dag: nx.DiGraph = cls._build_signed_dag(
                edges=edges,
                shifts=shifts,
                max_edges=max_edges,
                min_abs_shift=min_abs_shift,
                default_hill=default_hill,
            )

            # Hang onto ENSG IDs for nodes in the graph in case you need them later.
            ensg_lookup: dict[str, str] = {
                str(name): str(ensg)
                for name, ensg in zip(work.var_names, work.var["ensg_id"], strict=True)
            }
            symbol_to_ensg: dict[str, str] = {
                str(node): ensg_lookup[str(node)]
                for node in dag.nodes()
                if str(node) in ensg_lookup
            }
            return cls(
                graph=dag,
                held_out=set(held_out or ()),
                symbol_to_ensg=symbol_to_ensg,
            )

        @staticmethod
        def _single_pert_shifts(
            expr: pd.DataFrame,
            perts: pd.Series,
            regulators: list[str],
            min_cells: int,
        ) -> dict[str, pd.Series]:
            """Mean log-expression shift vs controls for each single-gene CRISPRa."""
            ctrl_mask: pd.Series = perts == "control"
            if not bool(ctrl_mask.any()):
                raise ValueError("Need 'control' cells to orient CRISPRa edge signs.")

            ctrl_mean: pd.Series = expr.loc[ctrl_mask].mean(axis=0)
            shifts: dict[str, pd.Series] = {}
            for g in regulators:
                mask: pd.Series = perts == g
                if int(mask.sum()) >= min_cells:
                    shifts[g] = expr.loc[mask].mean(axis=0) - ctrl_mean
            return shifts

        @staticmethod
        def _build_signed_dag(
            edges: pd.DataFrame,
            shifts: dict[str, pd.Series],
            max_edges: int,
            min_abs_shift: float,
            default_hill: float,
        ) -> nx.DiGraph:
            """Orient GRNBoost2 edges by CRISPRa shift and greedily drop cycle-makers."""
            candidates: list[tuple[str, str, float, float]] = []
            for row in edges.itertuples(index=False):
                tf: str = str(row.TF)
                target: str = str(row.target)
                if tf == target or tf not in shifts:
                    continue
                delta: float = float(shifts[tf][target])
                if abs(delta) < min_abs_shift:
                    continue
                candidates.append((tf, target, float(row.importance), float(np.sign(delta))))

            candidates.sort(key=lambda item: item[2], reverse=True)
            max_imp: float = candidates[0][2] if candidates else 1.0

            dag: nx.DiGraph = nx.DiGraph()
            for src, dst, imp, sign in candidates[:max_edges]:
                # Heuristic weight; SERGIO saturates fast, so tune this after checking means.
                k: float = sign * (0.5 + 2.5 * (imp / max_imp))
                dag.add_edge(
                    src,
                    dst,
                    k=round(k, 3),
                    hill=float(default_hill),
                    importance=imp,
                )
                if not nx.is_directed_acyclic_graph(dag):
                    dag.remove_edge(src, dst)
            return dag

        def roots(self) -> list[str]:
            """Genes with no incoming edges (SERGIO treats these as master regulators)."""
            return [str(g) for g in self.graph.nodes() if self.graph.in_degree(g) == 0]

        def prune_cycles(self, weight_attr: str = "importance") -> list[tuple[str, str]]:
            """Call this if manual edits introduced feedback loops."""
            removed: list[tuple[str, str]] = []
            while not nx.is_directed_acyclic_graph(self.graph):
                cycle: list[tuple[Any, Any, Any]] = nx.find_cycle(
                    self.graph, orientation="original"
                )
                edge_list: list[tuple[str, str]] = [(str(u), str(v)) for u, v, _ in cycle]
                # Drop the weakest edge in the cycle; default 0.0 catches hand-added edges.
                weakest: tuple[str, str] = min(
                    edge_list,
                    key=lambda e: float(self.graph[e[0]][e[1]].get(weight_attr, 0.0)),
                )
                self.graph.remove_edge(*weakest)
                removed.append(weakest)
            return removed

        def save_pickle(self, path: str | Path) -> Path:
            """Dump the whole PerturbGRN (graph, held_out, ENSG map) to a pickle file."""
            out: Path = Path(path)
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("wb") as fh:
                pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)
            return out

        @classmethod
        def load_pickle(cls, path: str | Path) -> Self:
            """Reload a pickled PerturbGRN."""
            with Path(path).open("rb") as fh:
                obj: Any = pickle.load(fh)
            if not isinstance(obj, cls):
                raise TypeError(f"Expected {cls.__name__}, got {type(obj).__name__}.")
            return obj

        def to_sergio_tables(
            self,
            basal_rates: dict[str, list[float]] | None = None,
            n_cell_types: int = 1,
            default_rate: float = 1.0,
        ) -> tuple[list[str], list[str], pd.DataFrame]:
            """Build SERGIO target lines, regulator lines, and gene->id/ENSG table."""
            if not nx.is_directed_acyclic_graph(self.graph):
                raise ValueError("Graph has cycles. Fix them or call prune_cycles() first.")

            nodes: list[str] = [str(g) for g in self.graph.nodes()]
            idx_map: dict[str, int] = {g: i for i, g in enumerate(nodes)}
            rates_lookup: dict[str, list[float]] = basal_rates or {}

            target_lines: list[str] = []
            for gene in nodes:
                preds: list[str] = [str(p) for p in self.graph.predecessors(gene)]
                if not preds:
                    continue
                reg_ids: list[str] = [str(idx_map[p]) for p in preds]
                k_vals: list[str] = [str(self.graph[p][gene]["k"]) for p in preds]
                hills: list[str] = [str(self.graph[p][gene].get("hill", 2.0)) for p in preds]
                # SERGIO row: target_id, n_regs, reg_ids..., K_vals..., hill_coeffs...
                row: list[str] = [str(idx_map[gene]), str(len(preds)), *reg_ids, *k_vals, *hills]
                target_lines.append(",".join(row))

            reg_lines: list[str] = []
            for gene in self.roots():
                rates: list[float] = rates_lookup.get(gene, [default_rate] * n_cell_types)
                if len(rates) != n_cell_types:
                    raise ValueError(f"Expected {n_cell_types} basal rates for {gene}.")
                reg_lines.append(",".join([str(idx_map[gene]), *(str(r) for r in rates)]))

            gene_map: pd.DataFrame = pd.DataFrame(
                {
                    "sergio_id": [idx_map[g] for g in nodes],
                    "ensg_id": [self.symbol_to_ensg.get(g) for g in nodes],
                },
                index=pd.Index(nodes, name="gene"),
            )
            return target_lines, reg_lines, gene_map

        def write_sergio(
            self,
            out_dir: str | Path,
            basal_rates: dict[str, list[float]] | None = None,
            n_cell_types: int = 1,
            default_rate: float = 1.0,
        ) -> dict[str, Path]:
            """Write SERGIO input files (yes, 'taregts' is intentionally misspelled)."""
            out: Path = Path(out_dir)
            out.mkdir(parents=True, exist_ok=True)

            target_lines, reg_lines, gene_map = self.to_sergio_tables(
                basal_rates=basal_rates,
                n_cell_types=n_cell_types,
                default_rate=default_rate,
            )
            paths: dict[str, Path] = {
                "targets": out / "input_file_taregts.txt",
                "regs": out / "input_file_regs.txt",
                "gene_map": out / "gene_map.csv",
            }
            paths["targets"].write_text("\n".join(target_lines) + ("\n" if target_lines else ""))
            paths["regs"].write_text("\n".join(reg_lines) + ("\n" if reg_lines else ""))
            gene_map.to_csv(paths["gene_map"])
            return paths

    return PerturbGRN, split_by_perturbation


@app.cell
def _(pt):
    adata = pt.data.norman_2019_raw()
    adata
    return (adata,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The above should save the dataset to `./data/norman_2019_raw.h5ad`.
    """)


@app.cell
def _(adata):
    adata.obs


@app.cell
def _(adata):
    adata.X


@app.cell
def _(adata):
    adata.X[0, 0:100].toarray()


@app.cell
def _(adata):
    adata.var


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Seems like they give us an ENSG (Ensembl Gene) identifier thankfully (`index` column),  as well as sometimes its HGNC nomenclature (when applicable) but also other stuff like Locus positions when the former isn't available (I guess) in the `gene_symbols` column.
    """)


@app.cell
def _(PerturbGRN, adata, split_by_perturbation):
    train, test, held_out = split_by_perturbation(adata, holdout_frac=0.2, seed=0)

    grn = PerturbGRN.from_adata(train, held_out=held_out)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
