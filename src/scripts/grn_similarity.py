"""Compare inferred GRNs (DE, Ridge, RegDiffusion) on the full Norman 2019 panel.

Regenerates all three networks directly using the main pipeline settings from `run_bo.py`
(`n_hvg=500`, panel TF regulators, `pert_col="pert"`, `n_steps=250`, `layer=None`), with no
fit/held-out splitting:

  Row 1 (Main pipeline): DE (default), Ridge (max_edges=1000), RegDiff (max_edges=2000).
  Row 2 (Matched edges): DE (same), Ridge & RegDiff rerun with `max_edges=len(DE)`.

Inferred graphs are cached under `<out>/.grn_cache/` (pass `--overwrite` to recompute).
Prints summary and pairwise metrics for both rows and saves `grn_similarity.png`.

Usage:
    python src/scripts/grn_similarity.py --out figures/npe
"""

import argparse
import contextlib
import logging
import pickle
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.stats import spearmanr

from roche import data
from roche.grn import GRN

METHODS: tuple[str, ...] = ("perturbed_de", "ridge", "regdiffusion")
LABELS: dict[str, str] = {
    "perturbed_de": "DE",
    "ridge": "Ridge",
    "regdiffusion": "RegDiff",
}

EdgeMap = dict[tuple[str, str], float]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--n-hvg", type=int, default=500)
    p.add_argument("--regdiffusion-steps", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("figures/npe"))
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run GRN inference even if cached under <out>/.grn_cache/.",
    )
    return p.parse_args()


def _grn_to_dict(grn: GRN) -> EdgeMap:
    return {(str(u), str(v)): float(a["k"]) for u, v, a in grn.graph.edges(data=True)}


def build_or_load_grns(
    *,
    n_hvg: int,
    regdiffusion_steps: int,
    seed: int,
    cache_dir: Path,
    overwrite: bool,
) -> tuple[dict[str, EdgeMap], dict[str, EdgeMap], int, int]:
    """Generate (or load cached) Row 1 and Row 2 GRNs on the full panel."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_fp = cache_dir / f"grns_hvg{n_hvg}_steps{regdiffusion_steps}_seed{seed}.pkl"

    if cache_fp.exists() and not overwrite:
        with cache_fp.open("rb") as fh:
            payload = pickle.load(fh)
        print(f"Loaded cached GRNs from {cache_fp}")
        return payload["row1"], payload["row2"], payload["n_tfs"], payload["n_panel"]

    adata, _ = data.prep_norman2019(n_hvg=n_hvg)
    regulators = sorted(set(adata.var_names) & set(data.load_human_TF_list()))
    print(f"Loaded panel: {adata.n_obs} cells x {adata.n_vars} genes, {len(regulators)} TFs.")

    # RegDiffusion writes result_logs/<date>/ in cwd; keep it inside cache_dir.
    with contextlib.chdir(cache_dir):
        grn_de = GRN.from_perturbed_de(adata, regulators=regulators)
        n_de = grn_de.graph.number_of_edges()

        print(f"Running Row 1 (main pipeline: DE={n_de}, Ridge=1000, RegDiff=2000)...", flush=True)
        grn_ridge_1 = GRN.from_ridge(adata, regulators=regulators)
        grn_rd_1 = GRN.from_regdiffusion(
            adata,
            regulators=regulators,
            pert_col="pert",
            n_steps=regdiffusion_steps,
            max_edges=2000,
            layer=None,
            seed=seed,
        )

        print(f"Running Row 2 (matched edge count: all capped at DE={n_de})...", flush=True)
        grn_ridge_2 = GRN.from_ridge(adata, regulators=regulators, max_edges=n_de)
        grn_rd_2 = GRN.from_regdiffusion(
            adata,
            regulators=regulators,
            pert_col="pert",
            n_steps=regdiffusion_steps,
            max_edges=n_de,
            layer=None,
            seed=seed,
        )

    de_edges = _grn_to_dict(grn_de)
    row1 = {
        "perturbed_de": de_edges,
        "ridge": _grn_to_dict(grn_ridge_1),
        "regdiffusion": _grn_to_dict(grn_rd_1),
    }
    row2 = {
        "perturbed_de": de_edges,
        "ridge": _grn_to_dict(grn_ridge_2),
        "regdiffusion": _grn_to_dict(grn_rd_2),
    }
    payload = {
        "row1": row1,
        "row2": row2,
        "n_tfs": len(regulators),
        "n_panel": int(adata.n_vars),
    }
    with cache_fp.open("wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return row1, row2, payload["n_tfs"], payload["n_panel"]


def _out_degree_vec(edges: EdgeMap, all_tfs: list[str]) -> np.ndarray:
    deg: dict[str, int] = {}
    for src, _ in edges:
        deg[src] = deg.get(src, 0) + 1
    return np.array([deg.get(tf, 0) for tf in all_tfs], dtype=np.float64)


def _root_count(edges: EdgeMap) -> int:
    srcs = {u for u, _ in edges}
    dsts = {v for _, v in edges}
    return len(srcs - dsts)


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def compute_tables(
    graphs: dict[str, EdgeMap], n_possible_edges: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    all_tfs = sorted({u for e in graphs.values() for u, _ in e})
    edge_counts = {m: len(graphs[m]) for m in METHODS}

    meth_rows = []
    for m in METHODS:
        edges = graphs[m]
        nodes = {g for u, v in edges for g in (u, v)}
        pos_frac = np.mean([k > 0 for k in edges.values()]) if edges else float("nan")
        meth_rows.append(
            {
                "method": LABELS[m],
                "edges": len(edges),
                "nodes": len(nodes),
                "roots": _root_count(edges),
                "pos_pct": f"{100 * pos_frac:.1f}%" if np.isfinite(pos_frac) else "—",
            }
        )
    meth_df = pd.DataFrame(meth_rows)

    pair_rows = []
    for a, b in combinations(METHODS, 2):
        ea, eb = graphs[a], graphs[b]
        sa, sb = set(ea), set(eb)
        shared = sa & sb
        same_sign = sum(ea[e] * eb[e] > 0 for e in shared)
        opp_sign = sum(ea[e] * eb[e] < 0 for e in shared)
        rev = sum((v, u) in sb and (u, v) not in sb for (u, v) in sa)
        expected = (
            (len(sa) * len(sb)) / n_possible_edges if n_possible_edges > 0 else float("nan")
        )
        nonzero_shared = same_sign + opp_sign
        pair_rows.append(
            {
                "a": a,
                "b": b,
                "shared": len(shared),
                "expected": expected,
                "fold": len(shared) / expected if expected > 0 else float("nan"),
                "jaccard": len(shared) / len(sa | sb) if (sa | sb) else 0.0,
                "overlap": (
                    len(shared) / min(len(sa), len(sb)) if min(len(sa), len(sb)) else 0.0
                ),
                "contain_ab": len(shared) / len(sa) if sa else 0.0,
                "contain_ba": len(shared) / len(sb) if sb else 0.0,
                "reversed": rev,
                "sign_agree": same_sign / nonzero_shared if nonzero_shared else float("nan"),
                "k_spearman": _safe_spearman(
                    np.array([ea[e] for e in shared]), np.array([eb[e] for e in shared])
                ),
                "tf_deg_spearman": _safe_spearman(
                    _out_degree_vec(ea, all_tfs), _out_degree_vec(eb, all_tfs)
                ),
            }
        )
    pair_df = pd.DataFrame(pair_rows)

    region_keys = [
        ("perturbed_de", "ridge", "regdiffusion"),
        ("ridge", "regdiffusion"),
        ("perturbed_de", "regdiffusion"),
        ("perturbed_de", "ridge"),
        ("perturbed_de",),
        ("ridge",),
        ("regdiffusion",),
    ]
    sets = {m: set(graphs[m]) for m in METHODS}
    upset_rows = []
    for key in region_keys:
        inc = set(key)
        in_all = set.intersection(*(sets[m] for m in key))
        excl = (
            set.union(*(sets[m] for m in METHODS if m not in inc))
            if len(inc) < len(METHODS)
            else set()
        )
        upset_rows.append(
            {
                "key": key,
                "label": " ∩ ".join(LABELS[m] for m in key),
                "count": len(in_all - excl),
            }
        )
    upset_df = pd.DataFrame(upset_rows)
    return meth_df, pair_df, upset_df, edge_counts


def print_summary(
    title: str,
    meth_df: pd.DataFrame,
    pair_df: pd.DataFrame,
    upset_df: pd.DataFrame,
    n_possible: int,
) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")
    print("\n--- Per-method GRN summary ---")
    print(meth_df.to_string(index=False))

    disp = pd.DataFrame(
        {
            "pair": [f"{LABELS[r.a]} vs {LABELS[r.b]}" for r in pair_df.itertuples()],
            "shared_dir": pair_df["shared"],
            "exp_rand": pair_df["expected"].round(1),
            "fold_enr": pair_df["fold"].round(2),
            "jaccard": pair_df["jaccard"].round(3),
            "overlap": pair_df["overlap"].round(3),
            "reversed": pair_df["reversed"],
            "sign_agree": [
                f"{100 * v:.1f}%" if np.isfinite(v) else "—" for v in pair_df["sign_agree"]
            ],
            "k_rho": pair_df["k_spearman"].round(2),
            "tf_deg_rho": pair_df["tf_deg_spearman"].round(2),
        }
    )
    print(f"\n--- Pairwise similarity (random baseline M={n_possible:,} directed TF->gene edges) ---")
    print(disp.to_string(index=False))

    print("\n--- Exclusive directed edge regions ---")
    print(upset_df[["label", "count"]].to_string(index=False))


def _containment_matrix(pair_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    n_m = len(METHODS)
    idx_map = {m: i for i, m in enumerate(METHODS)}
    mat = np.full((n_m, n_m), np.nan)
    shared_mat = np.zeros((n_m, n_m), dtype=int)
    for row in pair_df.itertuples(index=False):
        i, j = idx_map[row.a], idx_map[row.b]
        mat[i, j] = row.contain_ab
        mat[j, i] = row.contain_ba
        shared_mat[i, j] = shared_mat[j, i] = int(row.shared)
    return mat, shared_mat


def _draw_row(
    fig: plt.Figure,
    row_spec,
    row_label: str,
    pair_df: pd.DataFrame,
    upset_df: pd.DataFrame,
    edge_counts: dict[str, int],
    vmax: float,
    *,
    show_xlabels: bool,
) -> None:
    """Draw one 2-panel row (Containment Heatmap + Exclusive UpSet)."""
    n_m = len(METHODS)
    idx_map = {m: i for i, m in enumerate(METHODS)}
    short = [LABELS[m] for m in METHODS]
    mat, shared_mat = _containment_matrix(pair_df)

    ax_row = fig.add_subplot(row_spec)
    ax_row.axis("off")
    ax_row.set_title(
        row_label, loc="left", fontsize=11.0, fontweight="bold", color="#1f2933", pad=30
    )

    # Dedicated blank gutter (slot 1) keeps Panel A's colorbar clear of Panel B's dot labels.
    row_gs = row_spec.subgridspec(1, 3, width_ratios=[0.74, 0.18, 1.36], wspace=0.0)

    # --- Panel A: Directed edge containment ---
    ax_hm = fig.add_subplot(row_gs[0])
    im = ax_hm.imshow(np.ma.masked_invalid(mat), cmap="Blues", vmin=0.0, vmax=vmax, aspect="equal")

    for i, m in enumerate(METHODS):
        ax_hm.add_patch(
            plt.Rectangle(
                (i - 0.5, i - 0.5),
                1.0,
                1.0,
                facecolor="#ededed",
                edgecolor="white",
                lw=2.0,
                zorder=2,
            )
        )
        ax_hm.text(
            i,
            i,
            f"n={edge_counts[m]}",
            ha="center",
            va="center",
            fontsize=8.3,
            color="#333333",
            fontweight="bold",
            zorder=3,
        )

    for i in range(n_m):
        for j in range(n_m):
            if i == j:
                continue
            v = mat[i, j]
            col = "white" if v > 0.62 * vmax else "#1a1a1a"
            ax_hm.text(
                j,
                i,
                f"{100 * v:.1f}%\n(n={shared_mat[i, j]})",
                ha="center",
                va="center",
                fontsize=8.3,
                color=col,
            )

    ax_hm.set_xticks(range(n_m))
    ax_hm.set_xticklabels(short, fontsize=9.2)
    ax_hm.set_yticks(range(n_m))
    ax_hm.set_yticklabels(short, fontsize=9.2)
    ax_hm.set_ylabel("Row method", fontsize=9.3)
    if show_xlabels:
        ax_hm.set_xlabel("Column method", fontsize=9.3)
    ax_hm.set_xticks(np.arange(-0.5, n_m, 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, n_m, 1), minor=True)
    ax_hm.grid(which="minor", color="white", lw=2.0)
    ax_hm.tick_params(which="minor", bottom=False, left=False)
    for sp_ in ax_hm.spines.values():
        sp_.set_visible(False)
    ax_hm.set_title("A. Directed Edge Containment", fontsize=10.5, pad=9)

    divider = make_axes_locatable(ax_hm)
    cax = divider.append_axes("right", size="5.2%", pad=0.09)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Row edges in col", fontsize=8.2, labelpad=6)
    cbar.ax.tick_params(labelsize=8.0)

    # --- Panel B: Exclusive directed edge overlap (3-set UpSet) ---
    sub = row_gs[2].subgridspec(1, 2, width_ratios=[0.22, 1.0], wspace=0.05)
    ax_dots = fig.add_subplot(sub[0])
    ax_bar = fig.add_subplot(sub[1], sharey=ax_dots)

    order_df = upset_df.sort_values("count", ascending=True).reset_index(drop=True)
    y_u = np.arange(len(order_df))

    for y_i, row in order_df.iterrows():
        active = [idx_map[m] for m in row["key"]]
        for x_i in range(n_m):
            color = "#1f2933" if x_i in active else "#d9dee3"
            size = 48 if x_i in active else 30
            ax_dots.scatter(x_i, y_i, color=color, s=size, zorder=3)
        if len(active) > 1:
            ax_dots.plot([min(active), max(active)], [y_i, y_i], color="#1f2933", lw=1.7, zorder=2)

    ax_dots.set_xticks(range(n_m))
    ax_dots.set_xticklabels(short, fontsize=8.3, rotation=32, ha="right")
    ax_dots.set_xlim(-0.5, n_m - 0.5)
    ax_dots.set_yticks([])
    for sp_ in ax_dots.spines.values():
        sp_.set_visible(False)

    bar_colors = ["#2a9d8f" if len(k) > 1 else "#6c7a89" for k in order_df["key"]]
    ax_bar.barh(y_u, order_df["count"], color=bar_colors, height=0.62)

    xmax = max(1.0, float(order_df["count"].max()) * 1.20)
    for y_i, row in order_df.iterrows():
        ax_bar.text(
            row["count"] + 0.02 * xmax,
            y_i,
            f"{row['count']}",
            va="center",
            ha="left",
            fontsize=8.0,
            color="#222222",
        )

    ax_bar.set_xlim(0, xmax)
    if show_xlabels:
        ax_bar.set_xlabel("Directed edges", fontsize=9.3)
    ax_bar.tick_params(axis="y", left=False, labelleft=False)
    ax_bar.grid(axis="x", alpha=0.2)
    sns.despine(ax=ax_bar, left=True)
    ax_bar.set_title("B. Exclusive Directed Edge Overlap", fontsize=10.5, pad=9, x=0.40)


def make_figure(
    row1: tuple[pd.DataFrame, pd.DataFrame, dict[str, int]],
    row2: tuple[pd.DataFrame, pd.DataFrame, dict[str, int]],
    *,
    row1_label: str,
    row2_label: str,
    out_path: Path,
) -> None:
    # Shared blue color scale across both rows.
    off_mask = ~np.eye(len(METHODS), dtype=bool)
    vals = [
        float(np.nanmax(_containment_matrix(pair_df)[0][off_mask])) for pair_df, _, _ in (row1, row2)
    ]
    vmax = max(0.35, max(vals) * 1.15)

    fig = plt.figure(figsize=(10.6, 8.2))
    outer = fig.add_gridspec(2, 1, hspace=0.52, left=0.08, right=0.96, top=0.90, bottom=0.09)

    _draw_row(
        fig, outer[0], row1_label, row1[0], row1[1], row1[2], vmax, show_xlabels=False
    )
    _draw_row(
        fig, outer[1], row2_label, row2[0], row2[1], row2[2], vmax, show_xlabels=True
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args = parse_args()
    out_dir = args.out.resolve()

    row1_graphs, row2_graphs, n_tfs, n_panel = build_or_load_grns(
        n_hvg=args.n_hvg,
        regdiffusion_steps=args.regdiffusion_steps,
        seed=args.seed,
        cache_dir=out_dir / ".grn_cache",
        overwrite=args.overwrite,
    )
    n_possible = n_tfs * (n_panel - 1)

    m1, p1, u1, c1 = compute_tables(row1_graphs, n_possible)
    print_summary("ROW 1 — MAIN PIPELINE GRNs", m1, p1, u1, n_possible)

    m2, p2, u2, c2 = compute_tables(row2_graphs, n_possible)
    print_summary("ROW 2 — MATCHED EDGE COUNT (= DE)", m2, p2, u2, n_possible)

    row1_label = (
        f"Main pipeline GRNs (DE: {c1['perturbed_de']}, "
        f"Ridge: {c1['ridge']}, RegDiff: {c1['regdiffusion']} edges)"
    )
    row2_label = f"Matched edge count (all capped at DE: {c2['perturbed_de']} edges)"

    out_fp = out_dir / "grn_similarity.png"
    make_figure(
        (p1, u1, c1),
        (p2, u2, c2),
        row1_label=row1_label,
        row2_label=row2_label,
        out_path=out_fp,
    )
    print(f"\nSaved figure to {out_fp}")


if __name__ == "__main__":
    main()
