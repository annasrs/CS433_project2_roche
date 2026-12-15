"""Standalone SBI benchmark reproducing the BO realism tables (c2st, Wasserstein, summary stats).

Does not modify `roche.data`, `roche.grn`, `roche.sim`, or `roche.sbi`.
Requires your colleague's `metrics.py` placed at `src/roche/metrics.py`.
"""

import argparse
import contextlib
import json
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Self

import anndata as ad
import networkx as nx
import numpy as np
import pandas as pd
import polars as pl
import scipy.sparse as sp
import sergio_rs
import torch
from joblib import Parallel, delayed
from rich.console import Console
from rich.text import Text
from sbi.inference import NPE
from sbi.neural_nets import posterior_nn
from sbi.utils import BoxUniform

from roche import data, metrics, sbi
from roche.grn import GRN

DRIVER_PREFIX: str = "__driver__"

ARMS: list[tuple[str, bool, str]] = [
    ("none", False, "No edges"),
    ("perturbed_de", False, "DE"),
    ("perturbed_de", True, "DE, shuffled"),
    ("ridge", False, "Ridge"),
    ("ridge", True, "Ridge, shuffled"),
    ("regdiffusion", False, "RegDiffusion"),
    ("regdiffusion", True, "RegDiffusion, shuffled"),
]

logger = logging.getLogger("run_sbi_benchmark")


# ---------------------------------------------------------------------------
# 1. Rust tracing-style logging
# ---------------------------------------------------------------------------


class TracingHandler(logging.Handler):
    """Rust `tracing_subscriber` style handler with monotonic uptime and aligned levels."""

    _LEVELS: dict[int, tuple[str, str]] = {
        logging.DEBUG: ("DEBUG", "blue"),
        logging.INFO: (" INFO", "green"),
        logging.WARNING: (" WARN", "yellow"),
        logging.ERROR: ("ERROR", "bold red"),
        logging.CRITICAL: ("FATAL", "bold bright_red"),
    }

    def __init__(self, console: Console | None = None) -> None:
        super().__init__()
        self.console = console or Console(stderr=True)
        self._start = time.monotonic()

    def emit(self, record: logging.LogRecord) -> None:
        elapsed = time.monotonic() - self._start
        lvl_name, lvl_style = self._LEVELS.get(
            record.levelno, (record.levelname[:5].rjust(5), "white")
        )
        target = Path(record.pathname).stem if record.name == "__main__" else record.name

        line = Text()
        line.append(f"{elapsed:8.3f}s ", style="dim")
        line.append(f"{lvl_name} ", style=lvl_style)
        line.append(f"{target}: ", style="dim cyan")
        line.append(record.getMessage())
        self.console.print(line, soft_wrap=True)
        if record.exc_info:
            self.console.print_exception(show_locals=False)


def setup_logging(level: int = logging.INFO) -> None:
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.WARNING)
    root.addHandler(TracingHandler())
    logging.getLogger("roche").setLevel(level)
    logger.setLevel(level)


# ---------------------------------------------------------------------------
# 2. Self-contained calibrated + hidden-driver SERGIO simulator (mirrors sergio.py)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TechnicalNoise:
    library_mu: float
    library_sigma: float
    outlier_mu: float = 0.0
    dropout_k: float = 100.0
    dropout_q: float = 0.0

    @classmethod
    def from_counts(cls, counts: np.ndarray | sp.spmatrix, **kwargs: float) -> Self:
        lib = np.asarray(counts.sum(axis=1), dtype=np.float64).ravel()
        lib = lib[lib > 0]
        if lib.size == 0:
            raise ValueError("All cells have zero counts; cannot estimate library size.")
        log_lib = np.log(lib)
        return cls(library_mu=float(log_lib.mean()), library_sigma=float(log_lib.std()), **kwargs)


@dataclass(frozen=True)
class BenchParams:
    """Global SERGIO parameters matching the colleague's `sergio.SimParams`."""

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
        ints = {"hill_n", "safety_iter", "scale_iter"}
        fixed = {k: int(round(v)) if k in ints else float(v) for k, v in changes.items()}
        return type(self)(**(asdict(self) | fixed))

    def mr_ranges(self) -> tuple[tuple[float, float], tuple[float, float]]:
        m = self.scale * self.mr_scale
        return (0.0, 2.0 * m), (2.0 * m, 4.0 * m)


@dataclass(frozen=True)
class Dim:
    low: float
    high: float
    log: bool = True
    integer: bool = False


SEARCH_SPACE: dict[str, Dim] = {
    "scale": Dim(1.0, 1000.0),
    "k_scale": Dim(0.25, 4.0),
    "mr_scale": Dim(0.1, 10.0),
    "decay": Dim(0.2, 5.0),
    "noise_s": Dim(0.01, 3.0),
    "hill_n": Dim(1, 4, log=False, integer=True),
}
DROPOUT_SPACE: dict[str, Dim] = {
    "dropout_k": Dim(0.5, 100.0),
    "dropout_q": Dim(0.0, 90.0, log=False),
}


def calibrated_k(
    grn: GRN,
    gene_means: Mapping[str, float],
    *,
    decay: float,
    scale: float = 1.0,
    k_scale: float = 1.0,
    min_mean: float = 1e-3,
) -> dict[tuple[str, str], float]:
    """Scale incoming edge strengths so each target's mean-field steady state matches `gene_means`."""
    out: dict[tuple[str, str], float] = {}
    for target in grn.graph.nodes():
        in_edges = list(grn.graph.in_edges(target, data=True))
        if not in_edges:
            continue
        level = scale * max(float(gene_means[str(target)]), min_mean)
        weights = np.array([abs(float(a["k"])) for _, _, a in in_edges], dtype=np.float64)
        share = (
            weights / weights.sum()
            if weights.sum() > 0
            else np.full(len(in_edges), 1.0 / len(in_edges))
        )
        for (src, dst, attrs), w in zip(in_edges, share, strict=True):
            sign = -1.0 if float(attrs["k"]) < 0 else 1.0
            out[(str(src), str(dst))] = sign * k_scale * 2.0 * decay * level * float(w)
    return out


def simulate_panel_counts(
    grn: GRN,
    params: BenchParams,
    *,
    n_cells: int,
    library: TechnicalNoise,
    gene_means: Mapping[str, float],
    genes: Sequence[str],
    seed: int = 0,
) -> np.ndarray:
    """Simulate raw UMI counts `(n_cells, len(genes))` with `calibrated_k` + `hidden_drivers`."""
    edge_k = calibrated_k(
        grn, gene_means, decay=params.decay, scale=params.scale, k_scale=params.k_scale
    )
    rs_grn = sergio_rs.GRN()
    for src, dst, _ in grn.graph.edges(data=True):
        rs_grn.add_interaction(
            reg=sergio_rs.Gene(name=str(src), decay=params.decay),
            tar=sergio_rs.Gene(name=str(dst), decay=params.decay),
            k=edge_k[(str(src), str(dst))],
            h=None,
            n=params.hill_n,
        )

    # Attach one hidden driver per GRN root and per edge-free panel gene (enables "No edges").
    extra = [str(g) for g in genes if g not in grn.graph]
    for gene in grn.roots() + extra:
        level = params.scale * max(float(gene_means[gene]), 1e-3)
        rs_grn.add_interaction(
            reg=sergio_rs.Gene(name=f"{DRIVER_PREFIX}{gene}", decay=params.decay),
            tar=sergio_rs.Gene(name=gene, decay=params.decay),
            k=params.k_scale * 2.0 * params.decay * level,
            h=None,
            n=params.hill_n,
        )
    rs_grn.set_mrs()

    low_range, high_range = params.mr_ranges()
    mr_profile = sergio_rs.MrProfile.from_random(
        rs_grn,
        num_cell_types=1,
        low_range=low_range,
        high_range=high_range,
        seed=seed,
    )
    sim = sergio_rs.Sim(
        rs_grn,
        num_cells=n_cells,
        noise_s=params.noise_s,
        safety_iter=params.safety_iter,
        scale_iter=params.scale_iter,
        dt=params.dt,
        seed=seed,
    )
    df_pl: pl.DataFrame = sim.simulate(mr_profile)
    # Strip hidden drivers before library-size rescaling so they steal no UMI budget.
    df_pl = df_pl.filter(~pl.col("Genes").str.starts_with(DRIVER_PREFIX))
    sim_genes: list[str] = df_pl["Genes"].to_list()
    expr_g_x_c: np.ndarray = df_pl.drop("Genes").to_numpy()

    idx_map = {g: i for i, g in enumerate(sim_genes)}
    aligned = np.ascontiguousarray(
        [expr_g_x_c[idx_map[g]] for g in genes], dtype=np.float64
    )
    # Guard against sergio_rs returning -1 counts for ultra-small rates (< 1e-16) at Hill n >= 3.
    aligned = np.where(aligned < 1e-12, 0.0, aligned)
    aligned = np.clip(np.nan_to_num(aligned, nan=0.0, posinf=1e4, neginf=0.0), 0.0, 1e4)

    counts_g_x_c = sergio_rs.add_technical_noise_custom(
        aligned,
        outlier_mu=params.outlier_mu,
        library_mu=library.library_mu,
        library_sigma=library.library_sigma,
        dropout_k=params.dropout_k,
        dropout_q=params.dropout_q,
        seed=seed,
    )
    return np.asarray(counts_g_x_c, dtype=np.float32).T


# ---------------------------------------------------------------------------
# 3. Data splitting, GRN inference, and shuffling
# ---------------------------------------------------------------------------


def split_fit_held(
    adata: ad.AnnData,
    seed: int,
    *,
    pert_col: str = "pert",
) -> tuple[ad.AnnData, ad.AnnData]:
    """Deterministic 50/50 split stratified by `pert_col` (safe for 1-cell groups)."""
    rng = np.random.default_rng(seed)
    fit_idx: list[np.ndarray] = []
    held_idx: list[np.ndarray] = []
    for _, idx in adata.obs.groupby(pert_col, observed=True).indices.items():
        perm = rng.permutation(idx)
        half = len(perm) // 2
        if len(perm) == 1:
            fit_idx.append(perm)
        else:
            fit_idx.append(perm[:half])
            held_idx.append(perm[half:])
    f_arr = np.sort(np.concatenate(fit_idx))
    h_arr = np.sort(np.concatenate(held_idx))
    return adata[f_arr].copy(), adata[h_arr].copy()


def infer_grn(
    name: str,
    fit_adata: ad.AnnData,
    regulators: list[str],
    *,
    regdiffusion_steps: int,
    seed: int,
) -> GRN:
    """Mirror the colleague's `run_bo.py` GRN inference arms on the fit half only."""
    if name == "none":
        return GRN(graph=nx.DiGraph(), method="none")
    if name == "perturbed_de":
        return GRN.from_perturbed_de(fit_adata, regulators=regulators)
    if name == "ridge":
        return GRN.from_ridge(fit_adata, regulators=regulators)
    if name == "regdiffusion":
        return GRN.from_regdiffusion(
            fit_adata,
            regulators=regulators,
            pert_col="pert",
            layer="counts",
            n_steps=regdiffusion_steps,
            max_edges=2000,
            seed=seed,
        )
    raise ValueError(f"Unknown GRN method: {name!r}")


def shuffled_grn(base: GRN, panel: Sequence[str], seed: int) -> GRN:
    """Relabel GRN nodes onto random panel genes (preserves DAG structure & weights)."""
    nodes = list(base.graph.nodes())
    new_nodes = np.random.default_rng(seed).choice(panel, len(nodes), replace=False)
    graph = nx.relabel_nodes(base.graph, dict(zip(nodes, map(str, new_nodes))), copy=True)
    return GRN(graph=graph, method=f"{base.method}_shuffled")


# ---------------------------------------------------------------------------
# 4. Prior transform & SBI fitting over `SEARCH_SPACE`
# ---------------------------------------------------------------------------


def build_space_prior(space: Mapping[str, Dim]) -> BoxUniform:
    """Construct a `BoxUniform` in transformed coordinates (ln for log dims, ±0.5 for ints)."""
    lows, highs = [], []
    for d in space.values():
        if d.integer:
            lows.append(d.low - 0.5)
            highs.append(d.high + 0.5)
        elif d.log:
            lows.append(np.log(d.low))
            highs.append(np.log(d.high))
        else:
            lows.append(d.low)
            highs.append(d.high)
    return BoxUniform(
        low=torch.tensor(lows, dtype=torch.float32),
        high=torch.tensor(highs, dtype=torch.float32),
    )


def decode_theta(
    theta: np.ndarray,
    space: Mapping[str, Dim],
    base: BenchParams,
) -> BenchParams:
    """Map a transformed vector back into `BenchParams`."""
    changes: dict[str, float] = {}
    for val, (name, d) in zip(theta, space.items(), strict=True):
        if d.integer:
            changes[name] = float(np.clip(round(float(val)), d.low, d.high))
        elif d.log:
            changes[name] = float(np.exp(val))
        else:
            changes[name] = float(val)
    return base.updated(**changes)


def _sim_and_summarize(
    grn: GRN,
    theta_row: np.ndarray,
    *,
    base_params: BenchParams,
    space: Mapping[str, Dim],
    n_cells: int,
    library: TechnicalNoise,
    gene_means: Mapping[str, float],
    genes: Sequence[str],
    sim_seed: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    try:
        params = decode_theta(theta_row, space, base_params)
        counts = simulate_panel_counts(
            grn,
            params,
            n_cells=n_cells,
            library=library,
            gene_means=gene_means,
            genes=genes,
            seed=sim_seed,
        )
        if float((counts == 0.0).mean()) > 0.99:
            return theta_row, None
        stats = sbi.summarize_counts(counts)
        return (theta_row, stats) if np.all(np.isfinite(stats)) else (theta_row, None)
    except Exception:
        return theta_row, None


def run_arm_split(
    *,
    arm_key: str,
    arm_label: str,
    grn_name: str,
    do_shuffle: bool,
    split_seed: int,
    fit_adata: ad.AnnData,
    held_adata: ad.AnnData,
    genes: list[str],
    regulators: list[str],
    floor: dict[str, float],
    wfloor: dict[str, float],
    space: Mapping[str, Dim],
    base_params: BenchParams,
    out_dir: Path,
    args: argparse.Namespace,
) -> pd.DataFrame:
    """Infer GRN, run/load SBI simulations, fit NPE seeds, and score on held-out controls."""
    arm_dir = out_dir / f"{arm_key}_split{split_seed}"
    arm_dir.mkdir(parents=True, exist_ok=True)
    eval_fp = arm_dir / "eval_held.csv"
    if eval_fp.exists() and not args.overwrite:
        logger.info("[%s | split %d] Loaded cached evaluation %s", arm_label, split_seed, eval_fp)
        return pd.read_csv(eval_fp)

    # 1. Infer (or reload) GRN on fit_adata only.
    grn_fp = arm_dir / "grn.pkl"
    if grn_fp.exists() and not args.overwrite:
        g = GRN.load_pickle(grn_fp)
    else:
        # RegDiffusion writes `result_logs/` in cwd; isolate inside arm_dir.
        with contextlib.chdir(arm_dir):
            g = infer_grn(
                grn_name,
                fit_adata,
                regulators,
                regdiffusion_steps=args.regdiffusion_steps,
                seed=split_seed,
            )
        if do_shuffle:
            g = shuffled_grn(g, genes, seed=split_seed)
        g.save_pickle(grn_fp)

    # 2. Extract raw control counts for fit and held-out halves.
    def _ctrl_csr(a: ad.AnnData) -> sp.csr_matrix:
        sub = a[(a.obs["pert"] == "control").to_numpy(), genes]
        return sp.csr_matrix(sub.layers["counts"], dtype=np.float64)

    fit_ctrl = _ctrl_csr(fit_adata)
    held_ctrl = _ctrl_csr(held_adata)
    gene_means = dict(zip(genes, np.asarray(fit_ctrl.mean(0)).ravel(), strict=True))
    library = TechnicalNoise.from_counts(fit_ctrl)
    logger.info(
        "[%s | split %d] GRN: %d nodes, %d edges | fit=%d, held=%d ctrl cells | lib=(%.2f, %.2f)",
        arm_label,
        split_seed,
        g.graph.number_of_nodes(),
        g.graph.number_of_edges(),
        fit_ctrl.shape[0],
        held_ctrl.shape[0],
        library.library_mu,
        library.library_sigma,
    )

    # 3. Generate (or reload) SBI prior simulations once per (arm, split).
    prior = build_space_prior(space)
    sims_fp = arm_dir / "sims.pt"
    if sims_fp.exists() and not args.overwrite:
        payload = torch.load(sims_fp, weights_only=True)
        theta_all, x_all = payload["theta"].float(), payload["x"].float()
        logger.info("[%s | split %d] Loaded %d cached simulations", arm_label, split_seed, len(theta_all))
    else:
        torch.manual_seed(split_seed)
        theta_np = prior.sample((args.n_sims,)).numpy()
        gen = Parallel(n_jobs=args.n_jobs, return_as="generator")(
            delayed(_sim_and_summarize)(
                g,
                theta_np[i],
                base_params=base_params,
                space=space,
                n_cells=args.sim_cells,
                library=library,
                gene_means=gene_means,
                genes=genes,
                sim_seed=10_000 * split_seed + i,
            )
            for i in range(args.n_sims)
        )
        valid = [
            (t, x)
            for t, x in sbi._track(
                gen,
                description=f"{arm_label} (split {split_seed})",
                total=args.n_sims,
                enabled=not args.no_progress,
            )
            if x is not None
        ]
        theta_all = torch.from_numpy(np.stack([t for t, _ in valid])).float()
        x_all = torch.from_numpy(np.stack([x for _, x in valid])).float()
        torch.save({"theta": theta_all, "x": x_all}, sims_fp)
        logger.info(
            "[%s | split %d] Completed %d/%d valid simulations",
            arm_label,
            split_seed,
            len(theta_all),
            args.n_sims,
        )

    # 4. Fit NPE across `sbi_seeds` (reusing the same simulated dataset).
    x_obs = torch.from_numpy(sbi.summarize_counts(fit_ctrl.toarray())).float()
    candidates: dict[str, BenchParams] = {"start": base_params}

    for s in args.sbi_seeds:
        torch.manual_seed(s)
        est = posterior_nn(model="nsf", hidden_features=32, num_transforms=3, num_bins=8)
        inf = NPE(prior=prior, density_estimator=est, show_progress_bars=False)
        net = inf.append_simulations(theta_all, x_all).train(
            learning_rate=5e-4, training_batch_size=128
        )
        post = inf.build_posterior(net)
        samples = post.sample((args.n_posterior_samples,), x=x_obs, show_progress_bars=False)
        if args.point_estimate == "map":
            idx = int(post.log_prob(samples, x=x_obs).argmax())
            chosen = samples[idx].numpy()
        else:
            chosen = samples.median(dim=0).values.numpy()
        candidates[f"sbi_seed{s}"] = decode_theta(chosen, space, base_params)

    (arm_dir / "optima.json").write_text(
        json.dumps(
            {k: {d: getattr(p, d) for d in space} for k, p in candidates.items()},
            indent=2,
        )
    )

    # 5. Held-out evaluation with fresh simulation seeds on `held_ctrl`.
    def _eval_one(label: str, params: BenchParams, seed: int) -> dict[str, Any]:
        counts = simulate_panel_counts(
            g,
            params,
            n_cells=held_ctrl.shape[0],
            library=library,
            gene_means=gene_means,
            genes=genes,
            seed=seed,
        )
        m = metrics.score(
            held_ctrl,
            sp.csr_matrix(counts, dtype=np.float64),
            seed,
            floor,
            wass_floor=wfloor,
        )
        return {
            "arm": arm_label,
            "arm_key": arm_key,
            "split": split_seed,
            "candidate": label,
            "seed": seed,
            **m,
        }

    rows = Parallel(n_jobs=args.n_jobs, max_nbytes=None)(
        delayed(_eval_one)(lab, p, es) for lab, p in candidates.items() for es in args.eval_seeds
    )
    ev_df = pd.DataFrame(rows)
    ev_df.to_csv(eval_fp, index=False)
    return ev_df


# ---------------------------------------------------------------------------
# 5. Table aggregation (Console + Typst matching colleague's tables.typ)
# ---------------------------------------------------------------------------

TYPST_PREAMBLE = r"""// SERGIO SBI tuning table — NeurIPS-style layout
#set page(paper: "us-letter", margin: (x: 1.5in, y: 1in))
#set text(font: "TeX Gyre Termes", size: 10pt)
#set par(justify: true)

// Table captions above the table, as in the NeurIPS style
#show figure.where(kind: table): set figure.caption(position: top)
#show figure.caption: it => {
  set text(size: 9pt)
  set par(justify: true, leading: 0.55em)
  block(width: 100%, align(left)[*#it.supplement~#context it.counter.display(it.numbering).*~#it.body])
}
#show figure: set block(spacing: 2.2em)

// ---------- helpers ----------
#let shade = luma(238)
#let pm(m, s, bold: false, mark: none) = {
  let body = [#m#h(0.15em)#text(size: 0.85em)[$plus.minus$#h(0.1em)#s]]
  if bold { body = strong(body) }
  // zero-width box keeps the marker from shifting the centered number
  if mark != none { body = [#body#box(width: 0pt, place(dx: 0.12em, dy: -0.75em, text(size: 0.75em, mark)))] }
  body
}
#let dg = sym.dagger
#let ddg = sym.dagger.double
#let sec = sym.section
#let pil = sym.pilcrow
#let ast = sym.ast.basic

// rows: (label, ((m,s,bold,mark)... x6))
#let tuning-table(rows, objective: none) = {
  // objective: index of metric group (0,1,2) directly optimized -> its Tuned column is shaded
  let obj-col = if objective == none { -1 } else { 2 + 2 * objective }
  set text(size: 8pt)
  table(
    columns: (auto, 1fr, 1fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center, center, center, center),
    stroke: none,
    inset: (x: 3pt, y: 2.6pt),
    fill: (x, y) => if x == obj-col and y >= 2 { shade },
    table.hline(stroke: 0.8pt),
    table.header(
      [], table.cell(colspan: 2)[c2st AUC $arrow.b$],
      table.cell(colspan: 2)[Wasserstein ($times$floor) $arrow.b$],
      table.cell(colspan: 2)[Summary stats ($times$floor) $arrow.b$],
      table.hline(start: 1, end: 3, stroke: 0.4pt),
      table.hline(start: 3, end: 5, stroke: 0.4pt),
      table.hline(start: 5, end: 7, stroke: 0.4pt),
      [Edge set], [Start], [Tuned], [Start], [Tuned], [Start], [Tuned],
    ),
    table.hline(stroke: 0.5pt),
    table.cell(fill: none)[_Real vs. real_],
    table.cell(colspan: 2, fill: none)[_0.50_],
    table.cell(colspan: 2, fill: none)[_1.00_],
    table.cell(colspan: 2, fill: none)[_1.00_],
    table.hline(stroke: 0.5pt),
    ..rows.enumerate().map(((i, r)) => {
      let (label, cells) = r
      (label, ..cells.map(c => pm(c.at(0), c.at(1), bold: c.at(2, default: false), mark: c.at(3, default: none))))
    }).flatten(),
    table.hline(stroke: 0.8pt),
  )
}

// shorthand: c(mean, sd) / b(...) bold / with marks
#let c(m, s, mark: none) = (m, s, false, mark)
#let b(m, s, mark: none) = (m, s, true, mark)
"""

_MARK_SYMBOLS: tuple[str, ...] = ("dg", "ddg", "sec", "pil", "ast")


def format_tables(all_evals: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Aggregate per-seed evaluations into Mean ± SD across splits (console + Typst)."""
    df = all_evals.assign(kind=np.where(all_evals["candidate"] == "start", "Start", "Tuned"))
    # Average over eval seeds (and SBI seeds for Tuned) inside each (arm, split) first.
    per_split = df.groupby(["arm", "split", "kind"], sort=False)[
        ["c2st_auc", "wasserstein", "handcrafted"]
    ].mean()

    arm_order = [lbl for _, _, lbl in ARMS if lbl in per_split.index.get_level_values("arm")]
    metrics_spec = [
        ("c2st_auc", "c2st AUC", 3),
        ("wasserstein", "Wasserstein (xfloor)", 2),
        ("handcrafted", "Summary stats (xfloor)", 2),
    ]

    n_splits = int(all_evals["split"].nunique())
    n_eval_seeds = int(all_evals["seed"].nunique())
    n_sbi_seeds = int(all_evals.loc[all_evals["candidate"] != "start", "candidate"].nunique())

    # Precompute stats per (arm, metric) so we can identify column minima and needed marks.
    stats: dict[tuple[str, str], tuple[float, float, float, float, int]] = {}
    partial_counts: set[int] = set()
    for arm in arm_order:
        sub = per_split.loc[arm]
        for col, _, _ in metrics_spec:
            s_vals = sub.xs("Start", level="kind")[col]
            t_vals = sub.xs("Tuned", level="kind")[col]
            n_imp = int((t_vals < s_vals).sum())
            if n_imp < n_splits:
                partial_counts.add(n_imp)
            s_m = float(s_vals.mean())
            s_sd = float(s_vals.std(ddof=1)) if n_splits > 1 else 0.0
            t_m = float(t_vals.mean())
            t_sd = float(t_vals.std(ddof=1)) if n_splits > 1 else 0.0
            stats[(arm, col)] = (s_m, s_sd, t_m, t_sd, n_imp)

    best_tuned = {
        col: min(arm_order, key=lambda a: stats[(a, col)][2]) for col, _, _ in metrics_spec
    }
    ordered_partials = sorted(partial_counts, reverse=True)
    mark_for: dict[int, str] = {
        cnt: _MARK_SYMBOLS[idx] if idx < len(_MARK_SYMBOLS) else f'"({cnt}/{n_splits})"'
        for idx, cnt in enumerate(ordered_partials)
    }

    console_rows: list[dict[str, Any]] = []
    typst_rows: list[str] = []
    pad = max(len(a) for a in arm_order) + 2

    for arm in arm_order:
        row: dict[str, Any] = {"Edge set": arm}
        typ_cells: list[str] = []
        for col, title, dec in metrics_spec:
            s_m, s_sd, t_m, t_sd, n_imp = stats[(arm, col)]
            row[f"{title} Start"] = f"{s_m:.{dec}f} ± {s_sd:.{dec}f}"
            row[f"{title} Tuned"] = f"{t_m:.{dec}f} ± {t_sd:.{dec}f} ({n_imp}/{n_splits})"

            typ_cells.append(f'c("{s_m:.{dec}f}","{s_sd:.{dec}f}")')
            fn = "b" if best_tuned[col] == arm else "c"
            if n_imp < n_splits:
                typ_cells.append(f'{fn}("{t_m:.{dec}f}","{t_sd:.{dec}f}", mark: {mark_for[n_imp]})')
            else:
                typ_cells.append(f'{fn}("{t_m:.{dec}f}","{t_sd:.{dec}f}")')

        console_rows.append(row)
        label_col = f"[{arm}],".ljust(pad + 1)
        typst_rows.append(f"    ({label_col} ({', '.join(typ_cells)})),")

    if ordered_partials:
        legend = "; ".join(
            f"#{mark_for[cnt]} {cnt}/{n_splits} splits"
            if mark_for[cnt] in _MARK_SYMBOLS
            else f"{cnt}/{n_splits} splits"
            for cnt in ordered_partials
        )
        imp_note = f"Tuned improves on Start in all {n_splits} splits unless marked ({legend})."
    else:
        imp_note = f"Tuned improves on Start in all {n_splits} splits."

    caption = (
        "Realism of SERGIO-simulated Norman et al. (2019) control cells before "
        "(Start; data-informed parameters) and after simulation-based inference "
        f"(Tuned; NPE on 30 count summary statistics). Mean $plus.minus$ s.d. over "
        f"{n_splits} fit/held-out splits, each scored on the held-out half with "
        f"{n_eval_seeds} fresh simulation seeds (Tuned values averaged over "
        f"{n_sbi_seeds} SBI seeds). Wasserstein and summary-statistic distances "
        "are given as multiples of the real-vs.-real floor; lower is better "
        "throughout. None of the three evaluation metrics was directly optimized, "
        f"so all three serve as independent checks. Bold: best tuned value per column. {imp_note}"
    )

    typst_doc = "\n".join(
        [
            TYPST_PREAMBLE,
            "// ---------- Table: SBI (NPE) ----------",
            "#figure(",
            "  kind: table,",
            f"  caption: [{caption}],",
            "  tuning-table(objective: none, (",
            *typst_rows,
            "  )),",
            ") <tab:tuning_sbi>",
            "",
        ]
    )
    return pd.DataFrame(console_rows), typst_doc


# ---------------------------------------------------------------------------
# 6. CLI entry point
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--arms",
        nargs="+",
        default=[f"{g}{'_shuffled' if sh else ''}" for g, sh, _ in ARMS],
        help="Subset of arms to run (e.g. none perturbed_de ridge).",
    )
    p.add_argument("--splits", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--sbi-seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--eval-seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    p.add_argument("--n-sims", type=int, default=800, help="Prior simulations per (arm, split).")
    p.add_argument("--sim-cells", type=int, default=500, help="Cells per SBI training simulation.")
    p.add_argument("--n-posterior-samples", type=int, default=2000)
    p.add_argument("--point-estimate", choices=["map", "median"], default="map")
    p.add_argument("--include-dropout", action="store_true", help="Also tune dropout_k / dropout_q.")
    p.add_argument("--n-hvg", type=int, default=500)
    p.add_argument("--regdiffusion-steps", type=int, default=250)
    p.add_argument("--safety-iter", type=int, default=150)
    p.add_argument("--scale-iter", type=int, default=10)
    p.add_argument("--n-jobs", type=int, default=-2)
    p.add_argument("--out", type=Path, default=data.CACHE_PATH / "sbi_benchmark")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--no-progress", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(logging.INFO)
    t0 = time.monotonic()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    space: dict[str, Dim] = dict(SEARCH_SPACE)
    if args.include_dropout:
        space |= DROPOUT_SPACE
    base_params = BenchParams(safety_iter=args.safety_iter, scale_iter=args.scale_iter)

    # 1. Load Norman 2019 once (raw counts in layers["counts"] for SBI & metrics).
    raw_adata, _ = data.prep_norman2019(n_hvg=args.n_hvg, keep_counts=True)
    adata: ad.AnnData = raw_adata
    genes: list[str] = [str(g) for g in adata.var_names]
    regulators: list[str] = sorted(set(genes) & set(data.load_human_TF_list()))
    logger.info("Loaded Norman 2019: %s, %d TF regulators.", adata.shape, len(regulators))

    # 2. Compute (or reload) real-vs-real floors once across all control cells.
    floors_fp = out_dir / "floors.json"
    if floors_fp.exists() and not args.overwrite:
        floors = json.loads(floors_fp.read_text())
        floor, wfloor = floors["handcrafted"], floors["wasserstein"]
        logger.info("Loaded cached floors from %s", floors_fp)
    else:
        all_ctrl = sp.csr_matrix(
            adata[(adata.obs["pert"] == "control").to_numpy(), genes].layers["counts"],
            dtype=np.float64,
        )
        logger.info("Computing real-vs-real metric floors on %d control cells...", all_ctrl.shape[0])
        floor = metrics.compare_floor(all_ctrl, list(range(10)), [0, 10], n_jobs=args.n_jobs)
        wfloor = metrics.wasserstein_floor(all_ctrl, list(range(10)), [0, 10], n_jobs=args.n_jobs)
        floors_fp.write_text(json.dumps({"handcrafted": floor, "wasserstein": wfloor}, indent=2))

    # 3. Run selected arms across splits.
    selected_arms = [
        (f"{g}{'_shuffled' if sh else ''}", g, sh, lbl)
        for g, sh, lbl in ARMS
        if f"{g}{'_shuffled' if sh else ''}" in set(args.arms)
    ]
    all_dfs: list[pd.DataFrame] = []

    for split_seed in args.splits:
        fit_adata, held_adata = split_fit_held(adata, split_seed)
        for arm_key, grn_name, do_shuffle, arm_label in selected_arms:
            ev_df = run_arm_split(
                arm_key=arm_key,
                arm_label=arm_label,
                grn_name=grn_name,
                do_shuffle=do_shuffle,
                split_seed=split_seed,
                fit_adata=fit_adata,
                held_adata=held_adata,
                genes=genes,
                regulators=regulators,
                floor=floor,
                wfloor=wfloor,
                space=space,
                base_params=base_params,
                out_dir=out_dir,
                args=args,
            )
            all_dfs.append(ev_df)

    # 4. Save combined raw evaluations + formatted tables.
    combined = pd.concat(all_dfs, ignore_index=True)
    combined.to_csv(out_dir / "all_evals.csv", index=False)

    table_df, typst_str = format_tables(combined)
    table_df.to_csv(out_dir / "summary_table.csv", index=False)
    (out_dir / "summary_table.typ").write_text(typst_str)

    logger.info("SBI Benchmark Table:\n%s", table_df.to_string(index=False))
    logger.info(
        "Finished in %.1f min. Typst saved to %s",
        (time.monotonic() - t0) / 60.0,
        out_dir / "summary_table.typ",
    )


if __name__ == "__main__":
    main()
