"""LaTeX table of the SERGIO BO results (outputs of run_bo.py), with Splatter as a baseline.

Reads every run folder under --runs whose config.json has the given --tag, keeps the latest run
per (GRN, shuffle, sampler, split), and writes --out/table1_tuning.tex (booktabs): held-out
realism at the data-informed start and at the BO optimum, mean +- SD over splits.

Splatter runs (run_splatter.py, written to the same folder with the same --tag) appear as a
baseline row: their parameters are estimated by splatEstimate, so they have no Start/Tuned pair
and are not in the bold "best tuned" comparison.

With --npe-runs (outputs of run_npe.py), also writes --out/table_npe<npe-tag>.tex: held-out realism of
the NPE estimate next to the BO optimum, on the same splits, cells and simulation seeds.

Example:
    python src/scripts/make_table.py --runs /scratch/$USER/roche_bo --tag _fixed --out figures \
        --npe-runs /scratch/$USER/roche_npe
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

NETWORKS = {"perturbed_de": "DE", "ridge": "Ridge", "regdiffusion": "RegDiffusion"}
BASELINES = {"splatter": "Splatter (estimated)"}  # no optimizer: one value per split, no Start
METRICS = ["c2st_auc", "c2st_gain", "wasserstein", "handcrafted"]  # all: lower is more realistic

OBJ_TEXT = {"c2st_gain": ("c2st gain", "Wasserstein and the summary statistics"),
            "wasserstein": ("the Wasserstein distance", "c2st AUC and the summary statistics"),
            "handcrafted": ("the summary statistics", "c2st AUC and Wasserstein")}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, required=True, help="Folder holding run_bo.py / run_splatter.py runs.")
    p.add_argument("--tag", default="_fixed", help="Only runs with this --tag ('' for untagged runs).")
    p.add_argument("--out", type=Path, default=Path("figures"))
    p.add_argument("--npe-runs", type=Path, help="Folder holding run_npe.py runs (adds the BO-vs-NPE table).")
    p.add_argument("--npe-tag", default="", help="Only NPE runs with this --tag (default: no tag).")
    return p.parse_args()


def load_runs(root: Path, tag: str) -> list[dict]:
    """One dict per finished run (eval_held.csv present), latest per (grn, shuffle, sampler, split)."""
    runs = {}
    for d in sorted(root.glob("*/")):  # folder names start with a timestamp: later wins
        cfg_file, ev_file = d / "config.json", d / "eval_held.csv"
        if not (cfg_file.exists() and ev_file.exists()):
            continue
        cfg = json.loads(cfg_file.read_text())
        if cfg.get("tag", "") != tag or "drivers" in cfg:  # "drivers" = pre-full-panel runs
            continue
        baseline = cfg["grn"] in BASELINES
        # Baselines have no optimizer; file them with the main (TPE) runs.
        sampler = "tpe" if baseline else cfg.get("sampler", "tpe")
        shuffle = cfg.get("shuffle", False)
        arm = cfg["grn"] + ("_shuffled" if shuffle else "")
        runs[(arm, sampler, cfg["split"])] = {
            "arm": arm, "sampler": sampler, "split": cfg["split"],
            "objective": None if baseline else cfg.get("objective", "c2st_gain"),
            "eval": pd.read_csv(ev_file),
        }
    return list(runs.values())


def load_npe_runs(root: Path, tag: str) -> list[dict]:
    """As `load_runs`, for run_npe.py outputs: latest finished run per (arm, split) with this tag."""
    runs = {}
    for d in sorted(root.glob("*/")):
        cfg_file, ev_file = d / "config.json", d / "eval_held.csv"
        if not (cfg_file.exists() and ev_file.exists()):
            continue
        cfg = json.loads(cfg_file.read_text())
        if cfg.get("tag", "") != tag:
            continue
        arm = cfg["grn"] + ("_shuffled" if cfg.get("shuffle", False) else "")
        runs[(arm, cfg["split"])] = {"arm": arm, "sampler": "npe", "split": cfg["split"],
                                     "eval": pd.read_csv(ev_file)}
    return list(runs.values())


def held_out_table(runs: list[dict]) -> pd.DataFrame:
    """Per run and phase (start / optimum): held-out metrics, averaged over eval seeds and, for the
    optimum, over the optimizer seeds. A baseline's single candidate counts as its optimum."""
    rows = []
    for r in runs:
        ev = r["eval"].copy()
        ev["phase"] = np.where(ev["candidate"] == "start", "start", "optimum")
        for phase, m in ev.groupby("phase")[METRICS].mean().iterrows():
            rows.append({k: r[k] for k in ("arm", "sampler", "split")} | {"phase": phase} | m.to_dict())
    return pd.DataFrame(rows)


def arm_order() -> list[tuple[str, str]]:
    """(arm, label), top to bottom: no edges, then each network above its shuffled null."""
    out = [("none", "No edges")]
    for k, name in NETWORKS.items():
        out += [(k, name), (k + "_shuffled", f"{name}, shuffled")]
    return out


def table_tuning(df: pd.DataFrame, objective: str, out: Path) -> None:
    """LaTeX table (booktabs): held-out realism at the data-informed start and at the BO optimum.

    Mean +- SD over splits (each split: mean of eval seeds; optimum also averaged over BO seeds).
    Best tuned SERGIO value per metric in bold. Baselines get one value spanning both columns.
    Caption gives the paired per-split counts.
    """
    d = df[df["sampler"] == "tpe"]
    present = set(d["arm"])
    arms = [a for a in arm_order() if a[0] in present]
    baselines = [(a, label) for a, label in BASELINES.items() if a in present]
    cols = [("c2st_auc", "c2st AUC", 3, "0.50"), ("wasserstein", r"Wasserstein ($\times$ floor)", 2, "1.00"),
            ("handcrafted", r"Summary stats ($\times$ floor)", 2, "1.00")]
    stat = {(arm, ph, c): (g[c].mean(), g[c].std(ddof=1)) for (arm, ph), g in d.groupby(["arm", "phase"])
            for c, _, _, _ in cols}
    best = {c: min(stat[(a, "optimum", c)][0] for a, _ in arms if (a, "optimum", c) in stat) for c, *_ in cols}

    def fmt(arm, ph, c, nd):
        m, sd = stat[(arm, ph, c)]
        return f"{m:.{nd}f} $\\pm$ {sd:.{nd}f}"

    def cell(arm, ph, c, nd):
        if (arm, ph, c) not in stat:
            return "--"
        txt = fmt(arm, ph, c, nd)
        return f"\\textbf{{{txt}}}" if ph == "optimum" and round(stat[(arm, ph, c)][0], nd) == round(best[c], nd) \
            else txt

    counts = []  # paired: splits where the optimum beats the start, per metric
    for c, name, _, _ in cols:
        ks = []
        for arm, label in arms:
            p = d[d["arm"] == arm].pivot_table(index="split", columns="phase", values=c)
            if {"start", "optimum"} <= set(p.columns):
                ks.append((label, int((p["optimum"] < p["start"]).sum()), len(p)))
        n_all = sum(k == n for _, k, n in ks)
        counts.append(f"{name.split(' (')[0]}: {n_all}/{len(ks)} settings on all splits"
                      + (f" (otherwise {', '.join(f'{l} {k}/{n}' for l, k, n in ks if k != n)})"
                         if n_all < len(ks) else ""))
    n_splits = d["split"].nunique()
    span = lambda txt: f"\\multicolumn{{2}}{{c}}{{{txt}}}"
    lines = [
        r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{l" + "cc" * len(cols) + "}", r"\toprule",
        " & " + " & ".join(span(f"{name} $\\downarrow$") for _, name, _, _ in cols) + r" \\",
        " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(cols))),
        "Setting & " + " & ".join(["Start & Tuned"] * len(cols)) + r" \\", r"\midrule",
        r"\textit{Real vs.\ real (reference)} & " + " & ".join(span(f"\\textit{{{ref}}}") for *_, ref in cols)
        + r" \\",
    ]
    for arm, label in baselines:
        lines.append(f"{label} & " + " & ".join(span(fmt(arm, "optimum", c, nd) if (arm, "optimum", c) in stat
                                                     else "--") for c, _, nd, _ in cols) + r" \\")
    lines.append(r"\midrule")
    for i, (arm, label) in enumerate(arms):
        lines.append(f"{label} & " + " & ".join(f"{cell(arm, 'start', c, nd)} & {cell(arm, 'optimum', c, nd)}"
                                                for c, _, nd, _ in cols) + r" \\")
        if arm == "none" or arm.endswith("_shuffled") and i < len(arms) - 1:
            lines.append(r"\addlinespace")
    obj_name, unoptimized = OBJ_TEXT[objective]
    baseline_text = (r"Splatter: parameters estimated from the fit half by \texttt{splatEstimate} (defaults, "
                     r"no BO; simulated genes assigned to real genes by rank of mean expression), so it has a "
                     r"single value per metric, scored like the SERGIO runs. " if baselines else "")
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\caption{Realism of SERGIO on held-out Norman~2019 control cells before (Start: data-informed "
        r"parameters) and after Bayesian optimization (Tuned). Mean $\pm$ SD over " + str(n_splits)
        + r" fit/held-out splits; each value is scored on the held-out half with 5 new simulation seeds "
        r"(Tuned: mean of 3 BO seeds). Lower is more realistic; the reference row is the distance between two "
        r"halves of real control cells. " + baseline_text
        + r"All three metrics score the same parameters: BO minimized a single "
        f"objective, {obj_name}, on the fit half; {unoptimized} were not "
        r"optimized and serve as independent checks. Best tuned SERGIO value per "
        r"column in bold. Tuned better than Start on the same split, "
        + "; ".join(counts).replace("%", r"\%") + r".}",
        r"\label{tab:tuning" + ("" if objective == "c2st_gain" else "_" + objective) + "}", r"\end{table*}",
    ]
    (out / "table1_tuning.tex").write_text("\n".join(lines) + "\n")
    print("wrote", out / "table1_tuning.tex")
    typst_tuning(d, arms, baselines, stat, best, objective, n_splits, out)


TYPST_COLS = [("c2st_auc", "c2st AUC", 3, "0.50"), ("wasserstein", "Wasserstein (×floor)", 2, "1.00"),
              ("handcrafted", "Summary stats (×floor)", 2, "1.00")]
OBJ_COL = {"c2st_gain": 0, "wasserstein": 1, "handcrafted": 2}  # which metric pair holds the objective
MARKS = ["†", "‡", "§", "¶"]


def typst_tuning(d, arms, baselines, stat, best, objective, n_splits, out: Path) -> None:
    """The same table as Typst (table1_tuning.typ), to `#include` in the report.

    Objective's Tuned column shaded; best tuned value per column in bold; a Tuned value that beats
    Start in fewer than all splits gets a mark, explained in the caption (e.g. † 4/5).
    """
    beats = {}  # (arm, metric) -> splits where Tuned < Start
    for arm, _ in arms:
        for c, *_ in TYPST_COLS:
            p = d[d["arm"] == arm].pivot_table(index="split", columns="phase", values=c)
            if {"start", "optimum"} <= set(p.columns):
                beats[(arm, c)] = int((p["optimum"] < p["start"]).sum())
    partial = sorted({k for k in beats.values() if k < n_splits}, reverse=True)
    mark = {k: MARKS[i] for i, k in enumerate(partial)}

    def val(arm, ph, c, nd):
        m, sd = stat[(arm, ph, c)]
        return f"{m:.{nd}f} ± {sd:.{nd}f}"

    def cell(arm, ph, c, nd):
        if (arm, ph, c) not in stat:
            return "[--]"
        txt = val(arm, ph, c, nd)
        if ph == "optimum" and beats.get((arm, c), n_splits) < n_splits:
            txt += " " + mark[beats[(arm, c)]]
        is_best = ph == "optimum" and round(stat[(arm, ph, c)][0], nd) == round(best[c], nd)
        return f"strong[{txt}]" if is_best else f"[{txt}]"

    span = lambda txt: f"table.cell(colspan: 2)[{txt}]"
    shade = 2 + 2 * OBJ_COL[objective]
    rows = [f"    [_Real vs. real_], " + ", ".join(span(f"_{ref}_") for *_, ref in TYPST_COLS) + ","]
    for arm, label in baselines:
        rows.append(f"    [{label}], " + ", ".join(
            span(val(arm, "optimum", c, nd)) if (arm, "optimum", c) in stat else span("--")
            for c, _, nd, _ in TYPST_COLS) + ",")
    for arm, label in arms:
        rows.append(f"    [{label}], " + ", ".join(f"{cell(arm, 'start', c, nd)}, {cell(arm, 'optimum', c, nd)}"
                                                 for c, _, nd, _ in TYPST_COLS) + ",")
    first_sim_row = 3 + len(baselines)  # header (2 rows) + real-vs-real + baselines
    obj_name, unoptimized = OBJ_TEXT[objective]
    legend = (" Tuned improves on Start in all " + str(n_splits) + " splits unless marked ("
              + ", ".join(f"{mark[k]} {k}/{n_splits}" for k in partial) + ")." if partial
              else f" Tuned improves on Start in all {n_splits} splits.")
    baseline_text = (" Splatter: parameters estimated from the fit half by `splatEstimate` (no BO), so one "
                     "value per metric." if baselines else "")
    label = "tab:tuning" + ("" if objective == "c2st_gain" else "_" + objective)
    text = f"""// Generated by src/scripts/make_table.py from the run results: do not edit by hand.
#figure(
  placement: top,
  scope: "parent",
  text(size: 9.5pt, table(
    columns: 7,
    align: (left,) + (center,) * 6,
    stroke: none,
    inset: (x: 3pt, y: 2pt),
    fill: (x, y) => if x == {shade} and y >= {first_sim_row} {{ luma(225) }},
    table.hline(),
    table.header(
      [], {", ".join(span(f"{name} ↓") for _, name, _, _ in TYPST_COLS)},
      [Edge set], {", ".join(["[Start], [Tuned]"] * len(TYPST_COLS))},
    ),
    table.hline(stroke: 0.5pt),
{chr(10).join(rows)}
    table.hline(),
  )),
  caption: [Realism of simulated control cells before (Start) and after Bayesian optimization (Tuned), with {obj_name} as the objective. Mean ± s.d. over {n_splits} splits, scored on the held-out half with 5 new simulation seeds (Tuned: mean of 3 optimizer seeds). Wasserstein and summary-statistic distances are multiples of the real-vs-real floor. Only the shaded metric was optimized; {unoptimized} are independent checks. Bold: best Tuned value per column.{legend}{baseline_text}],
) <{label}>
"""
    (out / "table1_tuning.typ").write_text(text)
    print("wrote", out / "table1_tuning.typ")


def table_npe(bo: pd.DataFrame, npe: pd.DataFrame, npe_tag: str, out: Path) -> None:
    """LaTeX table: held-out realism of the BO optimum and the NPE estimate, side by side.

    Only (arm, split) pairs present in both are used, so the comparison is paired: same held-out cells
    and simulation seeds (the shared Start values are checked to be identical). Mean +- SD over splits
    (each split: mean of eval seeds and of the 3 optimizer / NPE seeds). Better of the two in bold.
    """
    d = pd.concat([bo[bo["sampler"] == "tpe"], npe])
    pairs = set(zip(bo.loc[bo["sampler"] == "tpe", "arm"], bo.loc[bo["sampler"] == "tpe", "split"])) \
        & set(zip(npe["arm"], npe["split"]))
    d = d[[(a, k) in pairs for a, k in zip(d["arm"], d["split"])]]
    starts = d[d["phase"] == "start"].pivot_table(index=["arm", "split"], columns="sampler", values=METRICS[0])
    if not np.allclose(starts["tpe"], starts["npe"]):
        print("warning: Start differs between BO and NPE runs: not the same cells or seeds")
    opt = d[d["phase"] == "optimum"]
    present = set(opt["arm"])
    arms = [a for a in arm_order() if a[0] in present]
    cols = [("c2st_auc", "c2st AUC", 3), ("wasserstein", r"Wasserstein ($\times$ floor)", 2),
            ("handcrafted", r"Summary stats ($\times$ floor)", 2)]
    stat = {(arm, smp, c): (g[c].mean(), g[c].std(ddof=1)) for (arm, smp), g in opt.groupby(["arm", "sampler"])
            for c, _, _ in cols}

    def cell(arm, smp, c, nd):
        m, sd = stat[(arm, smp, c)]
        other = stat[(arm, "npe" if smp == "tpe" else "tpe", c)][0]
        txt = f"{m:.{nd}f} $\\pm$ {sd:.{nd}f}"
        return f"\\textbf{{{txt}}}" if round(m, nd) < round(other, nd) else txt

    wins, n_pairs = [], 0  # paired counts: splits where NPE beats BO / beats Start
    for c, name, _ in cols:
        w = opt.pivot_table(index=["arm", "split"], columns="sampler", values=c)
        n_pairs = len(w)
        wins.append(f"{name.split(' (')[0]} {int((w['npe'] < w['tpe']).sum())}/{len(w)}")
    p = d[d["sampler"] == "npe"].pivot_table(index=["arm", "split"], columns="phase", values="c2st_gain")
    beats_start = {label: int((p.loc[arm, "optimum"] < p.loc[arm, "start"]).sum()) for arm, label in arms}
    n_splits = opt["split"].nunique()
    span = lambda txt: f"\\multicolumn{{2}}{{c}}{{{txt}}}"
    lines = [
        r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{l" + "cc" * len(cols) + "}", r"\toprule",
        " & " + " & ".join(span(f"{name} $\\downarrow$") for _, name, _ in cols) + r" \\",
        " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(cols))),
        "Setting & " + " & ".join(["BO & NPE"] * len(cols)) + r" \\", r"\midrule",
    ]
    for i, (arm, label) in enumerate(arms):
        lines.append(f"{label} & " + " & ".join(f"{cell(arm, 'tpe', c, nd)} & {cell(arm, 'npe', c, nd)}"
                                                for c, _, nd in cols) + r" \\")
        if arm == "none" or arm.endswith("_shuffled") and i < len(arms) - 1:
            lines.append(r"\addlinespace")
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\caption{Held-out realism of the parameters chosen by Bayesian optimization (BO, c2st objective) "
        r"and by neural posterior estimation (NPE), on the same splits, held-out cells and simulation seeds. "
        r"Mean $\pm$ SD over " + str(n_splits) + r" splits (3 optimizer or NPE seeds each). Lower is more "
        r"realistic; better of the two in bold. NPE better than BO on the same split: " + ", ".join(wins)
        + r" setting--split pairs. NPE better than Start on c2st gain: "
        + ", ".join(f"{l} {k}/{n_splits}" for l, k in beats_start.items()) + r".}",
        r"\label{tab:npe" + npe_tag + "}", r"\end{table*}",
    ]
    (out / f"table_npe{npe_tag}.tex").write_text("\n".join(lines) + "\n")
    print("wrote", out / f"table_npe{npe_tag}.tex", f"({n_pairs} setting-split pairs)")

    # Same table as Typst, to `#include` in the report.
    def tcell(arm, smp, c, nd):
        m, sd = stat[(arm, smp, c)]
        other = stat[(arm, "npe" if smp == "tpe" else "tpe", c)][0]
        txt = f"{m:.{nd}f} ± {sd:.{nd}f}"
        return f"strong[{txt}]" if round(m, nd) < round(other, nd) else f"[{txt}]"

    tspan = lambda txt: f"table.cell(colspan: 2)[{txt}]"
    rows = [f"    [{label}], " + ", ".join(f"{tcell(arm, 'tpe', c, nd)}, {tcell(arm, 'npe', c, nd)}"
                                         for c, _, nd, _ in TYPST_COLS) + "," for arm, label in arms]
    text = f"""// Generated by src/scripts/make_table.py from the run results: do not edit by hand.
#figure(
  placement: top,
  scope: "parent",
  text(size: 9.5pt, table(
    columns: 7,
    align: (left,) + (center,) * 6,
    stroke: none,
    inset: (x: 3pt, y: 2pt),
    table.hline(),
    table.header(
      [], {", ".join(tspan(f"{name} ↓") for _, name, _, _ in TYPST_COLS)},
      [Edge set], {", ".join(["[BO], [NPE]"] * len(TYPST_COLS))},
    ),
    table.hline(stroke: 0.5pt),
{chr(10).join(rows)}
    table.hline(),
  )),
  caption: [Held-out realism of the parameters chosen by Bayesian optimization (BO, c2st objective, as in @tab:tuning) and by neural posterior estimation (NPE), on the same splits, held-out cells and simulation seeds. Mean ± s.d. over {n_splits} splits (3 optimizer or NPE seeds each). Lower is better; bold: better of the two. NPE better than BO on the same split: {", ".join(wins)} network–split pairs. NPE better than Start on c2st gain: {", ".join(f"{l} {k}/{n_splits}" for l, k in beats_start.items())}.],
) <tab:npe{npe_tag}>
"""
    (out / f"table_npe{npe_tag}.typ").write_text(text)
    print("wrote", out / f"table_npe{npe_tag}.typ")


def main() -> None:
    args = parse_args()
    runs = load_runs(args.runs, args.tag)
    if not runs:
        raise SystemExit(f"No finished runs with tag {args.tag!r} under {args.runs}.")
    objectives = {r["objective"] for r in runs} - {None}
    if len(objectives) != 1:
        raise SystemExit(f"Runs with tag {args.tag!r} have BO objectives {objectives}; use one tag per objective.")
    args.out.mkdir(parents=True, exist_ok=True)
    df = held_out_table(runs)
    print(f"{len(runs)} runs:", df[df.phase == "optimum"].groupby(["arm", "sampler"])["split"].nunique().to_dict())
    table_tuning(df, objectives.pop(), args.out)
    if args.npe_runs is not None:
        npe_runs = load_npe_runs(args.npe_runs, args.npe_tag)
        if not npe_runs:
            raise SystemExit(f"No finished NPE runs with tag {args.npe_tag!r} under {args.npe_runs}.")
        table_npe(df, held_out_table(npe_runs), args.npe_tag, args.out)


if __name__ == "__main__":
    main()
