"""Copy the small outputs of the reported runs into results/ (committed), then rebuild the tables.

Run folders live on cluster scratch (see jobs/*.sbatch). This keeps, per finished run (eval_held.csv
present), the files needed to rebuild every table and figure without rerunning anything:

  results/bo/<run>/    run_bo.py and run_splatter.py runs with tag _fixed (main results: BO, random search,
                       Splatter) or _wass (BO on the Wasserstein objective). config.json, grn_edges.csv,
                       floors.json, trials.csv (every BO trial), optima.json (tuned parameters),
                       eval_held.csv (held-out scores), splatter/params.txt (Splatter's estimated parameters).
  results/npe/<run>/   run_npe.py runs (no tag). config.json, grn_edges.csv, floors.json,
                       sims.json, posterior.csv, optima.json, eval_held.csv and npe_figure_inputs.pt
                       (the trained posterior networks, prior/posterior-predictive statistics, loss curves).

Existing run folders in results/ are replaced; runs no longer on scratch are left as they are.

Example:
    python src/scripts/collect_results.py --bo /scratch/$USER/roche_bo --npe /scratch/$USER/roche_npe
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BO_TAGS, NPE_TAGS = {"_fixed", "_wass"}, {""}
BO_FILES = ["config.json", "grn_edges.csv", "floors.json", "trials.csv", "optima.json", "eval_held.csv",
            "splatter/params.txt"]
NPE_FILES = ["config.json", "grn_edges.csv", "floors.json", "sims.json", "posterior.csv", "optima.json",
             "eval_held.csv", "npe_figure_inputs.pt"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bo", type=Path, required=True, help="Folder of run_bo.py / run_splatter.py runs.")
    p.add_argument("--npe", type=Path, required=True, help="Folder of run_npe.py runs.")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    return p.parse_args()


def collect(src: Path, dst: Path, tags: set[str], files: list[str]) -> int:
    n = 0
    for d in sorted(src.glob("*/")):
        cfg = d / "config.json"
        if not (cfg.exists() and (d / "eval_held.csv").exists()):
            continue
        c = json.loads(cfg.read_text())
        if c.get("tag", "") not in tags or "drivers" in c:  # "drivers" = pre-full-panel runs
            continue
        target = dst / d.name
        shutil.rmtree(target, ignore_errors=True)
        for f in files:
            if (d / f).exists():
                (target / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(d / f, target / f)
        n += 1
    return n


def main() -> None:
    args = parse_args()
    print("bo runs:", collect(args.bo, args.out / "bo", BO_TAGS, BO_FILES))
    print("npe runs:", collect(args.npe, args.out / "npe", NPE_TAGS, NPE_FILES))
    # Main table (+ BO vs NPE), and the Wasserstein-objective table.
    for tag, npe_tag in [("_fixed", ""), ("_wass", None)]:
        cmd = [sys.executable, str(ROOT / "src/scripts/make_table.py"), "--runs", str(args.out / "bo"),
               "--tag", tag, "--out", str(args.out / "tables" / tag.lstrip("_"))]
        if npe_tag is not None:
            cmd += ["--npe-runs", str(args.out / "npe"), "--npe-tag", npe_tag]
        subprocess.run(cmd, check=False)


if __name__ == "__main__":
    main()
