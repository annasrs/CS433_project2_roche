"""SBI figures (prior coverage, posterior vs prior coverage, training curves) from run_npe.py runs.

Same plotting functions as `sbi_pipeline.py` (`roche.sbi_plot`), fed from the `npe_figure_inputs.pt`
that `run_npe.py` writes. One split, one panel/colour per network. The real-data star is the
mean of the statistics over 500-cell subsamples of the fit half, i.e. the `x_obs` NPE conditions on.

Usage: python src/scripts/npe_figures.py --runs /scratch/$USER/roche_npe --split 0 --out figures/npe
"""

import argparse
import logging
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from roche import sbi_plot

LABELS = {"perturbed_de": "DE", "ridge": "Ridge", "regdiffusion": "RegDiffusion", "none": "No edges"}
log = logging.getLogger("npe_figures")


def latest_run(runs: Path, arm: str, split: int, tag: str) -> Path:
    found = sorted(runs.glob(f"*_{arm}_split{split}{tag}/npe_figure_inputs.pt"))
    if not found:
        raise FileNotFoundError(f"No run_npe.py output for {arm}, split {split}, tag {tag!r} in {runs}.")
    return found[-1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, required=True, help="The --out folder of run_npe.py.")
    p.add_argument("--split", type=int, default=0)
    p.add_argument("--tag", default="")
    p.add_argument("--arms", nargs="+", default=list(LABELS), choices=list(LABELS))
    p.add_argument("--sbi-seed", type=int, default=0, help="NPE seed whose training curve is shown.")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)

    inputs = {}
    for arm in args.arms:
        fp = latest_run(args.runs, arm, args.split, args.tag)
        inputs[LABELS[arm]] = torch.load(fp, weights_only=False)
        log.info("%s: %s", arm, fp.parent.name)

    x_prior = {k: v["x_prior"] for k, v in inputs.items()}
    x_ppc = {k: v["x_ppc"] for k, v in inputs.items()}
    x_obs = next(iter(inputs.values()))["x_obs"]  # same fit cells and subsamples for every network
    obs_label = "Real controls (mean over 500-cell subsamples)"
    results = {k: SimpleNamespace(train_loss=v["losses"][args.sbi_seed]["training_loss"],
                                  val_loss=v["losses"][args.sbi_seed]["validation_loss"],
                                  density_estimator=v["nets"][args.sbi_seed])
               for k, v in inputs.items()}

    figs = {
        "prior_coverage_by_grn": sbi_plot.plot_prior_coverage_by_grn(x_prior, x_obs, obs_label=obs_label),
        "posterior_coverage_zoom": sbi_plot.plot_posterior_coverage_by_grn(x_ppc, x_obs, obs_label=obs_label),
        "posterior_coverage_collapse": sbi_plot.plot_posterior_coverage_by_grn(
            x_ppc, x_obs, x_prior_by_grn=x_prior, obs_label=obs_label),
        "training_curves_by_grn": sbi_plot.plot_training_curves_by_grn(results),
    }
    for name, fig in figs.items():
        fig.savefig(args.out / f"{name}_split{args.split}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        log.info("saved %s", args.out / f"{name}_split{args.split}.png")


if __name__ == "__main__":
    main()
