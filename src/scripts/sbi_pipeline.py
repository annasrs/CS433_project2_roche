import logging
import pickle
from pathlib import Path
from typing import Any
import time

import anndata as ad
import numpy as np
import torch
from rich.logging import RichHandler
from rich.console import Console
from rich.text import Text

from roche import data, grn, sbi, sim
from roche.grn import GRN

GLOBAL_SEED: int = 0

# Panel & GRN sizing (kept modest so 3x sergio_rs SBI runs stay fast and comparable)
N_ADDITIONAL_HVGS_TO_KEEP: int = 300
MAX_TARGETS_PER_REG: int = 20
USE_TF_ONLY_REGULATORS: bool = False  # True -> restrict regulators to human_TF_list

# SBI simulation & NPE training settings
N_SIMS: int = 1500
N_CELLS: int = 500
N_POSTERIOR_SAMPLES: int = 2000
NN_KWARGS: dict[str, Any] = {"hidden_features": 32, "num_transforms": 3, "num_bins": 8}
TRAIN_KWARGS: dict[str, Any] = {"learning_rate": 5e-4, "training_batch_size": 128}


logger = logging.getLogger(__name__)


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
        lvl_name, lvl_style = self._LEVELS.get(record.levelno, (record.levelname[:5].rjust(5), "white"))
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
    """Replace any existing root handlers with `TracingHandler`."""
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.WARNING)
    root.addHandler(TracingHandler())
    logging.getLogger("roche").setLevel(level)
    logging.getLogger(__name__).setLevel(level)


def load_or_build_grn(cache_fp: Path, builder) -> GRN:
    """Load a cached `GRN` pickle or build and persist it."""
    if data.check_path_exists(cache_fp, and_is_readable=True):
        logger.info("Loaded cached GRN from %s", cache_fp)
        return GRN.load_pickle(cache_fp)
    inferred: GRN = builder()
    inferred.save_pickle(cache_fp)
    logger.info("Saved GRN to %s", cache_fp)
    return inferred


def main() -> None:
    setup_logging(logging.INFO)

    run_dir = data.CACHE_PATH / f"hvg{N_ADDITIONAL_HVGS_TO_KEEP}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & prepare Norman 2019 (normalized `.X` for GRNs, raw `layers["counts"]` for SBI)
    human_tfs: set[str] = set(data.load_human_TF_list())
    raw_adata, singles = data.prep_norman2019(
        n_hvg=N_ADDITIONAL_HVGS_TO_KEEP,
        min_cells_per_gene=100,
        target_sum=1e4,
        log1p=True,
        keep_counts=True,
    )
    adata: ad.AnnData = raw_adata
    adata_ctrl: ad.AnnData = adata[adata.obs["pert"] == "control"].copy()

    # Shared deterministic regulator list across all three GRN methods
    regulators: list[str] = (
        sorted(human_tfs & set(singles)) if USE_TF_ONLY_REGULATORS else sorted(singles)
    )
    logger.info(
        "Data ready: %d total cells (%d controls), %d panel genes, %d regulators.",
        adata.n_obs,
        adata_ctrl.n_obs,
        adata.n_vars,
        len(regulators),
    )

    # 2. Infer (or reload) GRNs; match Ridge & RegDiffusion edge counts to Perturbed DE
    grn_pertde = load_or_build_grn(
        run_dir / "grn_pertde.pkl",
        lambda: GRN.from_perturbed_de(
            adata,
            regulators=regulators,
            max_targets_per_reg=MAX_TARGETS_PER_REG,
            show_progress=True,
        ),
    )
    target_edges: int = grn_pertde.graph.number_of_edges()
    logger.info("Matching observational GRN edge budget to perturbed_de (%d edges).", target_edges)

    grn_ridge = load_or_build_grn(
        run_dir / "grn_ridge.pkl",
        lambda: GRN.from_ridge(
            adata_ctrl,
            regulators=regulators,
            max_edges=target_edges,
            show_progress=True,
        ),
    )
    grn_regdiff = load_or_build_grn(
        run_dir / "grn_regdiff.pkl",
        lambda: GRN.from_regdiffusion(
            adata_ctrl,
            regulators=regulators,
            max_edges=target_edges,
            layer="counts",
            seed=GLOBAL_SEED,
            show_progress=True,
        ),
    )

    grns: dict[str, GRN] = {
        "pertde": grn_pertde,
        "ridge": grn_ridge,
        "regdiff": grn_regdiff,
    }

    # 3. Run SBI calibration + cache full results per GRN
    for name, grn in grns.items():
        logger.info("=== [%s] %d nodes, %d edges, %d roots ===", name, grn.graph.number_of_nodes(), grn.graph.number_of_edges(), len(grn.roots()))

        simulator = sim.SergioSimulator.from_grn(grn, valid_genes=adata_ctrl.var_names)
        pipe = sbi.SBIPipeline(simulator=simulator)

        theta, x = pipe.run_simulations(
            n_sims=N_SIMS,
            n_cells=N_CELLS,
            cache_path=run_dir / f"sbi_sims_{name}.pt",
            overwrite=False,
            seed=GLOBAL_SEED,
            show_progress=True,
        )
        #x_obs = pipe.summarize_real(adata_ctrl, layer="counts")

        """
        result = pipe.fit(
            theta,
            x,
            density_estimator="nsf",
            nn_kwargs=NN_KWARGS,
            train_kwargs=TRAIN_KWARGS,
            seed=GLOBAL_SEED,
            show_progress=True,
        )
        torch.manual_seed(GLOBAL_SEED)
        samples = result.sample(x_obs, n_samples=N_POSTERIOR_SAMPLES)
        median_params = result.median_params(samples)
        map_params = result.map_params(samples, x_obs)

        # Precompute real, posterior, and fixed-seed prior counts for downstream PPC plots
        torch.manual_seed(9001 + GLOBAL_SEED)
        prior_theta = pipe.prior.sample((1,))[0].numpy()
        bundle = {
            "name": name,
            "result": result,
            "x_sim": x,
            "x_obs": x_obs,
            "samples": samples,
            "median_params": median_params,
            "map_params": map_params,
            "real_counts": simulator.extract_real_counts(adata_ctrl, layer="counts"),
            "post_counts_median": simulator.simulate_counts(
                median_params, n_cells=N_CELLS, seed=9002
            ),
            "post_counts_map": simulator.simulate_counts(
                map_params, n_cells=N_CELLS, seed=9003
            ),
            "prior_counts": simulator.simulate_counts(
                prior_theta, n_cells=N_CELLS, seed=9001
            ),
        }
        """

if __name__ == "__main__":
    main()
