# src/roche/sbi.py

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import Any, TypeVar

import anndata as ad
import numpy as np
from joblib import Parallel, delayed
from rich.progress import track as rich_track
from sbi.inference import NPE
from sbi.neural_nets import posterior_nn
from sbi.utils import BoxUniform
import torch
import torch.nn as nn

from roche.sim import SergioSimulator, SimParams

logger: logging.Logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

T = TypeVar("T")

DEFAULT_BOUNDS: dict[str, tuple[float, float]] = {
    "k_scale": (0.05, 3.0),
    "noise_s": (0.05, 1.5),
    "outlier_mu": (0.0, 4.5),
    "library_mu": (1.0, 8.0),  # ln(total UMI across GRN panel)
    "library_sigma": (0.05, 1.2),
    "dropout_k": (1.0, 25.0),
    "dropout_q": (5.0, 95.0),
}


def _track(
    items: Iterable[T],
    *,
    description: str,
    total: int | None = None,
    enabled: bool = True,
) -> Iterator[T]:
    """Use marimo's live progress bar in notebooks, falling back to `rich.progress.track`."""
    if not enabled:
        yield from items
        return
    try:
        import marimo as mo

        if mo.running_in_notebook():
            yield from mo.status.progress_bar(
                items, title=description, total=total, show_rate=True, show_eta=True
            )
            return
    except ImportError:
        pass
    yield from rich_track(items, description=description, total=total)


def _simulate_one(
    simulator: SergioSimulator,
    summary_fn: Callable[[np.ndarray], np.ndarray],
    theta_row: np.ndarray,
    n_cells: int,
    sim_seed: int,
    max_zero_frac: float,
) -> tuple[np.ndarray, np.ndarray | None, str]:
    """Run one simulation + summary; returns `(theta, stats_or_None, status)`."""
    try:
        counts = simulator.simulate_counts(theta_row, n_cells=n_cells, seed=sim_seed)
        if float((counts == 0.0).mean()) > max_zero_frac:
            return theta_row, None, "empty"
        stats = summary_fn(counts)
        if np.all(np.isfinite(stats)):
            return theta_row, stats, "ok"
        return theta_row, None, "nonfinite"
    except Exception as exc:
        return theta_row, None, f"error:{exc}"


def summarize_counts(counts: np.ndarray) -> np.ndarray:
    """Compress a `(n_cells, n_genes)` raw UMI count matrix into 30 summary stats.

    Invariant to cell order and cell count. Avoids zero-collapsed lower-tail
    quantiles that destabilize `sbi` z-scoring while preserving mean-dropout
    and mean-variance coupling.
    """
    raw = np.asarray(counts, dtype=np.float64)
    log_x = np.log1p(raw)

    gene_means = log_x.mean(axis=0)
    gene_stds = log_x.std(axis=0)
    gene_zeros = (raw == 0.0).mean(axis=0)
    cell_libs = np.log1p(raw.sum(axis=1))

    # 1. Cell library totals (5): log1p UMI sum per cell -> anchors library_mu & library_sigma.
    s_cell_libs = np.quantile(cell_libs, [0.1, 0.25, 0.5, 0.75, 0.9])

    # 2. Gene mean expression (5): drops zero-collapsed q10; adds q99 for the high-expression tail.
    s_gene_means = np.quantile(gene_means, [0.25, 0.5, 0.75, 0.9, 0.99])

    # 3. Gene dispersion & overdispersion (6): log1p std quantiles + raw-count log1p(Fano factor).
    s_gene_stds = np.quantile(gene_stds, [0.25, 0.5, 0.75, 0.9])
    raw_means = raw.mean(axis=0)
    raw_vars = raw.var(axis=0)
    expressed = raw_means > 1e-8
    if bool(expressed.any()):
        log_fano = np.log1p(raw_vars[expressed] / raw_means[expressed])
        s_fano = np.quantile(log_fano, [0.5, 0.75])
    else:
        s_fano = np.zeros(2, dtype=np.float64)

    # 4. Sparsity & paired mean-dropout curve (5): overall zero fraction + avg zero fraction
    #    within each expression quartile (lowest to highest) -> anchors dropout_q & dropout_k.
    mean_bins = np.array_split(np.argsort(gene_means), 4)
    s_dropout = np.array(
        [
            float((raw == 0.0).mean()),
            *(float(gene_zeros[b].mean()) if len(b) else 0.0 for b in mean_bins),
        ]
    )

    # 5. Off-diagonal gene-gene correlations (6): co-expression mean, spread, median, and upper tail.
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.corrcoef(log_x, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    tri = corr[np.triu_indices(corr.shape[0], k=1)]
    s_corr = np.array(
        [
            tri.mean(),  # average pairwise correlation
            tri.std(),  # spread of pairwise correlations
            np.quantile(tri, 0.5),  # median correlation
            np.quantile(tri, 0.95),  # strong co-expression tail
            (np.abs(tri) > 0.1).mean(),  # fraction of pairs with |r| > 0.1
            (np.abs(tri) > 0.2).mean(),  # fraction of pairs with |r| > 0.2
        ]
    )

    # 6. Top-3 PCA explained variance ratios (3): rank-1 depth scaling vs. isotropic noise.
    centered = log_x - gene_means
    total_var = float(np.sum(centered**2))
    if total_var > 1e-12:
        sv = np.linalg.svd(centered, full_matrices=False, compute_uv=False)
        evr = (sv**2) / total_var
        s_pca = np.pad(evr[:3], (0, max(0, 3 - len(evr))))
    else:
        s_pca = np.zeros(3, dtype=np.float64)

    summary = np.concatenate(
        [s_cell_libs, s_gene_means, s_gene_stds, s_fano, s_dropout, s_corr, s_pca]
    )
    return np.nan_to_num(summary, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


@dataclass
class SBIResult:
    """Trained NPE posterior bundled with the PyTorch net and held-out val split."""

    posterior: Any
    density_estimator: nn.Module
    bounds: dict[str, tuple[float, float]]
    train_loss: list[float]
    val_loss: list[float]
    theta_val: torch.Tensor
    x_val: torch.Tensor

    def sample(
        self, x_obs: torch.Tensor | np.ndarray, *, n_samples: int = 2000
    ) -> torch.Tensor:
        """Draw samples from `p(theta | x_obs)`."""
        x_t = (
            x_obs if isinstance(x_obs, torch.Tensor) else torch.from_numpy(x_obs)
        ).float()
        return self.posterior.sample((n_samples,), x=x_t, show_progress_bars=False)

    def median_params(self, samples: torch.Tensor) -> SimParams:
        """Coordinate-wise median point estimate from posterior samples."""
        return SimParams.from_vector(samples.median(dim=0).values.numpy())

    def map_params(
        self, samples: torch.Tensor, x_obs: torch.Tensor | np.ndarray
    ) -> SimParams:
        """Highest-density (approximate MAP) point estimate among `samples`."""
        x_t = (
            x_obs if isinstance(x_obs, torch.Tensor) else torch.from_numpy(x_obs)
        ).float()
        log_probs = self.posterior.log_prob(samples, x=x_t)
        return SimParams.from_vector(samples[int(log_probs.argmax())].numpy())


@dataclass
class SBIPipeline:
    """Orchestrates prior sampling, `sergio_rs` caching, and NPE training.

    Parameters
    ----------
    simulator : SergioSimulator
        Fixed-GRN simulator producing raw UMI count matrices.
    bounds : Mapping[str, tuple[float, float]] | None, optional
        Optional `(low, high)` prior overrides merged onto `DEFAULT_BOUNDS`.
    summary_fn : Callable[[np.ndarray], np.ndarray], default=summarize_counts
        Function mapping raw counts `(n_cells, n_genes)` to a 1D feature vector.
    """

    simulator: SergioSimulator
    bounds: Mapping[str, tuple[float, float]] | None = None
    summary_fn: Callable[[np.ndarray], np.ndarray] = summarize_counts
    _bounds: dict[str, tuple[float, float]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._bounds = {**DEFAULT_BOUNDS, **(dict(self.bounds) if self.bounds else {})}

    @property
    def prior(self) -> BoxUniform:
        """Uniform box prior over `SimParams`."""
        names = SimParams.names()
        low = torch.tensor([self._bounds[n][0] for n in names], dtype=torch.float32)
        high = torch.tensor([self._bounds[n][1] for n in names], dtype=torch.float32)
        return BoxUniform(low=low, high=high)

    def summarize_real(
        self, adata: ad.AnnData, *, layer: str | None = "counts"
    ) -> torch.Tensor:
        """Extract aligned raw counts from `adata` and compute `x_obs`."""
        counts = self.simulator.extract_real_counts(adata, layer=layer)
        return torch.from_numpy(self.summary_fn(counts)).float()

    def run_simulations(
        self,
        *,
        n_sims: int = 800,
        n_cells: int = 500,
        max_zero_frac: float = 0.99,
        n_jobs: int = -2,
        cache_path: str | Path | None = None,
        overwrite: bool = False,
        seed: int = 0,
        show_progress: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample prior `theta`, run `sergio_rs` in parallel via joblib, and optionally cache.

        `n_jobs` follows joblib conventions: `-2` uses all cores minus one,
        `-1` uses all cores, and `1` runs sequentially in-process.
        """
        cache = Path(cache_path) if cache_path is not None else None
        n_params = len(SimParams.names())
        if cache is not None and cache.exists() and not overwrite:
            payload = torch.load(cache, weights_only=True)
            theta, x = payload["theta"].float(), payload["x"].float()
            if theta.shape[1] != n_params or (
                self.summary_fn is summarize_counts and x.shape[1] != 30
            ):
                raise ValueError(
                    f"Cache shape mismatch (got theta={tuple(theta.shape)}, x={tuple(x.shape)}; "
                    f"expected n_params={n_params}, x_dim=30). Pass overwrite=True to regenerate."
                )
            logger.info("Loaded %d cached simulations from %s.", len(theta), cache)
            return theta, x

        torch.manual_seed(seed)
        theta_np = self.prior.sample((n_sims,)).numpy()

        # `return_as="generator"` keeps deterministic order while streaming live progress.
        results = Parallel(n_jobs=n_jobs, return_as="generator")(
            delayed(_simulate_one)(
                self.simulator,
                self.summary_fn,
                theta_np[i],
                n_cells,
                1000 + seed + i,
                max_zero_frac,
            )
            for i in range(n_sims)
        )

        valid_theta: list[np.ndarray] = []
        valid_x: list[np.ndarray] = []
        dropped_empty = 0

        for i, (t_row, stats, status) in enumerate(
            _track(
                results,
                description="Simulating sergio_rs",
                total=n_sims,
                enabled=show_progress,
            )
        ):
            if stats is not None:
                valid_theta.append(t_row)
                valid_x.append(stats)
            elif status == "empty":
                dropped_empty += 1
            else:
                logger.debug("Simulation %d skipped (%s).", i, status)

        if not valid_theta:
            raise RuntimeError("All simulations failed or exceeded max_zero_frac.")

        theta_all = torch.from_numpy(np.stack(valid_theta)).float()
        x_all = torch.from_numpy(np.stack(valid_x)).float()
        logger.info(
            "Completed %d/%d valid simulations (%d dropped as near-empty).",
            len(theta_all),
            n_sims,
            dropped_empty,
        )

        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"theta": theta_all, "x": x_all}, cache)
        return theta_all, x_all

    def fit(
        self,
        theta: torch.Tensor,
        x: torch.Tensor,
        *,
        density_estimator: str | Callable[..., Any] = "nsf",
        nn_kwargs: Mapping[str, Any] | None = None,
        train_kwargs: Mapping[str, Any] | None = None,
        holdout_frac: float = 0.1,
        device: str = "cpu",
        seed: int = 0,
        show_progress: bool = True,
    ) -> SBIResult:
        """Train `sbi.inference.NPE` on `(theta, x)` with an outer holdout split.

        `sbi` defaults (used whenever `nn_kwargs` / `train_kwargs` omit a key):
        - `density_estimator`: `"maf"` in sbi (defaulted to `"nsf"` here).
        - `nn_kwargs` -> `posterior_nn(...)`: `hidden_features=50`,
          `num_transforms=5`, `num_bins=10` (nsf), `z_score_theta="independent"`,
          `z_score_x="independent"`, `embedding_net=nn.Identity()`.
        - `train_kwargs` -> `inference.train(...)`: `training_batch_size=200`,
          `learning_rate=5e-4`, `validation_fraction=0.1`,
          `stop_after_epochs=20`, `clip_max_norm=5.0`.
        """
        torch.manual_seed(seed)
        n_hold = max(20, int(round(holdout_frac * len(theta))))
        if len(theta) <= n_hold:
            raise ValueError(
                f"Need more than {n_hold} simulations for a train/val split."
            )

        perm = torch.randperm(len(theta))
        theta_val, x_val = theta[perm[:n_hold]], x[perm[:n_hold]]
        theta_train, x_train = theta[perm[n_hold:]], x[perm[n_hold:]]

        estimator: str | Callable[..., Any] = (
            posterior_nn(model=density_estimator, **nn_kwargs)
            if isinstance(density_estimator, str) and nn_kwargs
            else density_estimator
        )
        inference = NPE(
            prior=self.prior,
            density_estimator=estimator,
            device=device,
            show_progress_bars=show_progress,
        )
        net: nn.Module = inference.append_simulations(theta_train, x_train).train(
            **(dict(train_kwargs) if train_kwargs else {})
        )
        posterior = inference.build_posterior(net)

        summary: dict[str, Any] = (
            getattr(inference, "summary", None)
            or getattr(inference, "_summary", None)
            or {}
        )
        train_loss = [float(v) for v in summary.get("training_loss", [])]
        val_loss = [float(v) for v in summary.get("validation_loss", [])]

        logger.info(
            "Finished NPE training: %d epochs, best val NLL=%.3f.",
            len(val_loss),
            min(val_loss) if val_loss else float("nan"),
        )
        return SBIResult(
            posterior=posterior,
            density_estimator=net,
            bounds=dict(self._bounds),
            train_loss=train_loss,
            val_loss=val_loss,
            theta_val=theta_val,
            x_val=x_val,
        )
