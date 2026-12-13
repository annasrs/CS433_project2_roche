from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import Any, TypeVar

import anndata as ad
import numpy as np
import pandas as pd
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
    "k_scale": (0.01, 3.0),
    "noise_s": (0.05, 1.5),
    "lib_log_mean": (-6.0, 2.0),
    "lib_log_std": (0.05, 1.2),
    "drop_midpoint": (-1.5, 3.5),
    "drop_shape": (0.5, 8.0),
}

_Q_LABELS: tuple[str, ...] = ("q10", "q25", "q50", "q75", "q90")
SUMMARY_STAT_NAMES: tuple[str, ...] = (
    *(f"gene_mean_{q}" for q in _Q_LABELS),
    *(f"gene_std_{q}" for q in _Q_LABELS),
    *(f"gene_zero_{q}" for q in _Q_LABELS),
    *(f"cell_lib_{q}" for q in _Q_LABELS),
    "corr_mean",
    "corr_std",
    "corr_q05",
    "corr_q25",
    "corr_q50",
    "corr_q75",
    "corr_q95",
    "corr_gt_0.1",
    "corr_gt_0.2",
    *(f"pca_evr_{i}" for i in range(1, 6)),
)


def _track(items: Iterable[T], *, description: str, enabled: bool = True) -> Iterator[T]:
    """Use marimo's live progress bar in notebooks, falling back to `rich.progress.track`."""
    if not enabled:
        yield from items
        return
    try:
        import marimo as mo

        if mo.running_in_notebook():
            yield from mo.status.progress_bar(
                items, title=description, show_rate=True, show_eta=True
            )
            return
    except ImportError:
        pass
    yield from rich_track(items, description=description)


def summarize_counts(counts: np.ndarray) -> np.ndarray:
    """Compress a `(n_cells, n_genes)` raw UMI count matrix into 34 summary stats.

    Invariant to cell order and cell count so simulated batches of any size
    compare directly to real scRNA-seq matrices.

    Parameters
    ----------
    counts : np.ndarray
        Raw UMI count matrix of shape `(n_cells, n_genes)`.

    Returns
    -------
    np.ndarray
        1D `float32` vector matching `SUMMARY_STAT_NAMES`.
    """
    raw = np.asarray(counts, dtype=np.float64)
    log_x = np.log1p(raw)
    q_grid = [0.1, 0.25, 0.5, 0.75, 0.9]

    gene_means = log_x.mean(axis=0)
    gene_stds = log_x.std(axis=0)
    gene_zeros = (raw == 0.0).mean(axis=0)
    cell_libs = np.log1p(raw.sum(axis=1))

    # Pairwise gene correlations; zero-variance genes yield NaN -> 0.0.
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.corrcoef(log_x, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    tri = corr[np.triu_indices(corr.shape[0], k=1)]
    corr_feats = np.concatenate(
        [
            np.array([tri.mean(), tri.std()]),
            np.quantile(tri, [0.05, 0.25, 0.5, 0.75, 0.95]),
            np.array([(np.abs(tri) > 0.1).mean(), (np.abs(tri) > 0.2).mean()]),
        ]
    )

    # Top-5 PCA explained variance ratios capture global co-expression dimensionality.
    centered = log_x - gene_means
    total_var = float(np.sum(centered**2))
    if total_var > 1e-12:
        sv = np.linalg.svd(centered, full_matrices=False, compute_uv=False)
        evr = (sv**2) / total_var
        top5 = np.pad(evr[:5], (0, max(0, 5 - len(evr))))
    else:
        top5 = np.zeros(5, dtype=np.float64)

    summary = np.concatenate(
        [
            np.quantile(gene_means, q_grid),
            np.quantile(gene_stds, q_grid),
            np.quantile(gene_zeros, q_grid),
            np.quantile(cell_libs, q_grid),
            corr_feats,
            top5,
        ]
    )
    return np.nan_to_num(summary, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


@dataclass
class SBIResult:
    """Trained NPE posterior bundled with the PyTorch net and held-out val split.

    Attributes
    ----------
    posterior : Any
        Trained `sbi` posterior supporting `.sample(...)` and `.log_prob(...)`.
    density_estimator : nn.Module
        Underlying PyTorch conditional density network trained by `sbi`.
    param_names : tuple[str, ...]
        Parameter names matching columns of `theta_val` and posterior draws.
    bounds : dict[str, tuple[float, float]]
        Prior `(low, high)` bounds per parameter.
    train_loss : list[float]
        Per-epoch training negative log-likelihood recorded by `sbi`.
    val_loss : list[float]
        Per-epoch internal validation negative log-likelihood recorded by `sbi`.
    theta_val : torch.Tensor
        Outer held-out true parameter vectors `(n_val, n_params)` never seen
        during training or early stopping.
    x_val : torch.Tensor
        Outer held-out summary vectors `(n_val, n_stats)`.
    """

    posterior: Any
    density_estimator: nn.Module
    param_names: tuple[str, ...]
    bounds: dict[str, tuple[float, float]]
    train_loss: list[float]
    val_loss: list[float]
    theta_val: torch.Tensor
    x_val: torch.Tensor

    @property
    def num_trainable_params(self) -> int:
        """Total trainable PyTorch weights in `density_estimator`."""
        return sum(p.numel() for p in self.density_estimator.parameters() if p.requires_grad)

    def sample(
        self,
        x_obs: torch.Tensor | np.ndarray,
        *,
        n_samples: int = 2000,
    ) -> torch.Tensor:
        """Draw samples from `p(theta | x_obs)`."""
        x_t = (x_obs if isinstance(x_obs, torch.Tensor) else torch.from_numpy(x_obs)).float()
        return self.posterior.sample((n_samples,), x=x_t, show_progress_bars=False)

    def median_params(self, samples: torch.Tensor) -> SimParams:
        """Convert posterior samples into a `SimParams` point estimate via median."""
        return SimParams.from_vector(samples.median(dim=0).values.numpy())

    def summarize_samples(self, samples: torch.Tensor) -> pd.DataFrame:
        """Return 5/50/95% credible intervals alongside prior bounds."""
        arr = samples.numpy()
        return pd.DataFrame(
            {
                "parameter": list(self.param_names),
                "q05": np.quantile(arr, 0.05, axis=0),
                "median": np.median(arr, axis=0),
                "q95": np.quantile(arr, 0.95, axis=0),
                "prior_low": [self.bounds[n][0] for n in self.param_names],
                "prior_high": [self.bounds[n][1] for n in self.param_names],
            }
        )

    def evaluate_recovery(
        self,
        *,
        max_eval: int = 40,
        n_samples: int = 250,
        show_progress: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Score parameter recovery on the outer held-out synthetic split.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            `(true_theta, pred_mean, pred_std)`, each of shape `(n_eval, n_params)`.
        """
        n = min(max_eval, len(self.x_val))
        means, stds = [], []
        for i in _track(range(n), description="Evaluating recovery", enabled=show_progress):
            s = self.sample(self.x_val[i], n_samples=n_samples)
            means.append(s.mean(dim=0))
            stds.append(s.std(dim=0))
        return (
            self.theta_val[:n].numpy(),
            torch.stack(means).numpy(),
            torch.stack(stds).numpy(),
        )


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
    stat_names : tuple[str, ...], default=SUMMARY_STAT_NAMES
        Feature names matching the output of `summary_fn` (used for diagnostics).
    """

    simulator: SergioSimulator
    bounds: Mapping[str, tuple[float, float]] | None = None
    summary_fn: Callable[[np.ndarray], np.ndarray] = summarize_counts
    stat_names: tuple[str, ...] = SUMMARY_STAT_NAMES
    _bounds: dict[str, tuple[float, float]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._bounds = {**DEFAULT_BOUNDS, **(dict(self.bounds) if self.bounds else {})}

    @property
    def param_names(self) -> tuple[str, ...]:
        """Parameter names in canonical `SimParams` order."""
        return SimParams.names()

    @property
    def prior(self) -> BoxUniform:
        """Uniform box prior over `SimParams`."""
        low = torch.tensor([self._bounds[n][0] for n in self.param_names], dtype=torch.float32)
        high = torch.tensor([self._bounds[n][1] for n in self.param_names], dtype=torch.float32)
        return BoxUniform(low=low, high=high)

    def summarize_real(
        self,
        adata: ad.AnnData,
        *,
        layer: str | None = "counts",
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
        cache_path: str | Path | None = None,
        overwrite: bool = False,
        seed: int = 0,
        show_progress: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample prior `theta`, run `sergio_rs`, drop near-empty runs, and optionally cache.

        Parameters
        ----------
        n_sims : int, default=800
            Number of prior parameter vectors to simulate.
        n_cells : int, default=500
            Cells simulated per parameter draw.
        max_zero_frac : float, default=0.99
            Drop simulations whose zero fraction exceeds this threshold so
            degenerate all-zero runs do not distort `sbi`'s internal z-scoring.
        cache_path : str | Path | None, optional
            If provided, load from or save `(theta, x)` to this `.pt` file.
        overwrite : bool, default=False
            Re-run simulations even when `cache_path` already exists.
        seed : int, default=0
            Base random seed for prior sampling and simulations.
        show_progress : bool, default=True
            Display a live progress bar during simulation.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            `(theta, x)` tensors of valid simulations.
        """
        cache = Path(cache_path) if cache_path is not None else None
        if cache is not None and cache.exists() and not overwrite:
            payload = torch.load(cache, weights_only=True)
            theta, x = payload["theta"].float(), payload["x"].float()
            if theta.shape[1] != len(self.param_names):
                raise ValueError(
                    f"Cache has {theta.shape[1]} params, expected {len(self.param_names)}. "
                    "Pass overwrite=True to regenerate."
                )
            logger.info("Loaded %d cached simulations from %s.", len(theta), cache)
            return theta, x

        torch.manual_seed(seed)
        theta_draw = self.prior.sample((n_sims,))
        valid_theta: list[torch.Tensor] = []
        valid_x: list[torch.Tensor] = []
        dropped_empty = 0

        for i in _track(range(n_sims), description="Simulating sergio_rs", enabled=show_progress):
            t = theta_draw[i]
            try:
                counts = self.simulator.simulate_counts(
                    t.numpy(), n_cells=n_cells, seed=1000 + seed + i
                )
                if float((counts == 0.0).mean()) > max_zero_frac:
                    dropped_empty += 1
                    continue
                stats = self.summary_fn(counts)
                if np.all(np.isfinite(stats)):
                    valid_theta.append(t)
                    valid_x.append(torch.from_numpy(stats))
            except Exception as exc:
                logger.debug("Simulation %d failed: %s", i, exc)

        if not valid_theta:
            raise RuntimeError("All simulations failed or exceeded max_zero_frac.")

        theta_all = torch.stack(valid_theta).float()
        x_all = torch.stack(valid_x).float()
        logger.info(
            "Completed %d/%d valid simulations (%d dropped as near-empty).",
            len(theta_all),
            n_sims,
            dropped_empty,
        )

        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"theta": theta_all, "x": x_all}, cache)
            logger.info("Saved simulations to %s.", cache)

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
        """Train an `sbi.inference.NPE` density estimator on `(theta, x)`.

        Holds out `holdout_frac` *before* handing data to `sbi` so synthetic
        recovery is measured on runs never seen by training or early stopping.

        `sbi` defaults (used whenever `nn_kwargs` / `train_kwargs` omit a key):
        - `density_estimator`: `"maf"` in sbi (defaulted to `"nsf"` here for
          better flexibility on bounded/skewed posteriors; `"mdn"` is lighter).
        - `nn_kwargs` -> `posterior_nn(...)`: `hidden_features=50`,
          `num_transforms=5`, `num_bins=10` (nsf), `num_components=10` (mdn),
          `z_score_theta="independent"`, `z_score_x="independent"`,
          `embedding_net=nn.Identity()`.
        - `train_kwargs` -> `inference.train(...)`: `training_batch_size=200`,
          `learning_rate=5e-4`, `validation_fraction=0.1`,
          `stop_after_epochs=20`, `max_num_epochs=2**31-1`, `clip_max_norm=5.0`.
        """
        torch.manual_seed(seed)

        n_hold = max(20, int(round(holdout_frac * len(theta))))
        if len(theta) <= n_hold:
            raise ValueError(f"Need more than {n_hold} simulations to form a train/val split.")

        # Shuffle deterministically before splitting into outer holdout vs. train.
        perm = torch.randperm(len(theta))
        theta_val, x_val = theta[perm[:n_hold]], x[perm[:n_hold]]
        theta_train, x_train = theta[perm[n_hold:]], x[perm[n_hold:]]

        # Wrap string names in `posterior_nn` only when the caller overrides NN defaults.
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
        logger.info(
            "Training NPE (%s) on %d sims (%d held out, %d params, %d stats).",
            density_estimator if isinstance(density_estimator, str) else "custom",
            len(theta_train),
            n_hold,
            len(self.param_names),
            x.shape[1],
        )

        net: nn.Module = inference.append_simulations(theta_train, x_train).train(
            **(dict(train_kwargs) if train_kwargs else {})
        )
        posterior = inference.build_posterior(net)

        # sbi >= 0.23 exposes `.summary`; older releases use `._summary`.
        summary: dict[str, Any] = (
            getattr(inference, "summary", None) or getattr(inference, "_summary", None) or {}
        )
        train_loss = [float(v) for v in summary.get("training_loss", [])]
        val_loss = [float(v) for v in summary.get("validation_loss", [])]

        result = SBIResult(
            posterior=posterior,
            density_estimator=net,
            param_names=self.param_names,
            bounds=dict(self._bounds),
            train_loss=train_loss,
            val_loss=val_loss,
            theta_val=theta_val,
            x_val=x_val,
        )
        logger.info(
            "Finished NPE training: %d epochs, %s weights, best val NLL=%.3f.",
            len(val_loss),
            f"{result.num_trainable_params:,}",
            min(val_loss) if val_loss else float("nan"),
        )
        return result
