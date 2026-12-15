"""Realism metrics: compare real and simulated raw UMI counts (cells x genes, same genes).
"""

import numpy as np
import scipy.sparse as sp
from joblib import Parallel, delayed
from scipy.stats import ks_2samp, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HANDCRAFTED: list[str] = [
    "ks_gene_log_mean",
    "ks_gene_log_var",
    "ks_gene_zero_frac",
    "ks_cell_log_libsize",
    "ks_cell_zero_frac",
    "mean_var_trend_mae",
    "ks_gene_corr",
]
WASSERSTEIN: list[str] = ["wass_gene", "swd_pca"]


# Handcrafted metrics: KS distances between real and simulated summaries.


def _gene_summaries(X: sp.spmatrix) -> dict[str, np.ndarray]:
    X = sp.csr_matrix(X, dtype=np.float64)
    mean = np.asarray(X.mean(0)).ravel()
    var = np.asarray(X.multiply(X).mean(0)).ravel() - mean**2
    return {
        "gene_log_mean": np.log1p(mean),
        "gene_log_var": np.log1p(var),
        "gene_zero_frac": 1 - np.asarray((X > 0).mean(0)).ravel(),
    }


def _cell_summaries(X: sp.spmatrix) -> dict[str, np.ndarray]:
    X = sp.csr_matrix(X)
    return {
        "cell_log_libsize": np.log1p(np.asarray(X.sum(1)).ravel()),
        "cell_zero_frac": 1 - np.asarray((X > 0).mean(1)).ravel(),
    }


def _gene_correlations(
    X: sp.spmatrix, top: np.ndarray, n_cells: int, rng: np.random.Generator
) -> np.ndarray:
    # Spearman correlations among the genes, on depth-normalized log counts.
    X = sp.csr_matrix(X)
    cells = rng.choice(X.shape[0], min(n_cells, X.shape[0]), replace=False)
    sub = X[cells][:, top].toarray()
    sub = np.log1p(sub / np.maximum(sub.sum(1, keepdims=True), 1) * 1e4)
    rho = spearmanr(sub).statistic
    return rho[np.triu_indices_from(rho, k=1)]


def _mean_var_trend_mae(real: dict, sim: dict, degree: int = 3) -> float:
    grid = np.quantile(real["gene_log_mean"], np.linspace(0.05, 0.95, 50))
    fits = [np.polyfit(s["gene_log_mean"], s["gene_log_var"], degree) for s in (real, sim)]
    return float(np.mean(np.abs(np.polyval(fits[0], grid) - np.polyval(fits[1], grid))))


def compare(
    real: sp.spmatrix,
    sim: sp.spmatrix,
    rng: np.random.Generator,
    n_corr_genes: int = 100,
    n_corr_cells: int = 2000,
) -> dict[str, float]:
    """The 7 handcrafted metrics (`HANDCRAFTED`); 0 = identical distributions."""
    r = _gene_summaries(real) | _cell_summaries(real)
    s = _gene_summaries(sim) | _cell_summaries(sim)
    out = {f"ks_{k}": float(ks_2samp(r[k], s[k]).statistic) for k in r}
    out["mean_var_trend_mae"] = _mean_var_trend_mae(r, s)
    # The real data's most expressed genes, used for both, so the same gene pairs are compared.
    top = np.argsort(-np.asarray(sp.csr_matrix(real).mean(0)).ravel())[:n_corr_genes]
    out["ks_gene_corr"] = float(
        ks_2samp(
            _gene_correlations(real, top, n_corr_cells, rng),
            _gene_correlations(sim, top, n_corr_cells, rng),
        ).statistic
    )
    return out


# Classifier two-sample test (c2st).


def c2st(
    real: sp.spmatrix,
    sim: sp.spmatrix,
    rng: np.random.Generator,
    n_cells: int = 2000,
    n_pcs: int = 30,
    n_folds: int = 5,
    C: float = 0.1,
) -> dict[str, float]:
    """Logistic classifier separating real from simulated cells, scored out of fold.

    Features per cell: 30 PCs of raw log1p counts (not depth-normalized: library size and
    sparsity are part of what must match), plus log library size and zero fraction.

    Returns `c2st_auc` (0.5 = indistinguishable, 1.0 = perfectly separable), `c2st_gain`
    (information gain over chance in nats, max ln 2 ≈ 0.693; ≈ JS divergence for balanced
    classes) and `c2st_train_auc`.
    """
    r = sp.csr_matrix(real)[rng.choice(real.shape[0], min(n_cells, real.shape[0]), replace=False)].toarray()
    s = sp.csr_matrix(sim)[rng.choice(sim.shape[0], min(n_cells, sim.shape[0]), replace=False)].toarray()
    seed = int(rng.integers(2**31))
    counts = np.vstack([r, s])
    pcs = PCA(n_components=n_pcs, random_state=seed).fit_transform(np.log1p(counts))
    X = np.hstack([pcs, np.log1p(counts.sum(1, keepdims=True)), (counts == 0).mean(1, keepdims=True)])
    y = np.r_[np.zeros(len(r)), np.ones(len(s))]

    p_test = np.zeros(len(y))
    train_auc = []
    for train, test in StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(X, y):
        # scikit-learn >= 1.10 deprecates C in favour of alpha = 1 / C (same model).
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, alpha=1.0 / C))
        clf.fit(X[train], y[train])
        p_test[test] = clf.predict_proba(X[test])[:, 1]
        train_auc.append(roc_auc_score(y[train], clf.predict_proba(X[train])[:, 1]))
    p = np.clip(p_test, 1e-6, 1 - 1e-6)
    return {
        "c2st_auc": float(roc_auc_score(y, p_test)),
        "c2st_gain": float(np.log(2) + np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        "c2st_train_auc": float(np.mean(train_auc)),
    }


# Wasserstein distances (need gene identity: real and sim must have the same genes in order).


def _w1_columns(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    # Exact 1-D Wasserstein-1 per column for equal sample sizes: mean gap between sorted samples.
    return np.abs(np.sort(x, axis=0) - np.sort(y, axis=0)).mean(0)


def wasserstein(
    real: sp.spmatrix,
    sim: sp.spmatrix,
    rng: np.random.Generator,
    n_cells: int = 2000,
    n_pcs: int = 30,
    n_proj: int = 200,
) -> dict[str, float]:
    """Wasserstein-1 distances on log1p counts; 0 = identical distributions.

    `wass_gene`: per-gene W1 between real and simulated gene j, averaged over genes (sees
    each gene's whole distribution, not only its mean).
    `swd_pca`: sliced W1, averaged over `n_proj` random directions in a PCA space fitted on
    the real cells only, so the basis does not move with the simulation. It sees joint
    structure across genes; it is most sensitive to structure the real cells have and the
    simulation lacks.
    """
    if real.shape[1] != sim.shape[1]:
        raise ValueError("real and sim must have the same genes")
    n = min(n_cells, real.shape[0], sim.shape[0])
    x, y = (
        np.log1p(sp.csr_matrix(m)[rng.choice(m.shape[0], n, replace=False)].toarray())
        for m in (real, sim)
    )
    pca = PCA(n_components=min(n_pcs, n - 1, x.shape[1]), random_state=0).fit(x)
    dirs = rng.normal(size=(pca.n_components_, n_proj))
    dirs /= np.linalg.norm(dirs, axis=0)
    return {
        "wass_gene": float(_w1_columns(x, y).mean()),
        "swd_pca": float(_w1_columns(pca.transform(x) @ dirs, pca.transform(y) @ dirs).mean()),
    }


# Real-vs-real floors and combined score.


def halves(X: sp.spmatrix, seed: int) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Two random halves of the rows (first n // 2 after a seeded permutation, then the rest)."""
    X = sp.csr_matrix(X)
    perm = np.random.default_rng(seed).permutation(X.shape[0])
    half = X.shape[0] // 2
    return X[np.sort(perm[:half])], X[np.sort(perm[half:])]


def _resampled_floor(X, metric, split_seeds, metric_seeds, n_jobs) -> dict[str, float]:
    # metric(a, b, rng) between two random halves of X, averaged over splits and metric seeds.
    def one(split_seed: int) -> list[dict[str, float]]:
        a, b = halves(X, split_seed)
        return [metric(a, b, np.random.default_rng(m)) for m in metric_seeds]

    rows = [r for run in Parallel(n_jobs)(delayed(one)(s) for s in split_seeds) for r in run]
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def compare_floor(
    X: sp.spmatrix, split_seeds: list[int], metric_seeds: list[int], n_jobs: int = 1
) -> dict[str, float]:
    """Handcrafted metrics between two halves of the real cells, averaged over splits and seeds.

    A single split's floor varies by up to ~50% for some metrics; averaging removes that luck.
    """
    return _resampled_floor(X, compare, split_seeds, metric_seeds, n_jobs)


def wasserstein_floor(
    X: sp.spmatrix, split_seeds: list[int], metric_seeds: list[int], n_jobs: int = 1
) -> dict[str, float]:
    """Wasserstein distances between two halves of the real cells (as `compare_floor`)."""
    # Second half as "real" (PCA basis), as in FastIteration.
    return _resampled_floor(X, lambda a, b, rng: wasserstein(b, a, rng), split_seeds, metric_seeds, n_jobs)


def objective_value(
    metrics: dict[str, float], keys: list[str], floor: dict[str, float] | None = None
) -> float:
    """Mean of `metrics[k] / floor[k]` over `keys` (no division for keys absent from `floor`)."""
    scale = floor or {}
    return float(np.mean([metrics[k] / scale.get(k, 1.0) for k in keys]))


def score(
    real: sp.spmatrix,
    sim: sp.spmatrix,
    seed: int,
    floor: dict[str, float],
    c2st_kwargs: dict | None = None,
    wass_floor: dict[str, float] | None = None,
) -> dict[str, float]:
    """All metrics for one simulation, plus combined objectives.

    Always: the handcrafted metrics, their floor-scaled mean `handcrafted`, and c2st. With
    `wass_floor` (from `wasserstein_floor`): also `wass_gene`, `swd_pca`, each divided by its
    floor (`wass_gene_xfloor`, `swd_pca_xfloor`), and their mean `wasserstein`. Any of
    `handcrafted`, `c2st_gain` or `wasserstein` can serve as the optimization objective.
    """
    m = compare(real, sim, np.random.default_rng(seed))
    m |= c2st(real, sim, np.random.default_rng(seed), **(c2st_kwargs or {}))
    m["handcrafted"] = objective_value(m, HANDCRAFTED, floor)
    if wass_floor is not None:
        m |= wasserstein(real, sim, np.random.default_rng(seed))
        m |= {f"{k}_xfloor": m[k] / wass_floor[k] for k in WASSERSTEIN}
        m["wasserstein"] = objective_value(m, WASSERSTEIN, wass_floor)
    return m
