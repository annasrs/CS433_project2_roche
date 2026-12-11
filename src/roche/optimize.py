import logging
import time
from collections.abc import Mapping, Sequence

import numpy as np
import optuna
import pandas as pd
import scipy.sparse as sp

from . import metrics, sergio
from .grn import GRN
from .sergio import SEARCH_SPACE, Dim, SimParams, TechnicalNoise

logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Objectives: metric keys from `metrics.score`, all "lower is better".
OBJECTIVES: tuple[str, ...] = ("c2st_gain", "wasserstein", "handcrafted")
SAMPLERS: tuple[str, ...] = ("tpe", "random")


def make_evaluate(
    grn: GRN,
    real: sp.spmatrix,
    genes: list[str],
    gene_means: Mapping[str, float],
    library: TechnicalNoise,
    floor: dict[str, float],
    wass_floor: dict[str, float],
    sim_seeds: Sequence[int],
    hidden_drivers: bool = False,
):
    """Return `evaluate(params) -> metrics`: simulate per seed, score vs `real`, average.

    `real` holds raw counts of the cells to compare against (the fit half during BO, the
    held-out half for the final evaluation), with columns in the order of `genes`.
    """
    real = sp.csr_matrix(real, dtype=np.float64)

    def evaluate(params: SimParams) -> dict[str, float]:
        rows = []
        for s in sim_seeds:
            sim = sergio.simulate_with_params(
                grn, params, n_cells=real.shape[0], library=library, gene_means=gene_means,
                genes=genes, hidden_drivers=hidden_drivers, seed=s,
            )
            S = sp.csr_matrix(np.asarray(sim.X, dtype=np.float64))
            rows.append(metrics.score(real, S, s, floor, wass_floor=wass_floor))
        out = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        out |= {f"{k}_sd": float(np.std([r[k] for r in rows])) for k in OBJECTIVES}
        return out

    return evaluate


def _suggest(trial: optuna.Trial, name: str, d: Dim) -> float:
    if d.integer:
        return trial.suggest_int(name, int(d.low), int(d.high))
    return trial.suggest_float(name, d.low, d.high, log=d.log)


def run_bo(
    evaluate,
    objective: str,
    n_trials: int,
    seed: int,
    space: Mapping[str, Dim] = SEARCH_SPACE,
    start: SimParams = SimParams(),
    n_startup_trials: int = 10,
    sampler: str = "tpe",
) -> pd.DataFrame:
    """Run one optimization; return one row per trial (parameters, objective, metrics).

    `sampler="tpe"` is Bayesian optimization; `sampler="random"` draws every trial uniformly
    from `space` (log-uniform for log dimensions), the baseline BO has to beat on the same budget.

    Trial 0 is `start`. The next `n_startup_trials` are random (TPE needs some points before
    it can model which regions are good); after that TPE proposes points where good trials
    were more likely than bad ones. A trial whose simulation fails or scores NaN is recorded
    as failed and ignored by TPE.
    """
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    if sampler == "tpe":
        opt_sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=n_startup_trials)
    elif sampler == "random":  # baseline: same budget and start, no model of the objective
        opt_sampler = optuna.samplers.RandomSampler(seed=seed)
    else:
        raise ValueError(f"sampler must be one of {SAMPLERS}")
    study = optuna.create_study(direction="minimize", sampler=opt_sampler)
    study.enqueue_trial({k: getattr(start, k) for k in space})

    def objective_fn(trial: optuna.Trial) -> float:
        params = start.updated(**{k: _suggest(trial, k, d) for k, d in space.items()})
        t = time.time()
        try:
            m = evaluate(params)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # sergio_rs panics subclass BaseException, not Exception
            if trial.number == 0:  # the start point must work, else every failure is a bug
                raise RuntimeError("start trial failed; not a parameter problem") from exc
            logger.warning("Trial %d failed: %s", trial.number, exc)
            return float("nan")
        for k, v in m.items():
            trial.set_user_attr(k, v)
        trial.set_user_attr("seconds", time.time() - t)
        value = m[objective]
        logger.info("trial %3d  %s=%.4f  best=%.4f", trial.number, objective, value,
                    min([value] + [x.value for x in study.trials if x.value is not None and np.isfinite(x.value)]))
        return value

    study.optimize(objective_fn, n_trials=n_trials)
    n_failed = sum(t.state.name != "COMPLETE" for t in study.trials)
    if n_failed > 0.2 * n_trials:
        raise RuntimeError(f"{n_failed}/{n_trials} trials failed; check the logs")
    rows = [
        {"trial": t.number, "state": t.state.name, "objective": t.value, **t.params, **t.user_attrs}
        for t in study.trials
    ]
    df = pd.DataFrame(rows)
    df["best_so_far"] = df["objective"].where(df["state"] == "COMPLETE").cummin()
    return df


def best_params(trials: pd.DataFrame, space: Mapping[str, Dim] = SEARCH_SPACE,
                start: SimParams = SimParams()) -> SimParams:
    """Parameters of the best completed trial (lowest fit-half objective)."""
    ok = trials[trials["state"] == "COMPLETE"]
    best = ok.loc[ok["objective"].idxmin()]
    return start.updated(**{k: best[k] for k in space})
