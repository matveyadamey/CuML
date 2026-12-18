"""Optuna search helpers for Stage4.

This module deliberately keeps model/data orchestration outside of Optuna.  The
objective supplied by the runner must execute a complete chronological trial
and return pooled scored OOF ROC-AUC only.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping


class SearchError(RuntimeError):
    """Raised when a search violates the Stage4 search contract."""


@dataclass(frozen=True)
class SearchResult:
    study_name: str
    best_value: float | None
    best_params: dict[str, Any]
    trials: int
    storage: str


def _optuna() -> Any:
    try:
        import optuna
    except ImportError as exc:  # pragma: no cover - exercised on unprovisioned hosts
        raise SearchError("Optuna is required for --mode hpo; install requirements.txt") from exc
    return optuna


def suggest_params(trial: Any, *, family: str, temporal_smooth: bool) -> dict[str, Any]:
    """The v2 individual-member space; cadence/features never searchable."""
    if family not in {"lr", "cb"}:
        raise SearchError(f"unsupported family: {family!r}")
    params = {
        "lambda": trial.suggest_float("lambda", 1e-3, 1e2, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 1e2, log=True) if temporal_smooth else 0.,
    }
    if family == "lr":
        params.update(alpha=trial.suggest_float("alpha", 1e-6, 1e-1, log=True),
            rho=trial.suggest_float("rho", 0., 1.),
            eta_start=trial.suggest_float("eta_start", 1e-3, 1., log=True),
            eta_online=trial.suggest_float("eta_online", 1e-4, 1., log=True),
            update_steps=trial.suggest_categorical("update_steps", [10, 30, 60]))
    else:
        params.update(depth=trial.suggest_categorical("depth", [3, 4, 6, 8]),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1., 100., log=True),
            pretrain_trees=trial.suggest_categorical("pretrain_trees", [50, 100, 200, 400]),
            update_trees=trial.suggest_categorical("update_trees", [1, 3, 5, 10, 20]),
            eta_start=trial.suggest_float("eta_start", .005, .2, log=True),
            eta_online=trial.suggest_float("eta_online", .001, .1, log=True))
    return params


def suggest_meta_params(trial: Any) -> dict[str, Any]:
    return {"degree": trial.suggest_categorical("degree", [1, 2, 3]),
            "C": trial.suggest_float("C", 1e-4, 1e4, log=True),
            "rho": trial.suggest_float("rho", 0., 1.)}


def _storage_url(path: Path) -> str:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Optuna accepts a forward-slash SQLite URL on Windows as well.
    return f"sqlite:///{path.as_posix()}"


def remaining_trials(total_budget: int, recorded_trials: int) -> int:
    if total_budget <= 0 or recorded_trials < 0:
        raise SearchError("invalid trial budget")
    return max(0, total_budget - recorded_trials)


def run_search(
    objective: Callable[[Any], float],
    *,
    storage_path: str | Path,
    study_name: str,
    n_trials: int,
    seed: int = 42,
) -> SearchResult:
    """Run/resume a sequential, seeded SQLite Optuna study.

    The caller owns authorization, P0/data gates, and budget decisions.  Any
    objective failure propagates instead of being represented as a successful
    trial or a fabricated score.
    """
    if n_trials <= 0:
        raise SearchError("n_trials must be positive")
    if not study_name or "/" in study_name:
        raise SearchError("study_name must be a non-empty SQLite-safe name")
    optuna = _optuna()
    storage = _storage_url(Path(storage_path))
    study = optuna.create_study(study_name=study_name, storage=storage,
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed,n_startup_trials=2),
        load_if_exists=True)
    # This runner owns one sequential writer per study. A RUNNING record here
    # belongs to an interrupted prior invocation, never a successful trial.
    for interrupted in study.get_trials(states=[optuna.trial.TrialState.RUNNING]):
        study.tell(interrupted.number,state=optuna.trial.TrialState.FAIL)
    # History-conditioned TPE with deterministic per-trial substreams. The
    # stream is derived from seed42 and durable trial number on BOTH fresh and
    # resumed runs; no executable pickle or private sampler state is loaded.
    for _ in range(remaining_trials(n_trials,len(study.trials))):
        number=len(study.trials)
        study=optuna.create_study(study_name=study_name,storage=storage,direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=seed+number,n_startup_trials=2),load_if_exists=True)
        trial=study.ask()
        try:
            value=pooled_roc_auc(objective(trial))
        except BaseException:
            study.tell(trial,state=optuna.trial.TrialState.FAIL)
            write_trials_csv(study,Path(storage_path).with_name("trials.csv"))
            raise
        study.tell(trial,value)
    write_trials_csv(study, Path(storage_path).with_name("trials.csv"))
    finite = [t for t in study.trials if t.value is not None and math.isfinite(float(t.value)) and t.state.name == "COMPLETE"]
    if not finite:
        raise SearchError("study has no successful finite ROC-AUC trial; no winner/defaults may be published")
    best = max(finite, key=lambda t: (float(t.value), -t.number))
    return SearchResult(study_name, float(best.value), dict(best.params), len(study.trials), storage)


def write_trials_csv(study: Any, path: str | Path) -> Path:
    """Write an auditable, JSON-safe trial table without changing study state."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for trial in study.trials:
        rows.append(
            {
                "number": trial.number,
                "state": trial.state.name,
                "value": trial.value,
                "params": json.dumps(trial.params, sort_keys=True, separators=(",", ":")),
                "user_attrs": json.dumps(trial.user_attrs, sort_keys=True, separators=(",", ":")),
                "datetime_start": trial.datetime_start.isoformat() if trial.datetime_start else None,
                "datetime_complete": trial.datetime_complete.isoformat() if trial.datetime_complete else None,
            }
        )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["number", "state", "value", "params", "user_attrs", "datetime_start", "datetime_complete"])
        writer.writeheader()
        writer.writerows(rows)
    return path


def pooled_roc_auc(value: Any) -> float:
    """Validate the single metric allowed as HPO objective."""
    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise SearchError(f"objective did not return a numeric ROC-AUC: {value!r}") from exc
    if not 0.0 <= score <= 1.0:
        raise SearchError(f"pooled ROC-AUC must be in [0, 1], got {score}")
    return score
