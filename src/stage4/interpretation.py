"""Final-state explanations through real feature-family replacement masks.

SHAP and LIME explain probability, including frozen preprocessing, cross-family
teachers, all members and stacking supplied by the saved-state predictor. Whole
feature families are replaced with real training rows; categories, missingness
and Polymarket presence/quote fields are never independently jittered.
"""
from __future__ import annotations

from typing import Any, Callable, Iterable, Mapping

import numpy as np
import pandas as pd


def feature_families(columns: Iterable[str]) -> dict[str, list[str]]:
    """Fixed semantic partition; PM quote/presence fields stay together."""
    groups: dict[str, list[str]] = {}
    for value in columns:
        name = str(value)
        lower = name.lower()
        if lower.startswith("shap_"):
            raise ValueError("explain source features, not cached teacher SHAP columns")
        if lower.startswith("pm_") or "polymarket" in lower:
            family = "polymarket"
        elif lower.startswith("price_ratio_"):
            family = "relative_price"
        elif any(token in lower for token in ("volume", "turnover", "liquid")):
            family = "liquidity"
        elif any(token in lower for token in ("close", "open", "high", "low", "price")):
            family = "prices"
        elif any(token in lower for token in ("return", "momentum", "rsi", "macd", "sma", "ema", "boll", "atr", "volatil")):
            family = "technical"
        elif any(token in lower for token in ("rate", "inflation", "gdp", "cpi", "macro", "currency", "usd", "oil")):
            family = "macro"
        elif any(token in lower for token in ("index", "imoex", "rtsi", "market")):
            family = "market"
        elif any(token in lower for token in ("hour", "weekday", "month", "calendar", "dayof")):
            family = "calendar"
        else:
            family = "other"
        groups.setdefault(family, []).append(name)
    if not groups:
        raise ValueError("feature schema is empty")
    return groups


def _predict(predict_fn: Callable, rows: pd.DataFrame) -> np.ndarray:
    output = np.asarray(predict_fn(rows), dtype=float).reshape(-1)
    if output.shape != (len(rows),) or not np.isfinite(output).all() or ((output < 0) | (output > 1)).any():
        raise ValueError("saved-state predictor must return one finite p_up per row")
    return output


class FamilyMaskPredictor:
    """Probability game for one observation and training-only donor rows.

    Masks choose complete feature families from the observation (1) or the
    same real donor row (0). Metadata such as observation time stays fixed.
    Expected predictions are averaged over deterministic donors. The all-ones
    mask reproduces the logged observation exactly.
    """

    def __init__(self, predict_fn: Callable, row: pd.DataFrame, background: pd.DataFrame, groups: Mapping[str, list[str]]):
        self.predict_fn = predict_fn
        self.row = row.iloc[[0]].reset_index(drop=True)
        self.background = background.reset_index(drop=True)
        self.groups = dict(groups)
        self.names = list(groups)
        self.cache: dict[tuple[int, ...], float] = {}

    def __call__(self, masks: np.ndarray) -> np.ndarray:
        masks = np.asarray(masks, dtype=float)
        if masks.ndim != 2 or masks.shape[1] != len(self.names) or not np.isin(masks, [0, 1]).all():
            raise ValueError("feature-family masks must be binary with the preserved group schema")
        output = np.empty(len(masks), dtype=float)
        for index, mask in enumerate(masks):
            key = tuple(int(value) for value in mask)
            if key not in self.cache:
                if all(key):
                    value = float(_predict(self.predict_fn, self.row)[0])
                else:
                    counterfactual = pd.concat([self.row] * len(self.background), ignore_index=True)
                    for present, family in zip(key, self.names):
                        if not present:
                            for column in self.groups[family]:
                                counterfactual[column] = self.background[column].to_numpy()
                    donor_weight = self.background.get("sample_weight", self.background.get("weight"))
                    value = float(np.average(_predict(self.predict_fn, counterfactual), weights=donor_weight))
                self.cache[key] = value
            output[index] = self.cache[key]
        return output


def _lime(game: FamilyMaskPredictor, *, samples: int, seed: int) -> dict[str, Any]:
    """LIME in the binary interpretable family space, with held-out fidelity."""
    active = len(game.names)
    rng = np.random.default_rng(seed)
    samples = max(int(samples), 32 * (active + 1))
    masks = rng.integers(0, 2, size=(samples, active)).astype(float)
    masks[0] = 1.0
    masks[1] = 0.0
    # Include every single-family deletion so the weighted design is identifiable.
    for index in range(active):
        masks[2 + index] = 1.0
        masks[2 + index, index] = 0.0
    distance = np.sqrt(np.mean((1.0 - masks) ** 2, axis=1))
    width = 0.75
    weights = np.exp(-(distance**2) / width**2)
    design = np.column_stack([np.ones(samples), masks])
    target = game(masks)
    weighted = design * np.sqrt(weights)[:, None]
    rank = int(np.linalg.matrix_rank(weighted))
    if rank != active + 1:
        raise ValueError("LIME weighted family design is rank deficient")
    beta = np.linalg.lstsq(weighted, target * np.sqrt(weights), rcond=None)[0]
    # Independent deterministic validation masks: fidelity is not the training fit.
    validation = rng.integers(0, 2, size=(max(128, 16 * active), active)).astype(float)
    actual = game(validation)
    estimate = np.column_stack([np.ones(len(validation)), validation]) @ beta
    validation_distance = np.sqrt(np.mean((1.0 - validation) ** 2, axis=1))
    validation_weights = np.exp(-(validation_distance**2) / width**2)
    residual = float(np.sum(validation_weights * (actual - estimate) ** 2))
    total = float(np.sum(validation_weights * (actual - np.average(actual, weights=validation_weights)) ** 2))
    fidelity = 1.0 - residual / total if total > 1e-15 else None
    return {
        "method": "LIME: binary family masks, real background replacement, weighted least squares",
        "feature_names": game.names,
        "intercept": float(beta[0]),
        "coefficients": beta[1:].tolist(),
        "model_prediction": float(game(np.ones((1, active)))[0]),
        "surrogate_prediction": float(beta.sum()),
        "fidelity_weighted_r2": fidelity,
        "fidelity_status": "undefined_constant_output" if fidelity is None else ("adequate" if fidelity >= 0.8 else "low"),
        "fidelity_weighted_rmse": float(np.sqrt(np.average((actual - estimate) ** 2, weights=validation_weights))),
        "weighted_design_rank": rank,
        "n_samples": samples,
        "n_validation_masks": len(validation),
        "kernel_width": width,
        "distance": "RMS family-mask distance from all-present observation",
        "seed": seed,
    }


def explain_saved_state(
    predict_fn: Callable,
    training_background: pd.DataFrame,
    rows: pd.DataFrame,
    feature_names: Iterable[str],
    *,
    row_ids: Iterable[str] | None = None,
    family: str,
    model_version: str,
    snapshot_id: str,
    feature_groups: Mapping[str, list[str]] | None = None,
    shap_max_evals: int = 128,
    lime_samples: int = 256,
    seed: int = 42,
    background_limit: int = 8,
) -> dict[str, Any]:
    """Explain raw rows from exactly one saved snapshot, never teacher outputs."""
    import shap

    if not isinstance(training_background, pd.DataFrame) or not isinstance(rows, pd.DataFrame):
        raise TypeError("raw training background and scored rows must be DataFrames")
    names = [str(value) for value in feature_names]
    if not len(rows) or not len(training_background) or not set(names).issubset(rows) or not set(names).issubset(training_background):
        raise ValueError("raw background/rows must contain the complete source feature schema")
    groups = dict(feature_groups or feature_families(names))
    flat = [name for columns in groups.values() for name in columns]
    if len(flat) != len(set(flat)) or set(flat) != set(names):
        raise ValueError("feature groups must partition the source feature schema exactly")
    rng = np.random.default_rng(seed)
    donor_indices = np.sort(rng.choice(len(training_background), size=min(background_limit, len(training_background)), replace=False))
    background = training_background.iloc[donor_indices].reset_index(drop=True)
    donor_weight = background.get("sample_weight", background.get("weight"))
    if donor_weight is not None:
        numeric_weight = pd.to_numeric(donor_weight, errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(numeric_weight).all() or (numeric_weight <= 0).any():
            raise ValueError("training background weights must be positive finite")
    if row_ids is None:
        ids = rows["row_id"].astype(str).tolist() if "row_id" in rows else [str(index) for index in range(len(rows))]
    else:
        ids = [str(value) for value in row_ids]
    if len(ids) != len(rows) or len(set(ids)) != len(ids):
        raise ValueError("unique row_ids must match rows")
    predictions = _predict(predict_fn, rows)
    shap_values, bases, local_lime, query_counts = [], [], [], []
    n_active = len(groups)
    evals = max(2 * n_active + 1, int(shap_max_evals))
    for index in range(len(rows)):
        game = FamilyMaskPredictor(predict_fn, rows.iloc[[index]], background, groups)
        explainer = shap.Explainer(game, np.zeros((1, n_active)), algorithm="permutation", seed=seed + index)
        explained = explainer(np.ones((1, n_active)), max_evals=evals)
        values = np.asarray(explained.values, dtype=float).reshape(-1)
        base = float(np.asarray(explained.base_values).reshape(-1)[0])
        shap_values.append(values.tolist())
        bases.append(base)
        local_lime.append(_lime(game, samples=lime_samples, seed=seed + index))
        query_counts.append({"unique_family_masks": len(game.cache), "max_replayed_rows": len(game.cache) * len(background)})
    phi = np.asarray(shap_values)
    reconstructed = np.asarray(bases) + phi.sum(axis=1)
    return {
        "schema": {"source_feature_names": names, "feature_groups": groups, "n_active_groups": n_active},
        "snapshot": {"snapshot_id": snapshot_id, "model_version": model_version, "family": family, "background_source": "training_only", "background_rows": len(background), "seed": seed},
        "row_ids": ids,
        "model_predictions": predictions.tolist(),
        "shap": {
            "method": "SHAP permutation over real feature-family replacement masks",
            "feature_names": list(groups),
            "values": shap_values,
            "base_values": bases,
            "model_prediction": predictions.tolist(),
            "reconstructed_prediction": reconstructed.tolist(),
            "additivity_mae": float(np.mean(np.abs(reconstructed - predictions))),
            "max_evals": evals,
            "n_active_groups": n_active,
        },
        "lime": local_lime,
        "query_budget": query_counts,
        "limitations": ["Grouped contributions are associations, not causal effects.", "Real donor family replacements preserve within-family states but may create unusual cross-family combinations.", "Local surrogate fidelity is measured on separate masks and may be low for nonlinear decisions."],
    }


def compare_families(predictions: Mapping[str, pd.DataFrame], *, horizon: str, group_columns: Iterable[str] = ("group", "split", "period", "ticker")) -> dict[str, Any]:
    """Compare two final families on one exact saved prediction cohort."""
    from .metrics import evaluate

    if set(predictions) != {"candidate", "second_family"}:
        raise ValueError("predictions must contain candidate and second_family")
    candidate, second = predictions["candidate"], predictions["second_family"]
    paired = evaluate(candidate, second, horizon=horizon, n_bootstrap=0)
    groups: dict[str, Any] = {}
    for column in group_columns:
        if column not in candidate:
            continue
        groups[column] = {}
        for value, left in candidate.groupby(column, dropna=False, sort=True):
            right = second.set_index("row_id").loc[left["row_id"]].reset_index()
            groups[column][str(value)] = evaluate(left, right, horizon=horizon, n_bootstrap=0)
    return {"horizon": horizon, "same_rows": True, "candidate": evaluate(candidate, horizon=horizon, n_bootstrap=0), "second_family": evaluate(second, horizon=horizon, n_bootstrap=0), "paired": paired["comparison"], "groups": groups}
