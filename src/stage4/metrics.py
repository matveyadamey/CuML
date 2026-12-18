"""Stage4 evaluation on immutable prediction artifacts.

The public :func:`evaluate` function deliberately consumes saved predictions,
not model objects.  It therefore cannot accidentally recalculate an old score
with a later model state. Ensemble selection uses mean quarterly ROC-AUC;
pooled scores describe the entire period.
"""
from __future__ import annotations

import hashlib
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ..metrics import compute_metrics as _stage3_compute_metrics
from ..profit import evaluate_profit as _stage3_evaluate_profit
from ..data import normalize_datetimes, normalize_timestamp


_REQUIRED_COLUMNS = {
    "row_id",
    "ticker",
    "begin",
    "observation_time",
    "target_known_at",
    "target",
    "entry_price",
    "exit_price",
    "eligible",
}
_SCENARIOS = (0, 5, 10)
_DEFAULT_POLICY: dict[str, Any] = {
    "threshold": 0.6,
    "max_shares": 100.0,
    "max_notional": None,
    "sizing": "confidence",
    "allow_short": True,
}


def _none_metrics() -> dict[str, Any]:
    return {
        "roc_auc": None,
        "average_precision": None,
        "accuracy": None,
        "f1": None,
        "precision": None,
        "recall": None,
        "weighted_roc_auc": None,
        "reliability": [],
        "weight_sum": 0.0,
        "brier": None,
        "log_loss": None,
        "ece": None,
        "confusion": {"tn": 0, "fp": 0, "fn": 0, "tp": 0},
        "n_positive": 0,
        "n_negative": 0,
    }


def _probability_column(frame: pd.DataFrame) -> str:
    if "p_final" in frame.columns:
        return "p_final"
    if "p_up" in frame.columns:
        return "p_up"
    raise ValueError("prediction artifact requires p_final or p_up probabilities")


def _parse_eligible(values: pd.Series) -> pd.Series:
    if values.isna().any():
        raise ValueError("eligible contains missing values")
    if pd.api.types.is_bool_dtype(values):
        return values.astype(bool)
    parsed = values.map({True: True, False: False, "True": True, "False": False})
    if parsed.isna().any():
        raise ValueError("eligible must contain booleans")
    return parsed.astype(bool)


def _validate(frame: pd.DataFrame, horizon: str, cutoff=None) -> tuple[pd.DataFrame, str]:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("predictions must be a pandas DataFrame")
    missing = _REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"missing prediction columns: {sorted(missing)}")
    if frame["row_id"].isna().any() or frame["row_id"].duplicated().any():
        raise ValueError("row_id must be present and unique")
    p_col = _probability_column(frame)
    p = pd.to_numeric(frame[p_col], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("probabilities must be finite and in [0, 1]")
    eligible = _parse_eligible(frame["eligible"])
    known = normalize_datetimes(frame["target_known_at"])
    if (eligible & known.isna()).any():
        raise ValueError("eligible labels require a valid target_known_at")
    status_column = next((name for name in ("target_status", f"target_status_{horizon}") if name in frame), None)
    if status_column is not None:
        status = frame[status_column].astype("string")
        if status.isna().any() or not status.isin(["OK", "MISSING", "UNAVAILABLE"]).all():
            raise ValueError("target_status must distinguish OK, MISSING and UNAVAILABLE")
        if (eligible & ~status.eq("OK")).any():
            raise ValueError("only OK labels may be eligible")
    else:
        status = pd.Series("OK", index=frame.index, dtype="string")
        status.loc[~eligible & known.isna()] = "UNKNOWN"
    pending = status.eq("UNAVAILABLE")
    if cutoff is not None:
        pending |= ~status.eq("MISSING") & known.notna() & known.ge(normalize_timestamp(cutoff))
    eligible = eligible & ~pending
    y = pd.to_numeric(frame["target"], errors="coerce")
    eligible_y = y[eligible]
    if eligible_y.isna().any() or not eligible_y.isin([0, 1]).all():
        raise ValueError("eligible targets must be finite binary values")
    if "horizon" in frame.columns:
        values = frame["horizon"].dropna().astype(str).unique()
        if len(values) and (len(values) != 1 or values[0] != str(horizon)):
            raise ValueError("prediction horizon does not match evaluate horizon")
    result = frame.copy()
    result["_eligible"] = eligible.to_numpy()
    result["_pending"] = pending.to_numpy()
    result["_label_state"] = status.to_numpy()
    result["_p_eval"] = p
    result["_target_eval"] = y.to_numpy(dtype=float)
    weight_column = "sample_weight" if "sample_weight" in frame else ("weight" if "weight" in frame else None)
    weights = pd.to_numeric(frame[weight_column], errors="coerce").to_numpy(dtype=float) if weight_column else np.ones(len(frame))
    scored_weights = weights[eligible.to_numpy(dtype=bool)]
    if not np.isfinite(scored_weights).all() or (scored_weights <= 0).any():
        raise ValueError("scored sample weights must be positive finite values")
    result["_weight_eval"] = weights
    return result, p_col


def _mature_score(frame: pd.DataFrame, cutoff) -> tuple[pd.DataFrame, int]:
    end = normalize_timestamp(cutoff)
    observed = normalize_datetimes(frame["observation_time"])
    known = normalize_datetimes(frame["target_known_at"])
    if observed.isna().any() or observed.ge(end).any():
        raise ValueError("scored observations must be strictly before cutoff")
    pending = frame["_pending"] | (frame["_eligible"] & known.notna() & known.ge(end))
    result = frame.copy()
    result["_eligible"] &= ~pending
    return result, int(pending.sum())


def _classification(y: np.ndarray, p: np.ndarray, n_bins: int, weights: np.ndarray | None = None) -> dict[str, Any]:
    if not len(y):
        return _none_metrics()
    positive = int(np.sum(y == 1))
    negative = int(np.sum(y == 0))
    pred = (p >= 0.5).astype(int)
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    tp = int(np.sum((y == 1) & (pred == 1)))
    both = positive > 0 and negative > 0
    weights = np.ones(len(y)) if weights is None else weights
    weight_sum = float(weights.sum())
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    reliability = []
    for index in range(n_bins):
        mask = bins == index
        if mask.any():
            local_weights = weights[mask]
            reliability.append({
                "lower": index / n_bins, "upper": (index + 1) / n_bins,
                "n_rows": int(mask.sum()), "weight_sum": float(local_weights.sum()),
                "mean_probability": float(np.average(p[mask], weights=local_weights)),
                "positive_fraction": float(np.average(y[mask], weights=local_weights)),
            })
    # Reuse the established uniform-weight implementation where it is equivalent.
    shared = _stage3_compute_metrics(y, p, n_bins=n_bins)
    clipped = np.clip(p, 1e-15, 1 - 1e-15)
    weighted_tp = float(weights[(y == 1) & (pred == 1)].sum())
    weighted_fp = float(weights[(y == 0) & (pred == 1)].sum())
    weighted_fn = float(weights[(y == 1) & (pred == 0)].sum())
    return {
        "roc_auc": shared["roc_auc"],
        "weighted_roc_auc": float(roc_auc_score(y, p, sample_weight=weights)) if both else None,
        "average_precision": float(average_precision_score(y, p)) if both else None,
        "accuracy": shared["accuracy"],
        "f1": 2 * tp / (2 * tp + fp + fn) if both and (2 * tp + fp + fn) else None,
        "precision": tp / (tp + fp) if both and (tp + fp) else None,
        "recall": tp / (tp + fn) if both and (tp + fn) else None,
        "brier": shared["brier"],
        "log_loss": shared["log_loss"],
        "ece": shared["ece"],
        "weighted_diagnostics": {
            "average_precision": float(average_precision_score(y, p, sample_weight=weights)) if both else None,
            "accuracy": float(np.average(pred == y, weights=weights)),
            "f1": 2 * weighted_tp / (2 * weighted_tp + weighted_fp + weighted_fn) if both and (2 * weighted_tp + weighted_fp + weighted_fn) else None,
            "precision": weighted_tp / (weighted_tp + weighted_fp) if both and (weighted_tp + weighted_fp) else None,
            "recall": weighted_tp / (weighted_tp + weighted_fn) if both and (weighted_tp + weighted_fn) else None,
            "brier": float(np.average((p - y) ** 2, weights=weights)),
            "log_loss": float(np.average(-y * np.log(clipped) - (1 - y) * np.log(1 - clipped), weights=weights)),
            "ece": float(sum(row["weight_sum"] * abs(row["positive_fraction"] - row["mean_probability"]) for row in reliability) / weight_sum),
        },
        "reliability": reliability,
        "weight_sum": weight_sum,
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "n_positive": positive,
        "n_negative": negative,
    }


def _economics(frame: pd.DataFrame, policy: Mapping[str, Any]) -> dict[str, Any]:
    """Run each exact Stage3 CuML policy scenario through ``src.profit``."""
    rows = frame.loc[frame["_eligible"]].copy()
    n_rows = int(len(rows))
    out: dict[str, Any] = {}
    if not rows.empty:
        rows["p_up"] = rows["_p_eval"]
        rows["eligible"] = True
    for bps in _SCENARIOS:
        scenario = f"{bps}+{bps}bps"
        if rows.empty:
            trades = rows
            summary = {
                "n_signals": 0,
                "n_trades": 0,
                "cem": None,
                "profit_per_entry_notional": None,
                "profit_per_turnover": None,
                "cumulative_profit": 0.0,
                "mean_profit_per_signal": None,
                "win_rate": None,
                "enough_trades": False,
            }
        else:
            trades, summary = _stage3_evaluate_profit(
                rows,
                policy={
                    **dict(policy),
                    "commission_bps": bps,
                    "slippage_bps": bps,
                },
            )
        n_signals = int(summary["n_signals"])
        traded = trades.loc[trades["traded"]] if not trades.empty else trades
        out[scenario] = {
            **summary,
            "n_signals": n_signals,
            "n_trades": int(summary["n_trades"]),
            "coverage": float(n_signals / n_rows) if n_rows else None,
            "trade_coverage": float(summary["n_trades"] / n_rows) if n_rows else None,
            "gross_profit": float(traded["gross_profit"].sum()) if not traded.empty else 0.0,
            "cost": float(traded["cost"].sum()) if not traded.empty else 0.0,
            "turnover": float(traded["turnover"].sum()) if not traded.empty else 0.0,
            "entry_notional": float((traded["quantity"].abs() * traded["entry_price"]).sum()) if not traded.empty else 0.0,
            "policy": dict(policy),
            "commission_bps": bps,
            "slippage_bps": bps,
        }
    return out


def _block_uncertainty(frame: pd.DataFrame, *, block_col: str | None, n_bootstrap: int, seed: int) -> dict[str, Any]:
    scored = frame.loc[frame["_eligible"]]
    if n_bootstrap <= 0 or scored.empty:
        return {"method": "temporal_block_bootstrap", "n_bootstrap": 0, "ci95": None, "n_success": 0}
    if block_col is not None:
        if block_col not in scored.columns:
            raise ValueError(f"uncertainty block column not found: {block_col}")
        blocks = scored[block_col].astype(str).to_numpy()
    else:
        blocks = pd.to_datetime(scored["observation_time"], errors="coerce", utc=True).dt.strftime("%Y-%m").fillna("unknown").to_numpy()
    y = scored["_target_eval"].to_numpy(dtype=float)
    p = scored["_p_eval"].to_numpy(dtype=float)
    unique = np.unique(blocks)
    if len(unique) < 2:
        return {
            "method": "temporal_block_bootstrap", "block_column": block_col or "observation_month",
            "n_blocks": int(len(unique)), "n_bootstrap": int(n_bootstrap), "n_success": 0,
            "ci95": None, "reason": "fewer_than_two_temporal_blocks",
        }
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(int(n_bootstrap)):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        mask = np.concatenate([np.flatnonzero(blocks == block) for block in chosen])
        if len(np.unique(y[mask])) == 2:
            samples.append(float(roc_auc_score(y[mask], p[mask])))
    ci = [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))] if samples else None
    return {
        "method": "temporal_block_bootstrap",
        "block_column": block_col or "observation_month",
        "n_blocks": int(len(unique)),
        "n_bootstrap": int(n_bootstrap),
        "n_success": int(len(samples)),
        "ci95": ci,
    }


def _paired_block_uncertainty(
    candidate: pd.DataFrame,
    baseline: pd.DataFrame,
    *,
    block_col: str | None,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """Paired temporal blocks keep candidate and baseline rows coupled."""
    cand = candidate.loc[candidate["_eligible"]]
    base = baseline.loc[baseline["_eligible"]]
    if block_col is not None:
        if block_col not in cand.columns:
            raise ValueError(f"uncertainty block column not found: {block_col}")
        blocks = cand[block_col].astype(str).to_numpy()
    else:
        blocks = pd.to_datetime(cand["observation_time"], errors="coerce", utc=True).dt.strftime("%Y-%m").fillna("unknown").to_numpy()
    y = cand["_target_eval"].to_numpy(dtype=float)
    p_c = cand["_p_eval"].to_numpy(dtype=float)
    p_b = base["_p_eval"].to_numpy(dtype=float)
    unique = np.unique(blocks)
    per_block: dict[str, Any] = {}
    for block in unique:
        mask = blocks == block
        if len(np.unique(y[mask])) == 2:
            auc_c = float(roc_auc_score(y[mask], p_c[mask]))
            auc_b = float(roc_auc_score(y[mask], p_b[mask]))
            per_block[str(block)] = {
                "candidate_roc_auc": auc_c,
                "baseline_roc_auc": auc_b,
                "absolute_delta_roc_auc": auc_c - auc_b,
                "n_rows": int(mask.sum()),
            }
        else:
            per_block[str(block)] = {
                "candidate_roc_auc": None,
                "baseline_roc_auc": None,
                "absolute_delta_roc_auc": None,
                "n_rows": int(mask.sum()),
            }
    if n_bootstrap <= 0 or len(unique) < 2:
        return {
            "method": "paired_temporal_block_bootstrap",
            "block_column": block_col or "observation_month",
            "n_bootstrap": 0,
            "n_success": 0,
            "ci95_absolute_delta_roc_auc": None,
            "by_block": per_block,
        }
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(int(n_bootstrap)):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        mask = np.concatenate([np.flatnonzero(blocks == block) for block in chosen])
        if len(np.unique(y[mask])) == 2:
            samples.append(float(roc_auc_score(y[mask], p_c[mask]) - roc_auc_score(y[mask], p_b[mask])))
    ci = [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))] if samples else None
    return {
        "method": "paired_temporal_block_bootstrap",
        "block_column": block_col or "observation_month",
        "n_blocks": int(len(unique)),
        "n_bootstrap": int(n_bootstrap),
        "n_success": int(len(samples)),
        "ci95_absolute_delta_roc_auc": ci,
        "by_block": per_block,
    }


def _cohort_hash(row_ids: pd.Series) -> str:
    payload = "\n".join(sorted(str(value) for value in row_ids)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _slice_column(frame: pd.DataFrame, name: str) -> pd.Series | None:
    if name == "month":
        return pd.to_datetime(frame["observation_time"], errors="coerce", utc=True).dt.strftime("%Y-%m")
    if name == "year":
        return pd.to_datetime(frame["observation_time"], errors="coerce", utc=True).dt.strftime("%Y")
    if name == "confidence":
        confidence = np.maximum(frame["_p_eval"], 1 - frame["_p_eval"])
        return pd.cut(confidence, bins=[0.499999999, 0.6, 0.7, 0.8, 0.9, 1.0], include_lowest=True).astype(str)
    options = {
        "period": ("period", "split", "fold"),
        "liquidity": ("liquidity", "liquidity_bucket"),
        "shock": ("shock", "shock_bucket"),
        "ticker": ("ticker",),
        "fold": ("fold",),
    }
    for col in options.get(name, (name,)):
        if col in frame.columns:
            return frame[col].astype(str)
    return None


def _slices(frame: pd.DataFrame, n_bins: int, policy: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in ("ticker", "month", "year", "period", "fold", "update_block", "liquidity", "shock", "confidence"):
        values = _slice_column(frame, name)
        if values is None:
            continue
        groups: dict[str, Any] = {}
        for value, group in frame.assign(_slice=values).groupby("_slice", sort=True, dropna=False):
            scored = group.loc[group["_eligible"]]
            y = scored["_target_eval"].to_numpy(dtype=float)
            p = scored["_p_eval"].to_numpy(dtype=float)
            groups[str(value)] = {
                "n_rows": int(len(scored)),
                "classification": _classification(y, p, n_bins, scored["_weight_eval"].to_numpy(dtype=float)),
                "economics": _economics(group, policy),
            }
        result[name] = groups
    return result


def _side_summary(frame: pd.DataFrame, n_bins: int, policy: Mapping[str, Any], *, block_col: str | None, n_bootstrap: int, seed: int) -> dict[str, Any]:
    scored = frame.loc[frame["_eligible"]]
    y = scored["_target_eval"].to_numpy(dtype=float)
    p = scored["_p_eval"].to_numpy(dtype=float)
    classification = _classification(y, p, n_bins, scored["_weight_eval"].to_numpy(dtype=float))
    economics = _economics(frame, policy)
    result: dict[str, Any] = {
        **classification,
        "classification": classification,
        "economics": economics,
        "n_rows": int(len(scored)),
        "error_diagnosis": {
            "false_positive": classification["confusion"]["fp"],
            "false_negative": classification["confusion"]["fn"],
            "high_confidence_error": int(np.sum((((p >= 0.9) & (y == 0)) | ((p <= 0.1) & (y == 1))))) if len(y) else 0,
        },
        "uncertainty": _block_uncertainty(frame, block_col=block_col, n_bootstrap=n_bootstrap, seed=seed),
    }
    return result


def evaluate(
    predictions: pd.DataFrame,
    baseline: pd.DataFrame | None = None,
    *,
    horizon: str,
    cutoff: str | pd.Timestamp | None = None,
    policy: Mapping[str, Any] | None = None,
    n_bins: int = 10,
    block_col: str | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate one saved Stage4 prediction artifact.

    ``predictions`` must retain the exact scored cohort and prices.  The
    candidate probability is ``p_final`` (``p_up`` is accepted for older
    artifacts).  When ``baseline`` is supplied, row IDs and eligibility must
    match exactly; otherwise no candidate-vs-baseline comparison is produced.
    This function reports pooled ROC-AUC. Economics use the Stage3
    policy and report equal commission/slippage scenarios 0+0, 5+5, 10+10 bps.
    """
    if horizon not in {"1d", "1w"}:
        raise ValueError("horizon must be 1d or 1w")
    if n_bins <= 0 or n_bootstrap < 0:
        raise ValueError("n_bins must be positive and n_bootstrap nonnegative")
    merged_policy = {**_DEFAULT_POLICY, **(dict(policy) if policy else {})}
    frame, _ = _validate(predictions, horizon, cutoff=cutoff)
    n_pending = 0
    if cutoff is not None:
        frame, n_pending = _mature_score(frame, cutoff)
    summary = _side_summary(frame, n_bins, merged_policy, block_col=block_col, n_bootstrap=n_bootstrap, seed=seed)
    output: dict[str, Any] = {
        "horizon": horizon,
        "cohort": {"n_rows": summary["n_rows"], "row_id_sha256": _cohort_hash(frame.loc[frame["_eligible"], "row_id"]),
                   "weight_sum": float(frame.loc[frame["_eligible"], "_weight_eval"].sum())},
        "n_pending": int(frame["_pending"].sum()) if cutoff is None else n_pending,
        "n_missing": int(frame["_label_state"].eq("MISSING").sum()),
        "n_unknown_label_metadata": int(frame["_label_state"].eq("UNKNOWN").sum()),
        "cutoff": None if cutoff is None else str(cutoff),
        "n_rows": summary["n_rows"],
        "coverage": float(summary["n_rows"] / len(frame)) if len(frame) else None,
        "roc_auc": summary["roc_auc"],
        "average_precision": summary["average_precision"],
        "accuracy": summary["accuracy"],
        "f1": summary["f1"],
        "precision": summary["precision"],
        "recall": summary["recall"],
        "brier": summary["brier"],
        "log_loss": summary["log_loss"],
        "ece": summary["ece"],
        "classification": summary["classification"],
        "error_diagnosis": summary["error_diagnosis"],
        "economics": summary["economics"],
        "slices": _slices(frame, n_bins, merged_policy),
        "uncertainty": summary["uncertainty"],
    }
    if baseline is None:
        return output

    base, _ = _validate(baseline, horizon, cutoff=cutoff)
    if cutoff is not None:
        base, _ = _mature_score(base, cutoff)
    candidate_ids = set(frame["row_id"])
    baseline_ids = set(base["row_id"])
    if candidate_ids != baseline_ids:
        raise ValueError("candidate and baseline must use the same cohort row_id set")
    base = base.set_index("row_id").loc[frame["row_id"]].reset_index()
    if not np.array_equal(frame["_eligible"].to_numpy(), base["_eligible"].to_numpy()):
        raise ValueError("candidate and baseline must use the same eligibility mask")
    if not np.array_equal(frame["_weight_eval"].to_numpy(), base["_weight_eval"].to_numpy(), equal_nan=True):
        raise ValueError("candidate and baseline must use the same sample weights")
    if not np.array_equal(frame["_label_state"].to_numpy(), base["_label_state"].to_numpy()):
        raise ValueError("candidate and baseline must use the same label availability states")
    for metadata_col in ("fold", "period", "liquidity_bucket", "shock_bucket", "liquidity", "shock"):
        if (metadata_col in frame) != (metadata_col in base):
            raise ValueError(f"baseline comparison requires matching {metadata_col} metadata")
        if metadata_col in frame and not np.array_equal(frame[metadata_col].astype(str).to_numpy(), base[metadata_col].astype(str).to_numpy()):
            raise ValueError(f"baseline comparison requires matching {metadata_col} metadata")
    for identity_col in ("target", "ticker", "begin", "observation_time", "target_known_at", "entry_price", "exit_price"):
        if identity_col in {"target", "entry_price", "exit_price"}:
            candidate_values = pd.to_numeric(frame[identity_col], errors="coerce").to_numpy(dtype=float)
            baseline_values = pd.to_numeric(base[identity_col], errors="coerce").to_numpy(dtype=float)
            matched = np.array_equal(candidate_values, baseline_values, equal_nan=True)
        elif identity_col in {"begin", "observation_time", "target_known_at"}:
            candidate_values = normalize_datetimes(frame[identity_col]).reset_index(drop=True)
            baseline_values = normalize_datetimes(base[identity_col]).reset_index(drop=True)
            matched = candidate_values.equals(baseline_values)
        else:
            matched = np.array_equal(frame[identity_col].astype(str).to_numpy(), base[identity_col].astype(str).to_numpy())
        if not matched:
            raise ValueError(f"candidate and baseline must match cohort {identity_col}")
    base_summary = _side_summary(base, n_bins, merged_policy, block_col=block_col, n_bootstrap=n_bootstrap, seed=seed)
    by_cost: dict[str, Any] = {}
    for scenario in output["economics"]:
        candidate_cem = output["economics"][scenario]["cem"]
        baseline_cem = base_summary["economics"][scenario]["cem"]
        # Δ is intentionally undefined whenever either side did not trade.
        delta = candidate_cem - baseline_cem if candidate_cem is not None and baseline_cem is not None else None
        by_cost[scenario] = {
            "candidate_cem": candidate_cem,
            "baseline_cem": baseline_cem,
            # "Absolute" means CEM currency units, not an absolute-value transform.
            "absolute_delta_cem": delta,
            "candidate_n_trades": output["economics"][scenario]["n_trades"],
            "baseline_n_trades": base_summary["economics"][scenario]["n_trades"],
        }
    baseline_slices = _slices(base, n_bins, merged_policy)
    for dimension, groups in output["slices"].items():
        if dimension == "confidence":
            # Confidence bands differ by model and are descriptive, not paired cohorts.
            continue
        for value, candidate_slice in groups.items():
            baseline_slice = baseline_slices.get(dimension, {}).get(value)
            if baseline_slice is None:
                raise ValueError(f"baseline lacks matched {dimension} slice {value}")
            candidate_slice["baseline_economics"] = baseline_slice["economics"]
            candidate_slice["comparison"] = {}
            for scenario, economics in candidate_slice["economics"].items():
                base_economics = baseline_slice["economics"][scenario]
                candidate_cem, baseline_cem = economics["cem"], base_economics["cem"]
                candidate_slice["comparison"][scenario] = {
                    "absolute_delta_cem": candidate_cem - baseline_cem if candidate_cem is not None and baseline_cem is not None else None,
                    "candidate_n_trades": economics["n_trades"],
                    "baseline_n_trades": base_economics["n_trades"],
                }
    output["baseline"] = {
        "roc_auc": base_summary["roc_auc"],
        "classification": base_summary["classification"],
        "economics": base_summary["economics"],
        "confidence": baseline_slices.get("confidence", {}),
    }
    primary = by_cost["5+5bps"]
    output["comparison"] = {
        "cohort_matched": True,
        "primary_scenario": "5+5bps",
        "baseline_cem": primary["baseline_cem"],
        "absolute_delta_cem": primary["absolute_delta_cem"],
        "by_cost": by_cost,
        "paired_roc_auc": _paired_block_uncertainty(
            frame,
            base,
            block_col=block_col,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
    }
    return output


def _align_saved(reference: pd.DataFrame, candidate: pd.DataFrame, *, horizon: str, member_id: str) -> pd.DataFrame:
    """Project complete saved member rows, never fill a missing prediction."""
    if "row_id" not in candidate or candidate["row_id"].isna().any() or candidate["row_id"].duplicated().any():
        raise ValueError(f"saved member row_id must be unique: {member_id}")
    if not set(reference["row_id"]).issubset(set(candidate["row_id"])):
        raise ValueError(f"missing saved member predictions: {member_id}")
    aligned = candidate.set_index("row_id").loc[reference["row_id"]].reset_index()
    if "fold" in reference:
        if "fold" in aligned and not np.array_equal(aligned["fold"].astype(str), reference["fold"].astype(str)):
            raise ValueError(f"saved member fold mismatch: {member_id}")
        aligned["fold"] = reference["fold"].to_numpy()
    evaluate(reference, aligned, horizon=horizon, n_bootstrap=0)
    return aligned


def common_scored_rows(artifacts: Mapping[str, pd.DataFrame], *, horizon: str, cutoff,
                       fold_col: str = "fold") -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Explicit cross-protocol row+fold intersection with coverage accounting.

    Not a repair for missing member predictions: those must fail in joined OOF.
    """
    if not artifacts:
        raise ValueError("common scored cohort requires saved artifacts")
    prepared, key_sets = {}, []
    for name, frame in artifacts.items():
        validated, _ = _validate(frame, horizon, cutoff=cutoff)
        validated, _ = _mature_score(validated, cutoff)
        selected = frame.loc[validated["_eligible"]].copy()
        if fold_col not in selected or selected[fold_col].isna().any():
            raise ValueError("common comparison requires explicit scored fold IDs")
        selected["_pair_key"] = list(zip(selected["row_id"].astype(str), selected[fold_col].astype(str)))
        prepared[name] = selected
        key_sets.append(set(selected["_pair_key"]))
    keys = set.intersection(*key_sets)
    if not keys:
        raise ValueError("no identical scored fold rows across protocols")
    aligned, coverage = {}, {}
    for name, frame in prepared.items():
        result = frame.loc[frame["_pair_key"].isin(keys)].drop(columns="_pair_key")
        result = result.sort_values(["observation_time", "ticker", "row_id"], kind="stable").reset_index(drop=True)
        aligned[name] = result
        coverage[name] = {"available_rows": len(frame), "common_rows": len(result),
                          "excluded_rows": len(frame) - len(result), "coverage": len(result) / len(frame)}
    reference = next(iter(aligned.values()))
    for frame in aligned.values():
        evaluate(reference, frame, horizon=horizon, n_bootstrap=0)
    return aligned, coverage


def evaluate_joined_oof(members: Mapping[str, pd.DataFrame], stack: pd.DataFrame, *,
                        horizon: str, cutoff, baseline: pd.DataFrame | None = None,
                        fold_col: str = "fold", n_bootstrap: int = 0, seed: int = 42) -> dict[str, Any]:
    """Members, diagnostic mean and saved stack on identical meta scored rows.

    Stack must contain expanding-meta-CV validation predictions, never final
    meta in-sample predictions. Member best-run OOF may span more history.
    Primary member objective is unweighted pooled AUC; meta is mean fold AUC.
    """
    if not members or fold_col not in stack or stack[fold_col].isna().any():
        raise ValueError("saved stack must include scored meta fold IDs")
    validated, _ = _validate(stack, horizon, cutoff=cutoff)
    validated, _ = _mature_score(validated, cutoff)
    scored = stack.loc[validated["_eligible"]].copy().reset_index(drop=True)
    if scored.empty:
        raise ValueError("no mature scored meta fold rows")
    if fold_col != "fold":
        scored["fold"] = scored[fold_col].to_numpy()
    aligned_members = {name: _align_saved(scored, frame, horizon=horizon, member_id=name)
                       for name, frame in members.items()}
    aligned_baseline = None if baseline is None else _align_saved(scored, baseline, horizon=horizon, member_id="baseline")
    mean = scored.copy()
    mean["p_final"] = np.mean(np.column_stack([
        frame[_probability_column(frame)].to_numpy(dtype=float) for frame in aligned_members.values()
    ]), axis=1)
    mean["diagnostic"] = "arithmetic_member_mean"
    stack_metrics = evaluate(scored, aligned_baseline, horizon=horizon, cutoff=cutoff, n_bootstrap=n_bootstrap, seed=seed)
    fold_auc = {str(fold): detail["classification"]["roc_auc"]
                for fold, detail in stack_metrics["slices"]["fold"].items()}
    objective = float(np.mean(list(fold_auc.values()))) if fold_auc and all(value is not None for value in fold_auc.values()) else None
    return {
        "selection_metric": "mean_fold_roc_auc", "mean_fold_roc_auc": objective,
        "fold_roc_auc": fold_auc, "cohort": stack_metrics["cohort"], "stack": stack_metrics,
        "members": {name: evaluate(frame, aligned_baseline, horizon=horizon, cutoff=cutoff, n_bootstrap=0)
                    for name, frame in aligned_members.items()},
        "mean": evaluate(mean, aligned_baseline, horizon=horizon, cutoff=cutoff, n_bootstrap=0),
        "comparisons_vs_mean": {
            name: evaluate(frame, mean, horizon=horizon, cutoff=cutoff, n_bootstrap=0)["comparison"]
            for name, frame in {"stack": scored, **aligned_members}.items()
        },
        "caveat": "Meta-CV is development evaluation after member HPO, not an independent holdout.",
    }
