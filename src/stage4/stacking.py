"""Static polynomial Elastic Net fitted only after immutable member OOF exists."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from itertools import combinations_with_replacement
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .checkpoints import digest, jsonable
from .losses import sigmoid
from .runtime import require_remote, save_json

KEYS = ["row_id", "ticker", "observation_time", "horizon"]
TEST_START = pd.Timestamp("2025-11-28 15:00:00")


def _time(value):
    value = pd.Timestamp(value)
    return value.tz_convert("Europe/Moscow").tz_localize(None) if value.tzinfo else value


def _times(values):
    values = pd.to_datetime(values)
    return values.dt.tz_convert("Europe/Moscow").dt.tz_localize(None) if values.dt.tz is not None else values


def _probabilities(records, columns):
    x = records.loc[:, list(columns)].to_numpy(dtype=float) if isinstance(records, pd.DataFrame) else np.asarray(records, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(columns) or not np.isfinite(x).all() or ((x < 0) | (x > 1)).any():
        raise ValueError("complete finite member probabilities required")
    return x


def join_oof(members):
    """Strict one-to-one keyed join; no imputation, row loss or recomputation."""
    if not members:
        raise ValueError("member OOF is empty")
    result = None
    for name, original in members.items():
        frame = original.copy()
        if "target_known_at" not in frame and "known_at" in frame:
            frame["target_known_at"] = frame.known_at
        required = [*KEYS, "target", "target_known_at", "p_up"]
        if not set(required).issubset(frame):
            raise ValueError("member OOF metadata missing")
        frame["observation_time"] = _times(frame.observation_time)
        frame["target_known_at"] = _times(frame.target_known_at)
        if frame.duplicated(KEYS).any() or frame.row_id.duplicated().any():
            raise ValueError("duplicate member prediction keys")
        if "fit_cutoff" in frame and _times(frame.fit_cutoff).gt(frame.observation_time).any():
            raise ValueError("member OOF model cutoff is in the future")
        _probabilities(frame, ["p_up"])
        if result is None:
            result = frame.rename(columns={"p_up": f"p_{name}"})
            for field in ("snapshot_id", "checkpoint_path", "member_version", "pretrain_proof"):
                if field in result:
                    result = result.rename(columns={field: f"{field}__{name}"})
        else:
            indexed = frame.set_index(KEYS)
            keys = pd.MultiIndex.from_frame(result[KEYS])
            if len(indexed) != len(result) or not keys.isin(indexed.index).all():
                raise ValueError("member OOF coverage mismatch")
            aligned = indexed.reindex(keys)
            for field in ("target", "target_known_at", "begin", "entry_price", "exit_price", "eligible", "target_status", "sample_weight", "score_cutoff"):
                if field in result and field in aligned:
                    left = result[field].reset_index(drop=True)
                    right = aligned[field].reset_index(drop=True)
                    equal = left.eq(right) | (left.isna() & right.isna())
                    if not equal.all():
                        raise ValueError(f"member OOF {field} mismatch")
            result[f"p_{name}"] = aligned.p_up.to_numpy()
            for field in ("snapshot_id", "checkpoint_path", "member_version", "pretrain_proof"):
                if field in aligned:
                    result[f"{field}__{name}"] = aligned[field].to_numpy()
    columns = [f"p_{name}" for name in members]
    result["p_mean"] = result[columns].mean(axis=1)
    result.attrs["member_columns"] = columns
    return result


def polynomial_design(probabilities, degree):
    x = np.asarray(probabilities, dtype=np.float64)
    if x.ndim != 2 or degree not in (1, 2, 3):
        raise ValueError("polynomial degree must be 1, 2 or 3")
    powers = tuple(term for order in range(1, degree+1) for term in combinations_with_replacement(range(x.shape[1]), order))
    result = np.empty((len(x), len(powers)), dtype=np.float64)
    for index, term in enumerate(powers):
        result[:, index] = x[:, term[0]]
        for column in term[1:]:
            result[:, index] *= x[:, column]
    return result, powers


def mature_oof(records, cutoff, columns):
    observed, known = _times(records.observation_time), _times(records.target_known_at)
    if "fit_cutoff" in records and _times(records.fit_cutoff).gt(observed).any():
        raise ValueError("OOF model cutoff is in the future")
    mature = records.loc[observed.lt(_time(cutoff)) & known.lt(_time(cutoff)) & records.target.isin([0, 1])].copy()
    _probabilities(mature, columns)
    return mature


@dataclass(frozen=True)
class MetaState:
    columns: tuple
    degree: int
    center: tuple
    scale: tuple
    coef: tuple
    intercept: float
    C: float
    rho: float
    fit_cutoff: str
    rows: int
    version: str
    diagnostics: dict

    def predict(self, records):
        x, _ = polynomial_design(_probabilities(records, self.columns), self.degree)
        x -= np.asarray(self.center)
        x /= np.asarray(self.scale)
        return sigmoid(x @ np.asarray(self.coef) + self.intercept)


def fit_meta(records, columns, cutoff, *, degree=1, C=1., rho=.5, sample_weight=None, horizon=None,
             min_rows=200, max_iter=2000, tol=1e-7, runtime=None, resources=None):
    """Exact proximal EN on mean weighted BCE, alpha=1/(C*sum(weights)).

    This is an explicit objective convention, not a guessed sklearn C alias.
    Polynomial expansion and weighted centering/scaling are fitted on this
    fold's mature training rows only. Intercept is never regularized.
    """
    require_remote(runtime)
    if _time(cutoff) > TEST_START:
        raise ValueError("static meta fitting cannot include the locked test period")
    if not records.index.is_unique:
        raise ValueError("meta input index must uniquely align sample weights")
    if C <= 0 or not 0 <= rho <= 1 or max_iter < 1 or tol <= 0:
        raise ValueError("invalid meta optimizer settings")
    columns = tuple(columns)
    if not columns or len(set(columns)) != len(columns) or degree not in (1, 2, 3):
        raise ValueError("unique member columns and degree1/2/3 required")
    train = mature_oof(records, cutoff, columns)
    if len(train) < min_rows or train.target.nunique() != 2:
        raise ValueError("meta needs sufficient mature rows and both classes")
    if sample_weight is not None:
        if isinstance(sample_weight, pd.Series):
            if not sample_weight.index.is_unique or len(sample_weight) != len(records) or not records.index.isin(sample_weight.index).all():
                raise ValueError("sample weights must align with original OOF index")
            weights = sample_weight.reindex(train.index).to_numpy(dtype=float)
        else:
            values = np.asarray(sample_weight, dtype=float)
            if values.shape != (len(records),):
                raise ValueError("sample weights must align with original OOF records")
            weights = pd.Series(values, index=records.index).loc[train.index].to_numpy()
    elif horizon is not None:
        from .data_features import label_weights
        train["begin"] = _times(train.begin)
        weights = label_weights(train, horizon)
    else:
        weights = np.ones(len(train))
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("positive finite meta sample weights required")
    feature_count = sum(1 for order in range(1, degree+1)
                        for _ in combinations_with_replacement(range(len(columns)), order))
    peak_ram = .25 + 6*len(train)*feature_count*8/(1024**3)
    lease = resources.lease(threads=1, ram_gib=peak_ram) if resources is not None else nullcontext()
    with lease:
        x, _ = polynomial_design(_probabilities(train, columns), degree)
        mass = weights.sum()
        center = np.average(x, axis=0, weights=weights)
        x -= center
        scale = np.sqrt(np.average(x*x, axis=0, weights=weights))
        scale[scale == 0] = 1.
        x /= scale
        y = train.target.to_numpy(float)
        alpha = 1. / (C * mass)
        l1, l2 = alpha*rho, alpha*(1-rho)
        theta = np.zeros(x.shape[1])
        prior = np.dot(weights, y)/mass
        intercept = float(np.log(prior/(1-prior)))
        def objective(coef, bias):
            z = x @ coef+bias
            return float(np.dot(weights, np.logaddexp(0., z)-y*z)/mass + l1*np.abs(coef).sum() + .5*l2*np.dot(coef, coef))
        loss = objective(theta, intercept)
        initial = loss
        eta = 1.
        stop = "iteration_limit"
        for iteration in range(max_iter):
            residual = weights*(sigmoid(x@theta+intercept)-y)/mass
            gradient = x.T@residual + l2*theta
            gb = residual.sum()
            step = eta
            for _ in range(40):
                forward = theta-step*gradient
                candidate = np.sign(forward)*np.maximum(np.abs(forward)-step*l1, 0.)
                bias = intercept-step*gb
                movement = np.dot(candidate-theta, candidate-theta)+(bias-intercept)**2
                value = objective(candidate, bias)
                if np.isfinite(value) and value <= loss-1e-4*movement/step:
                    break
                step *= .5
            else:
                raise ArithmeticError("meta proximal line search failed")
            change = max(np.max(np.abs(candidate-theta)), abs(bias-intercept))
            theta, intercept, loss = candidate, float(bias), value
            eta = min(step*1.25, 10.)
            if change <= tol:
                stop = "proximal_converged"
                break
        payload = {"columns": list(columns), "degree": degree, "center": center.tolist(), "scale": scale.tolist(),
                   "coef": theta.tolist(), "intercept": intercept, "C": C, "rho": rho,
                   "fit_cutoff": _time(cutoff).isoformat(), "rows": len(train),
                   "training_rows_sha256": digest(train.row_id.tolist()),
                   "diagnostics": {"iterations": iteration+1, "stop_reason": stop, "loss_before": initial,
                                   "loss_after": loss, "alpha": alpha, "objective": "weighted_mean_BCE+alpha*EN"}}
    version = digest(payload)
    return MetaState(columns, degree, tuple(center), tuple(scale), tuple(theta), intercept, C, rho,
                     payload["fit_cutoff"], len(train), version, payload["diagnostics"])


def meta_predict(state, records):
    if state is None:
        raise ValueError("no fitted static meta; mean fallback forbidden")
    return state.predict(records)


def serialize_meta(state):
    if state is None:
        return None
    return jsonable(vars(state))


def deserialize_meta(payload):
    if payload is None:
        return None
    payload = dict(payload)
    for name in ("columns", "center", "scale", "coef"):
        payload[name] = tuple(payload[name])
    return MetaState(**payload)


def save_meta(state, path):
    save_json(Path(path), {"state": serialize_meta(state), "sha256": digest(serialize_meta(state))})


def load_meta(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if digest(payload["state"]) != payload["sha256"]:
        raise ValueError("static meta integrity mismatch")
    return deserialize_meta(payload["state"])


def _auc(target, probabilities):
    """Unweighted ROC-AUC with exact tie handling, undefined for one class."""
    target = np.asarray(target)
    positive = target == 1
    n_positive, n_negative = positive.sum(), (~positive).sum()
    if not n_positive or not n_negative:
        return float("nan")
    ranks = pd.Series(np.asarray(probabilities)).rank(method="average").to_numpy()
    return float((ranks[positive].sum()-n_positive*(n_positive+1)/2)/(n_positive*n_negative))


def cross_validate_meta(records, columns, folds, *, params, runtime, resources=None, horizon=None, min_rows=200):
    predictions, scores, versions = [], [], []
    params = dict(params)
    minimum = int(params.pop("min_rows", min_rows))
    previous_end = None
    for fold in folds:
        start, end = _time(fold["train_end"]), _time(fold["validation_end"])
        if end > TEST_START:
            raise ValueError("meta CV cannot include test")
        if start >= end or (previous_end is not None and start < previous_end):
            raise ValueError("meta folds must be chronological, disjoint validation intervals")
        state = fit_meta(records, columns, start, runtime=runtime, resources=resources, horizon=horizon,
                         min_rows=minimum, **params)
        valid = records.loc[_times(records.observation_time).ge(start) & _times(records.observation_time).lt(end)
                            & _times(records.target_known_at).lt(end) & records.target.isin([0, 1])].copy()
        if valid.empty or valid.target.nunique() != 2:
            raise ValueError("meta validation fold is empty or single class")
        valid["p_final"] = meta_predict(state, valid)
        valid["fold"] = start.isoformat()
        valid["meta_version"] = state.version
        scores.append(_auc(valid.target, valid.p_final))
        versions.append(state.version)
        predictions.append(valid)
        previous_end = end
    if not scores:
        raise ValueError("at least one meta CV fold required")
    joined = pd.concat(predictions, ignore_index=True)
    return {"mean_auc": float(np.mean(scores)), "fold_auc": scores, "pooled_auc": _auc(joined.target, joined.p_final),
            "predictions": joined, "meta_versions": versions}
