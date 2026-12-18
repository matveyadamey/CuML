"""Explicit artifact-only replay of exact saved final-model score events."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .interpretation import compare_families, explain_saved_state
from .report import covariate_drift, read_prediction_artifact
from ..data import normalize_timestamp, normalize_datetimes


def _json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _training_background(frame: pd.DataFrame, state: Mapping[str, Any], proof: Mapping[str, Any]) -> None:
    """Require actual row times and saved training provenance, not a label."""
    if "observation_time" not in frame or "target_known_at" not in frame or "row_id" not in frame:
        raise ValueError("background needs row_id, observation_time, target_known_at training provenance")
    if proof.get("snapshot_id") != state["snapshot_id"] or proof.get("source") != "pretrain":
        raise ValueError("background provenance must bind to this snapshot and pretrain")
    if "training_end" not in proof or "row_ids" not in proof:
        raise ValueError("background provenance needs training_end and actual training row_ids")
    if set(frame["row_id"].astype(str)) != set(str(value) for value in proof["row_ids"]):
        raise ValueError("background row_ids do not match training provenance")
    weight_column = "sample_weight" if "sample_weight" in frame else ("weight" if "weight" in frame else None)
    if weight_column is None:
        raise ValueError("training background requires saved train label_weights")
    weights = pd.to_numeric(frame[weight_column], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("training background weights must be positive finite")
    end = normalize_timestamp(proof["training_end"])
    if "pretrain_end" not in state or end != normalize_timestamp(state["pretrain_end"]):
        raise ValueError("background training_end does not match the saved snapshot pretrain boundary")
    saved_ids = state.get("pretrain_row_ids")
    if saved_ids is not None and not set(frame["row_id"].astype(str)).issubset(set(str(value) for value in saved_ids)):
        raise ValueError("background row_ids are not members of the saved pretrain cohort")
    observed = normalize_datetimes(frame["observation_time"])
    known = normalize_datetimes(frame["target_known_at"])
    if observed.isna().any() or known.isna().any() or not (observed.lt(end) & known.lt(end)).all():
        raise ValueError("explanation background contains unavailable or post-pretrain rows")


def replay_explanations(
    *,
    state_dir: str | Path,
    prediction_path: str | Path,
    background_path: str | Path,
    background_proof_path: str | Path,
    rows_path: str | Path,
    output_path: str | Path,
    horizon: str,
    split: str = "meta_cv",
    protocol: Mapping[str, Any],
    release: Mapping[str, Any] | None = None,
    tolerance: float = 1e-8,
    seed: int = 42,
) -> dict[str, Any]:
    """Load ``online.load_state`` for one explicit checkpoint event and replay.

    ``state_dir`` is ``<arm>/<split>/checkpoints/events/<snapshot_id>``.
    Raw row/background Parquets retain the original schema (including missing
    and categorical values). A pretrain provenance JSON binds background row
    IDs and training_end to the snapshot. No latest pointer or discovery is
    used. Logged probabilities are checked *before* expensive explanations.
    """
    from .online import load_state

    if horizon not in {"1d", "1w"}:
        raise ValueError("horizon must be 1d or 1w")
    state = dict(load_state(Path(state_dir), horizon=horizon))
    required = {"predict_fn", "feature_names", "model_version", "snapshot_id", "family"}
    if not required.issubset(state):
        raise ValueError(f"saved state loader omitted: {sorted(required - set(state))}")
    if split == "test":
        from .holdout import validate_release
        if release is None:
            raise ValueError("test release proof artifacts are required before replay")
        validate_release(**dict(release))
    elif split not in {"oof", "meta_cv"}:
        raise ValueError("replay split must be oof, meta_cv, or released test")
    # Row projection is explicit and bounded; no model-driven resampling.
    rows_frame = read_prediction_artifact(rows_path, split=split, release=release, protocol=protocol)
    if not 1 <= len(rows_frame) <= 16:
        raise ValueError("explain between 1 and 16 deterministic saved rows per event")
    if "row_id" not in rows_frame or rows_frame["row_id"].isna().any() or rows_frame["row_id"].duplicated().any():
        raise ValueError("explanation rows require unique row_id")
    predictions = read_prediction_artifact(prediction_path, split=split, release=release, protocol=protocol, row_ids=rows_frame["row_id"].tolist())
    if predictions["row_id"].duplicated().any() or set(predictions["row_id"]) != set(rows_frame["row_id"]):
        raise ValueError("explanation rows do not match one unique logged prediction each")
    ordered = predictions.set_index("row_id").loc[rows_frame["row_id"]].reset_index()
    from .metrics import _validate
    checked, _ = _validate(ordered, horizon, cutoff=protocol["E"] if split == "test" else protocol["B"])
    if not checked["_eligible"].all():
        raise ValueError("interpretation examples must be mature scored predictions, not MISSING or UNAVAILABLE labels")
    if "horizon" not in ordered or not ordered["horizon"].eq(horizon).all():
        raise ValueError("prediction artifact horizon mismatch")
    if "snapshot_id" not in ordered or not ordered["snapshot_id"].astype(str).eq(str(state["snapshot_id"])).all():
        raise ValueError("logged predictions do not belong to this exact saved snapshot")
    if "valid_from" not in state or "valid_until" not in state:
        raise ValueError("final stack replay requires a composed ensemble inference interval")
    observed = normalize_datetimes(rows_frame["observation_time"])
    if not (observed.ge(normalize_timestamp(state["valid_from"])) & observed.lt(normalize_timestamp(state["valid_until"]))).all():
        raise ValueError("explanation rows are outside the saved ensemble inference interval")
    for column in ("ticker", "begin", "observation_time", "target_known_at", "target", "entry_price", "exit_price", "eligible"):
        if column not in rows_frame or column not in ordered or not np.array_equal(rows_frame[column].astype(str).to_numpy(), ordered[column].astype(str).to_numpy()):
            raise ValueError(f"raw explanation rows and logged predictions differ: {column}")
    names = [str(name) for name in state["feature_names"]]
    if not names or not set(names).issubset(rows_frame):
        raise ValueError("raw score rows lack saved source feature schema")
    recomputed = np.asarray(state["predict_fn"](rows_frame), dtype=float).reshape(-1)
    probability = "p_final" if "p_final" in ordered else "p_up"
    logged = pd.to_numeric(ordered[probability], errors="coerce").to_numpy(dtype=float)
    if logged.shape != recomputed.shape or not np.isfinite(logged).all() or not np.isfinite(recomputed).all():
        raise ValueError("logged or replayed probabilities are invalid")
    max_error = float(np.max(np.abs(logged - recomputed)))
    if max_error > tolerance:
        raise ValueError(f"saved-state predictions differ from logged values: {max_error} > {tolerance}")
    # This file is a pretrain-only snapshot, not an unrestricted dataset path.
    proof = json.loads(Path(background_proof_path).read_text(encoding="utf-8"))
    from ..labels import sha256
    if proof.get("background_sha256") != sha256(Path(background_path)):
        raise ValueError("background Parquet is not bound to its training proof hash")
    training_end = normalize_timestamp(proof["training_end"])
    donor_ids = proof["row_ids"]
    if not 1 <= len(donor_ids) <= 128 or len(set(donor_ids)) != len(donor_ids):
        raise ValueError("background proof must designate 1..128 unique training donors")
    background_frame = pd.read_parquet(
        background_path, engine="pyarrow",
        filters=[("observation_time", "<", training_end), ("target_known_at", "<", training_end),
                 ("row_id", "in", donor_ids)],
    )
    _training_background(background_frame, state, proof)
    if not set(names).issubset(background_frame):
        raise ValueError("raw training background lacks saved source feature schema")
    explanation = explain_saved_state(
        state["predict_fn"], background_frame, rows_frame, names,
        row_ids=rows_frame["row_id"].astype(str).tolist(), family=str(state["family"]),
        model_version=str(state["model_version"]), snapshot_id=str(state["snapshot_id"]), seed=seed,
    )
    if explanation["shap"]["additivity_mae"] > tolerance:
        raise ValueError("final-model grouped SHAP additivity exceeds replay tolerance")
    drift = covariate_drift(background_frame, rows_frame, feature_names=names)
    result = {
        "status": "verified", "horizon": horizon, "split": split,
        "state_dir": str(state_dir), "prediction_path": str(prediction_path),
        "background_path": str(background_path), "rows_path": str(rows_path),
        "prediction_validation": {"max_abs_error": max_error, "tolerance": tolerance},
        "examples": ordered[["row_id", "ticker", "observation_time", "target", probability]].assign(
            correct=((logged >= 0.5).astype(int) == ordered["target"].to_numpy(dtype=int))).astype({"observation_time": str}).to_dict(orient="records"),
        "explanation": explanation, "drift": drift,
    }
    destination = Path(output_path)
    _json(destination, result)
    _json(destination.with_name(destination.stem + "_drift.json"), drift)
    return result


def replay_pair(candidate: Mapping[str, Any], second_family: Mapping[str, Any], *, output_path: str | Path) -> dict[str, Any]:
    """Explain both complete final states on the same saved observations."""
    for key in ("horizon", "split"):
        if candidate.get(key, "meta_cv" if key == "split" else None) != second_family.get(key, "meta_cv" if key == "split" else None):
            raise ValueError(f"paired replay requires identical {key}")
    left = replay_explanations(**dict(candidate))
    right = replay_explanations(**dict(second_family))
    if dict(candidate["protocol"]) != dict(second_family["protocol"]):
        raise ValueError("paired explanations require the same frozen evaluation protocol")
    if left["explanation"]["row_ids"] != right["explanation"]["row_ids"]:
        raise ValueError("paired explanations require identical ordered row_ids")
    if left["explanation"]["snapshot"]["family"] == right["explanation"]["snapshot"]["family"]:
        raise ValueError("paired explanations must compare two different model families")
    split = str(candidate.get("split", "meta_cv"))
    release = candidate.get("release")
    left_frame = read_prediction_artifact(candidate["prediction_path"], split=split, release=release, protocol=candidate["protocol"])
    right_frame = read_prediction_artifact(second_family["prediction_path"], split=split, release=release, protocol=second_family["protocol"])
    metrics = compare_families({"candidate": left_frame, "second_family": right_frame}, horizon=str(candidate["horizon"]))
    result = {"status": "verified", "candidate": left, "second_family": right, "comparison": metrics}
    _json(Path(output_path), result)
    return result


def prepare_replay_artifacts(
    *,
    prediction_path: str | Path,
    raw_frame_path: str | Path,
    background_path: str | Path,
    meta_path: str | Path,
    state_dir: str | Path,
    rows_path: str | Path,
    selected_prediction_path: str | Path,
    background_proof_path: str | Path,
    horizon: str,
    protocol: Mapping[str, Any],
    row_ids: list[str],
    split: str = "meta_cv",
    release: Mapping[str, Any] | None = None,
    output_path: str | Path,
) -> dict[str, Any]:
    """Produce the exact full-stack replay inputs for one inference interval.

    Input predictions are an immutable joined log with checkpoint_path__member
    references. ``meta_path`` must be that fold's saved pipeline (dev), or the
    locked static pipeline (test). Raw observations are read only for row_ids.
    The background input is a pretrain donor table with generic target_known_at
    and saved sample_weight; only common pretrain IDs are materialized.
    """
    from .online import load_state, save_ensemble_state
    from .stacking import load_meta
    from ..labels import sha256

    if not 1 <= len(row_ids) <= 16 or len(set(row_ids)) != len(row_ids):
        raise ValueError("choose 1..16 unique raw row_ids from one common inference interval")
    logged = read_prediction_artifact(
        prediction_path, split=split, protocol=protocol, release=release, row_ids=row_ids,
    )
    if set(logged["row_id"].astype(str)) != set(row_ids):
        raise ValueError("designated replay row_ids are missing from the saved joined predictions")
    logged = logged.set_index(logged["row_id"].astype(str)).loc[row_ids].reset_index(drop=True)
    from .metrics import _validate
    checked, _ = _validate(logged, horizon, cutoff=protocol["E"] if split == "test" else protocol["B"])
    if not checked["_eligible"].all():
        raise ValueError("designated examples must be mature scored rows")
    for field in ("arm", "horizon", "group"):
        if field not in logged or logged[field].nunique(dropna=False) != 1:
            raise ValueError(f"replay producer requires one explicit {field}")
    if str(logged["horizon"].iloc[0]) != horizon:
        raise ValueError("replay producer horizon mismatch")
    meta = load_meta(meta_path)
    references = {}
    for probability in meta.columns:
        if not probability.startswith("p_") or probability in {"p_mean", "p_final", "p_up"}:
            raise ValueError("static meta inputs must contain only actual member probabilities")
        member = probability[2:]
        column = "checkpoint_path__" + member
        if column not in logged or logged[column].isna().any() or logged[column].nunique() != 1:
            raise ValueError("designated rows need exact constant member checkpoint references")
        references[member] = str(logged[column].iloc[0])
    directory = Path(state_dir)
    saved = save_ensemble_state(
        directory, member_snapshots=references, meta=meta,
        arm=str(logged["arm"].iloc[0]), horizon=horizon, group=str(logged["group"].iloc[0]),
    )
    state = load_state(directory, horizon=horizon)
    observed = normalize_datetimes(logged["observation_time"])
    if not (observed.ge(normalize_timestamp(state["valid_from"])) & observed.lt(normalize_timestamp(state["valid_until"]))).all():
        raise ValueError("requested raw observations do not share the composed snapshot inference interval")
    end = normalize_timestamp(protocol["E"] if split == "test" else protocol["B"])
    raw = pd.read_parquet(
        raw_frame_path, engine="pyarrow",
        filters=[("row_id", "in", row_ids), ("observation_time", "<", end)],
    )
    if raw["row_id"].duplicated().any() or set(raw["row_id"].astype(str)) != set(row_ids):
        raise ValueError("raw replay feature rows must match the designated keys exactly")
    raw = raw.set_index(raw["row_id"].astype(str)).loc[row_ids].reset_index(drop=True)
    if not normalize_datetimes(raw["observation_time"]).equals(observed):
        raise ValueError("raw feature observation times disagree with logged predictions")
    for field in logged:
        if field not in state["feature_names"]:
            raw[field] = logged[field].to_numpy()
    # JSON journals use strings. Restore real timestamp types before Arrow filters.
    for field in ("begin", "observation_time", "target_known_at"):
        raw[field] = normalize_datetimes(raw[field])
        logged[field] = normalize_datetimes(logged[field])
    prediction = np.asarray(state["predict_fn"](raw), dtype=float).reshape(-1)
    original = pd.to_numeric(logged["p_final"], errors="coerce").to_numpy(dtype=float)
    if prediction.shape != original.shape or not np.isfinite(original).all() or not np.allclose(prediction, original, atol=1e-8, rtol=0):
        raise ValueError("composed static meta/member snapshot does not replay the logged final probabilities")
    raw["snapshot_id"] = saved["snapshot_id"]
    logged["snapshot_id"] = saved["snapshot_id"]
    cutoff = normalize_timestamp(state["pretrain_end"])
    donors = pd.read_parquet(
        background_path, engine="pyarrow",
        filters=[("row_id", "in", list(state["pretrain_row_ids"])),
                 ("observation_time", "<", cutoff), ("target_known_at", "<", cutoff)],
    )
    if donors.empty or donors["row_id"].duplicated().any():
        raise ValueError("no unique common pretrain background is available")
    donors = donors.sort_values(["observation_time", "row_id"], kind="stable").reset_index(drop=True)
    if len(donors) > 128:
        donors = donors.iloc[np.linspace(0, len(donors) - 1, 128, dtype=np.int64)].copy()
    for field in ("observation_time", "target_known_at"):
        donors[field] = normalize_datetimes(donors[field])
    exported_background = directory / "replay_background.parquet"
    proof = {
        "source": "pretrain", "snapshot_id": saved["snapshot_id"],
        "training_end": cutoff.isoformat(), "row_ids": donors["row_id"].astype(str).tolist(),
    }
    _training_background(donors, state, proof)
    for target, frame in ((Path(rows_path), raw), (Path(selected_prediction_path), logged),
                          (exported_background, donors)):
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError(f"immutable replay artifact already exists: {target}")
        frame.to_parquet(target, index=False)
    proof["background_sha256"] = sha256(exported_background)
    _json(Path(background_proof_path), proof)
    return {
        "state_dir": str(directory), "prediction_path": str(selected_prediction_path),
        "background_path": str(exported_background), "background_proof_path": str(background_proof_path),
        "rows_path": str(rows_path), "output_path": str(output_path), "horizon": horizon,
        "protocol": dict(protocol), "split": split, "release": release,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args(argv)
    spec = json.loads(args.manifest.read_text(encoding="utf-8"))
    root = args.manifest.parent
    def resolved(item):
        values = dict(item)
        for name in ("state_dir", "prediction_path", "background_path", "background_proof_path", "rows_path", "output_path"):
            if name in values:
                path = Path(values[name]); values[name] = path if path.is_absolute() else root / path
        if values.get("release") is not None:
            proof = dict(values["release"])
            for name in ("selection_path", "release_path", "risk_report", "evidence", "audit", "protocol"):
                if isinstance(proof.get(name), str):
                    path = Path(proof[name]); proof[name] = path if path.is_absolute() else root / path
            values["release"] = proof
        return values
    output = Path(spec["output_path"])
    if not output.is_absolute():
        output = root / output
    replay_pair(resolved(spec["candidate"]), resolved(spec["second_family"]), output_path=output)


if __name__ == "__main__":
    main()
