"""Independent causal Stage4 members and immutable static-ensemble replay."""
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
from typing import Mapping

import numpy as np
import pandas as pd

from .checkpoints import CheckpointStore, digest, file_digest, jsonable
from .runtime import require_remote, save_json
from .stacking import load_meta, save_meta, meta_predict

PLAIN_ARMS = tuple(f"{h}_{f}{s}" for h in ("1d", "1w") for f in ("cb", "lr") for s in ("", "_ts"))
PM_ARMS = tuple(f"{name}__short" for name in PLAIN_ARMS)

_DESIGN_LOCK = threading.Lock()
_DESIGN_CACHE = {}
_TRAIN_CACHE = {}


def _validate_design(X, names, expected=None):
    """Reuse only an immutable readonly mmap whose backing-file identity matches."""
    if isinstance(X, np.memmap) and not X.flags.writeable and X.mode == "r":
        path = Path(X.filename).resolve()
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
               stat.st_ino, X.offset, X.shape, X.strides, X.dtype.str, tuple(names))
        with _DESIGN_LOCK:
            if key not in _DESIGN_CACHE:
                checksum = file_digest(path)
                for offset in range(0, len(X), 4096):
                    if not np.isfinite(X[offset:offset+4096]).all():
                        raise ValueError("nonfinite member X")
                after = path.stat()
                if (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                    raise ValueError("immutable mmap changed during validation")
                _DESIGN_CACHE[key] = checksum
            checksum = _DESIGN_CACHE[key]
        if expected is not None and checksum != expected:
            raise ValueError("immutable design file SHA mismatch")
        return {"sha256": checksum, "shape": list(X.shape), "dtype": X.dtype.str,
                "offset": int(X.offset), "strides": list(X.strides), "features": names}
    for offset in range(0, len(X), 4096):
        if not np.isfinite(X[offset:offset+4096]).all():
            raise ValueError("nonfinite member X")
    return None


def _selected(X, positions):
    if len(positions) and positions[-1]-positions[0]+1 == len(positions):
        return X[int(positions[0]):int(positions[-1])+1]
    return X[positions]


def _fit_params(params, X, n_rows, n_anchor=0):
    """Declared peak includes design/native/gradient working sets, not just X."""
    matrix = (n_rows+n_anchor)*X.shape[1]*8
    factor = 7 if params["family"] == "cb" else 4
    estimate = .5 + factor*matrix/(1024**3)
    result = dict(params)
    result["fit_ram_gib"] = max(float(params.get("fit_ram_gib", 0.)), estimate)
    return result


def ensemble_ids(group="plain"):
    if group not in ("plain", "pm"):
        raise ValueError("invalid group")
    return PM_ARMS if group == "pm" else PLAIN_ARMS


def validate_arm(arm, group, horizon):
    if arm not in ensemble_ids(group) or not arm.startswith(horizon+"_"):
        raise ValueError("unknown or mismatched arm")


def member_frequencies(horizon, group, trajectory=None):
    if horizon not in ("1d", "1w") or group not in ("plain", "pm"):
        raise ValueError("invalid horizon/group")
    values = (trajectory or {}).get("frequencies")
    if isinstance(values, Mapping):
        values = values[horizon]
    result = tuple(values) if values is not None else (1, 2, 4, 8, 16) if group == "pm" and horizon == "1w" else (1, 2, 4, 8, 16, 32, 64)
    if not result or tuple(sorted(set(result))) != result or any(value < 1 for value in result):
        raise ValueError("positive increasing frequencies required")
    return result


def _timestamp(value):
    value = pd.Timestamp(value)
    return value.tz_convert("Europe/Moscow").tz_localize(None) if value.tzinfo else value


def _times(values):
    result = pd.to_datetime(values)
    return result.dt.tz_convert("Europe/Moscow").dt.tz_localize(None) if result.dt.tz is not None else result


def _state_rows(frame, horizon):
    name = next((name for name in ("known_at", "target_known_at", f"target_known_at_{horizon}") if name in frame), None)
    if name is None:
        raise ValueError("known-at metadata required")
    target = frame["target"] if "target" in frame else frame[f"target_dir_{horizon}"]
    known = _times(frame[name])
    valid = target.isin([0, 1]) & known.notna()
    if f"target_status_{horizon}" in frame:
        valid &= frame[f"target_status_{horizon}"].eq("OK")
    return pd.DataFrame({"row_id": frame.row_id.astype(str), "observation_time": _times(frame.observation_time),
                         "known_at": known, "target": target, "valid": valid}, index=frame.index)


def _pairs(frame, positions):
    from .data_features import adjacent_pairs
    return adjacent_pairs(frame.iloc[positions])


def _weights(frame, positions, horizon):
    from .data_features import label_weights
    return label_weights(frame.iloc[positions], horizon)


def _lease(resources, params):
    return resources.lease(threads=int(params.get("threads", params.get("fit_threads", 1))),
                           ram_gib=float(params.get("fit_ram_gib", 1.))) if resources else nullcontext()


def _effective_threads(family, resources, requested=None):
    desired = 4 if family == "cb" else 1
    if requested is not None:
        requested = int(requested)
        if requested < 1:
            raise ValueError("requested native threads must be positive")
        desired = requested
    physical = int(getattr(resources, "cpu_threads", desired)) if resources is not None else desired
    if physical < 1:
        raise ValueError("resources.cpu_threads must be positive")
    return min(desired, physical)


def _predict_params(params, *, family, rows, width, resources):
    """Bound native prediction memory and threads to the shared fit lease."""
    threads = _effective_threads(family, resources)
    multiplier = 4 if family == "cb" else 2
    budget = float(getattr(resources, "ram_gib", params.get("fit_ram_gib", 1.)))
    estimated = .25 + multiplier * rows * width * 8 / (1024 ** 3)
    return {**params, "threads": threads, "fit_threads": threads,
            "fit_ram_gib": min(max(estimated, .25), budget)}


def _predict_chunk_rows(params, *, family, width, rows, resources):
    multiplier = 4 if family == "cb" else 2
    budget = float(getattr(resources, "ram_gib", params.get("fit_ram_gib", 1.)))
    capacity = max(1, int((budget * (1024 ** 3)) / (multiplier * max(1, width) * 8)))
    return max(1, min(rows, 8192, capacity))


def _next_due(origin, frequency, horizon, count):
    return origin + (pd.Timedelta(weeks=frequency*count) if horizon == "1d" else pd.DateOffset(months=frequency*count))


def _lineage(trajectory):
    result = {name: trajectory[name] for name in ("feature_names", "raw_feature_names", "teacher_version") if name in trajectory}
    files = {}
    for name in ("preprocessor_path", "teacher_path"):
        if trajectory.get(name):
            path = Path(trajectory[name]).resolve()
            result[name] = str(path)
            paths = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
            if not paths:
                raise ValueError("missing frozen lineage artifact")
            files.update({str(p): file_digest(p) for p in paths})
    if files:
        if not all(name in result for name in ("teacher_path", "preprocessor_path", "raw_feature_names", "teacher_version")):
            raise ValueError("complete teacher/preprocessor/raw schema lineage required")
        teacher = json.loads((Path(result["teacher_path"])/"teacher.json").read_text(encoding="utf-8"))
        if teacher["metadata"]["identity"] != result["teacher_version"]:
            raise ValueError("teacher identity mismatch")
    result["files"] = files
    return result


def _verify_lineage(lineage):
    for path, expected in lineage["files"].items():
        if not Path(path).is_file() or file_digest(path) != expected:
            raise ValueError("frozen lineage integrity mismatch")


def _hash_training(X, states, positions, names, design_identity=None):
    cohort = digest({"row_ids": states.iloc[positions].row_id.tolist(),
                     "target": states.iloc[positions].target.to_numpy(float)})
    key = (digest(design_identity), cohort) if design_identity is not None else None
    with _DESIGN_LOCK:
        if key is not None and key in _TRAIN_CACHE:
            return _TRAIN_CACHE[key]
        # Hash only actual pretrain rows. An extended test mmap has different
        # whole-file bytes but must retain the identical historical train hash.
        hasher = hashlib.sha256(digest(names).encode())
        for offset in range(0, len(positions), 1024):
            indices = positions[offset:offset+1024]
            hasher.update(digest(states.iloc[indices].row_id.tolist()).encode())
            hasher.update(memoryview(np.ascontiguousarray(X[indices])))
            hasher.update(memoryview(np.ascontiguousarray(states.iloc[indices].target.to_numpy(float))))
        result = hasher.hexdigest()
        if key is not None:
            _TRAIN_CACHE[key] = result
        return result


def _anchor(frame, positions, size):
    if size < 1:
        raise ValueError("positive anchor size required")
    if len(positions) <= size:
        return positions
    ordered = frame.iloc[positions][["ticker", "observation_time"]].assign(position=positions).sort_values(["ticker", "observation_time"], kind="stable")
    return ordered.iloc[np.linspace(0, len(ordered)-1, size, dtype=np.int64)].position.to_numpy(dtype=np.int64)


def _read_final(store, start, end, frame, states):
    rows = store.read_predictions()
    if rows.empty:
        return rows
    rows["observation_time"] = _times(rows.observation_time).astype("datetime64[ns]")
    rows["begin"] = _times(rows.begin).astype("datetime64[ns]")
    rows = rows.loc[rows.observation_time.ge(start) & rows.observation_time.lt(end)].copy()
    labels = states.set_index("row_id")
    known = rows.row_id.map(labels.known_at)
    eligible = rows.row_id.map(labels.valid).fillna(False) & known.lt(end)
    rows["known_at"] = _times(known).astype("datetime64[ns]")
    rows["target_known_at"] = rows["known_at"]
    rows["target"] = rows.row_id.map(labels.target).where(eligible)
    rows["eligible"] = eligible
    prices = frame.set_index(frame.row_id.astype(str))
    for field in ("entry_price", "exit_price"):
        if field in prices:
            rows[field] = rows.row_id.map(prices[field])
        else:
            rows[field] = np.nan
    rows["exit_price"] = rows.exit_price.where(eligible)
    horizon = rows.horizon.iloc[0]
    status_name = f"target_status_{horizon}"
    if status_name in prices:
        status = rows.row_id.map(prices[status_name]).fillna("UNAVAILABLE")
    else:
        status = pd.Series(np.where(rows.row_id.map(labels.valid).fillna(False), "OK", "UNAVAILABLE"), index=rows.index)
    rows["target_status"] = status.where(~known.ge(end), "UNAVAILABLE")
    rows["score_cutoff"] = end.isoformat()
    rows["sample_weight"] = np.nan
    selected = np.flatnonzero(eligible.to_numpy())
    if len(selected):
        from .data_features import label_weights
        weighted = rows.iloc[selected].copy()
        weighted["begin"] = _times(weighted.begin)
        rows.iloc[selected, rows.columns.get_loc("sample_weight")] = label_weights(weighted, rows.horizon.iloc[0])
    return rows.reset_index(drop=True)


def cleanup_published_trial(output, *, published_event, resources=None, active_workers=0,
                            resume_dependency=False):
    """Remove only private trial staging after a verified atomic publication."""
    root = Path(output).resolve()
    trial_paths = [root / ".trial-oof", root / ".trial-oof.partial"]
    if not any(path.exists() for path in trial_paths):
        return False
    if published_event is None or active_workers or resume_dependency:
        return False
    if resources is not None:
        snapshot = resources.snapshot()
        if snapshot.get("active_jobs", 0) or snapshot.get("leased_threads", 0) or snapshot.get("leased_ram_gib", 0):
            return False
    event = Path(published_event).resolve()
    events = (root / "checkpoints" / "events").resolve()
    if not event.is_relative_to(events) or not event.is_dir():
        return False
    try:
        snapshot = CheckpointStore(root / "checkpoints").load_event(event.name)
    except (OSError, ValueError, KeyError, TypeError):
        return False
    if Path(snapshot["path"]).resolve() != event:
        return False
    for path in trial_paths:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
    return True


def run_member(frame, X, *, horizon, group, arm, frequency, trajectory, params, runtime, resources, output):
    """One member, one genuinely independent pretrain and parameter trajectory.

    Input is already sorted by observation time by the runner. Full journals
    support interruption/reload; persistence='trial' writes only the final event.
    Test must resume the member's WF checkpoint; no pretrain is performed there.
    """
    from .models import fit_initial, load_model
    require_remote(runtime)
    validate_arm(arm, group, horizon)
    requested_end = _timestamp(trajectory.get("end", trajectory.get("score_end")))
    if trajectory.get("split") == "test" and requested_end > pd.Timestamp("2025-11-28 15:00:00"):
        from .data_features import available_mask
        available_mask(frame, horizon, requested_end)
    if frequency not in member_frequencies(horizon, group):
        raise ValueError("frequency exceeds the approved group/horizon list")
    params, trajectory = dict(params), dict(trajectory)
    base_arm = arm.removesuffix("__short")
    family = "cb" if "_cb" in base_arm else "lr"
    if params.get("family", family) != family:
        raise ValueError("member family mismatch")
    params["family"] = family
    effective_threads = _effective_threads(family, resources, params.get("threads"))
    params["fit_threads"] = effective_threads
    params["threads"] = effective_threads
    if not base_arm.endswith("_ts"):
        params["gamma"] = 0.
    elif float(params.get("gamma", 0.)) <= 0:
        raise ValueError("positive TS gamma required")
    if float(params.get("lambda", 1.)) <= 0:
        raise ValueError("positive stability lambda required")
    names = list(trajectory.get("feature_names", []))
    if isinstance(X, pd.DataFrame):
        if list(X.columns) != names or not X.index.equals(frame.index):
            raise ValueError("X feature order or row alignment mismatch")
        X = X.to_numpy(dtype=np.float64, copy=False)
    elif not isinstance(X, np.memmap):
        X = np.asarray(X)
    if X.ndim != 2 or X.dtype != np.float64 or X.shape != (len(frame), len(names)) or not names or len(set(names)) != len(names):
        raise ValueError("aligned float64 X and unique ordered feature schema required")
    design_identity = _validate_design(X, names, trajectory.get("design_sha256"))
    states = _state_rows(frame, horizon)
    if states.row_id.duplicated().any() or not states.observation_time.is_monotonic_increasing:
        raise ValueError("runner must provide unique keys sorted by observation_time")
    t0 = _timestamp(trajectory.get("pretrain_start", trajectory.get("m0_start")))
    origin = _timestamp(trajectory.get("pretrain_end", trajectory.get("m0_end", trajectory.get("S"))))
    end = _timestamp(trajectory.get("end", trajectory.get("score_end")))
    if any(pd.isna(t) for t in (t0, origin, end)) or not t0 < origin < end:
        raise ValueError("explicit pretrain_start < S=pretrain_end < end required")
    split = trajectory.get("split", "walkforward")
    min_batch = int(trajectory.get("min_update_rows", 200))
    if min_batch < 2:
        raise ValueError("minimum update batch must allow both classes")
    lineage = _lineage(trajectory)
    identity = {"arm": arm, "horizon": horizon, "group": group, "frequency": frequency, "family": family,
                "pretrain_start": t0.isoformat(), "pretrain_end": origin.isoformat(), "feature_names": names,
                "params": jsonable({key: value for key, value in params.items() if key != "fit_ram_gib"}),
                "min_update_rows": min_batch}
    eligible_train = (states.observation_time.ge(t0) & states.observation_time.lt(origin) & states.known_at.lt(origin) & states.valid)
    train = np.flatnonzero(eligible_train.to_numpy())
    training_hash = _hash_training(X, states, train, names, design_identity)
    output = Path(output).resolve()
    store = CheckpointStore(output/"checkpoints")
    snapshot, source_store = store.load_latest(), store
    imported = False
    if snapshot is None and trajectory.get("resume_from"):
        source_store = CheckpointStore(trajectory["resume_from"])
        snapshot = source_store.load_latest()
        if snapshot is None:
            raise ValueError("resume source has no committed state")
        imported = True
    if split == "test" and snapshot is None:
        raise ValueError("test requires state_at_B, never new pretrain")
    histories, refs, used_proofs = [], {}, []
    used, version, due_count, start = set(), 0, 1, origin
    counts = {"updated": 0, "converged_noop": 0, "skipped": 0, "no_descent": 0}
    if snapshot:
        state = snapshot["state"]
        if state["identity"] != identity or state["training_hash"] != training_hash or state["lineage"] != lineage:
            raise ValueError("member resume identity/schema/pretrain mismatch")
        _verify_lineage(lineage)
        model = source_store.load_models(snapshot, load_model)["member"]
        proof_ref = state["pretrain_proof"]
        proof = source_store.load_proof(proof_ref)
        if proof["training_hash"] != training_hash:
            raise ValueError("pretrain proof mismatch")
        used.update(proof["row_ids"])
        used_proofs = state["used_proofs"]
        label_history = states.set_index("row_id")
        for reference in used_proofs:
            consumed = source_store.load_proof(reference)
            if used.intersection(consumed["row_ids"]):
                raise ValueError("label applied twice in ledger")
            selected = label_history.reindex(consumed["row_ids"])
            cutoff = _timestamp(consumed["cutoff"])
            if (selected.observation_time.isna().any() or not selected.valid.fillna(False).all()
                    or not selected.observation_time.lt(cutoff).all() or not selected.known_at.lt(cutoff).all()):
                raise ValueError("consumed label history missing or no longer causal on resume")
            if digest(selected.target.to_numpy(float)) != consumed["target_sha256"]:
                raise ValueError("consumed labels changed on resume")
            used.update(consumed["row_ids"])
        version, due_count, start = state["version"], state["next_due_count"], _timestamp(state["covered_until"])
        counts.update(state["update_counts"])
        histories = list(state["history_roots"])
        if imported:
            histories.append(str(source_store.root))
        else:
            refs = state["model_refs"]
            store.tree_store = Path(state["tree_store"])
        # An imported snapshot is immutable: subsequent trees belong to the new store.
    else:
        if not len(train) or states.iloc[train].target.nunique() != 2:
            raise ValueError("individual pretrain needs both mature classes")
        with _lease(resources, _fit_params(params, X, len(train))):
            model = fit_initial(family, _selected(X, train), states.iloc[train].target.to_numpy(float), _weights(frame, train, horizon),
                                pairs=_pairs(frame, train), params=params, runtime=runtime, feature_names=names)
        anchor_pos = _anchor(frame, train, int(params.get("anchor_size", 2000)))
        with _lease(resources, _predict_params(params, family=family, rows=len(anchor_pos),
                                               width=X.shape[1], resources=resources)):
            anchor_probability = model.predict_proba(X[anchor_pos])
        proof = {"source": "pretrain", "row_ids": states.iloc[train].row_id.tolist(), "training_hash": training_hash,
                 "pretrain_end": origin.isoformat(), "anchor_ids": states.iloc[anchor_pos].row_id.tolist(),
                 "sample_weight": _weights(frame, train, horizon).tolist(),
                 "m0_anchor_p": anchor_probability.tolist(),
                 "max_known_at": states.iloc[train].known_at.max().isoformat(),
                 "max_observation_time": states.iloc[train].observation_time.max().isoformat()}
        proof_ref = store.persist_proof(proof)
        used.update(proof["row_ids"])
    position = {value: i for i, value in enumerate(states.row_id)}
    if any(value not in position for value in proof["anchor_ids"]) or not used.issubset(position):
        raise ValueError("resume input lacks anchor/consumed row history")
    if snapshot:
        pending_before = source_store.load_proof(snapshot["state"]["pending_proof"])["row_ids"]
        if not set(pending_before).issubset(position):
            raise ValueError("resume input lost pending row IDs")
    anchor_pos = np.asarray([position[value] for value in proof["anchor_ids"]], dtype=np.int64)
    anchor = X[anchor_pos]
    row_times = states.observation_time.to_numpy(dtype="datetime64[ns]")
    # Due clocks remain S+n*delta; holidays shift execution, not the clock.
    full = trajectory.get("persistence", "full") == "full"
    if not full and snapshot and start < end:
        raise ValueError("trial final-only persistence cannot resume a partial run")
    trial_chunks, buffered_updates = [], []
    trial_directory = output/".trial-oof"
    if not full:
        trial_directory.mkdir(exist_ok=True)
    while start < end:
        scheduled = _next_due(origin, frequency, horizon, due_count)
        execution_index = int(np.searchsorted(row_times, np.datetime64(scheduled), side="left"))
        execution = _timestamp(states.observation_time.iloc[execution_index]) if execution_index < len(states) else end
        # First segment uses freshly fitted model until its first update.
        update_due = execution <= start and execution < end
        updates, consumed_ids, changed = [], [], not refs
        if update_due:
            available = (states.observation_time.ge(t0) & states.observation_time.lt(start) & states.known_at.lt(start)
                         & states.valid & ~states.row_id.isin(used))
            batch_pos = np.flatnonzero(available.to_numpy())
            batch = states.iloc[batch_pos]
            group_rows = frame.iloc[batch_pos][["ticker", "begin"]]
            groups = group_rows.groupby([group_rows.ticker, group_rows.begin.dt.to_period("D" if horizon == "1d" else "W")]).ngroups
            event = {"scheduled_at": scheduled.isoformat(), "cutoff": start.isoformat(), "n_new": len(batch),
                     "n_groups": int(groups), "n_positive": int(batch.target.eq(1).sum()),
                     "max_known_at": jsonable(batch.known_at.max()), "row_ids_sha256": digest(batch.row_id.tolist())}
            if len(batch) < min_batch or batch.target.nunique() != 2:
                event.update(status="skipped", reason="small_batch" if len(batch) < min_batch else "one_class")
            else:
                candidate = model.clone()
                try:
                    with _lease(resources, _fit_params(params, X, len(batch_pos), len(anchor))):
                        diagnostic = candidate.update(_selected(X, batch_pos), batch.target.to_numpy(float), _weights(frame, batch_pos, horizon),
                            pairs=_pairs(frame, batch_pos), anchor=anchor, params=params, runtime=runtime,
                            row_ids=batch.row_id.tolist(), anchor_row_ids=proof["anchor_ids"])
                except Exception as exc:
                    # No candidate/state/consumption is published. Recovery retries
                    # this exact scheduled event from the prior committed state.
                    save_json(output/"failure.json", {**event, "error": type(exc).__name__, "message": str(exc)})
                    raise
                status = diagnostic["status"]
                if status not in ("updated", "converged_noop", "no_descent"):
                    raise ValueError("unknown optimizer outcome")
                event.update(diagnostic)
                if status in ("updated", "converged_noop"):
                    if status == "updated":
                        with _lease(resources, _predict_params(params, family=family, rows=len(anchor),
                                                               width=X.shape[1], resources=resources)):
                            anchor_new = candidate.predict_proba(anchor)
                        delta = anchor_new-np.asarray(proof["m0_anchor_p"])
                        event["m0_anchor_mean_abs_delta"] = float(np.mean(np.abs(delta)))
                        event["m0_anchor_rms_delta"] = float(np.sqrt(np.mean(delta**2)))
                        event["m0_anchor_p95_abs_delta"] = float(np.quantile(np.abs(delta), .95))
                        model, changed, version = candidate, True, version+1
                    consumed_ids = batch.row_id.tolist()
                    used.update(consumed_ids)
                    consumed = store.persist_proof({"row_ids": consumed_ids, "version": version,
                                                    "target_sha256": digest(batch.target.to_numpy(float)),
                                                    "cutoff": start.isoformat(), "status": status})
                    used_proofs = [*used_proofs, consumed]
            counts[event["status"]] += 1
            updates.append(event)
            while _next_due(origin, frequency, horizon, due_count) <= start:
                due_count += 1
            scheduled = _next_due(origin, frequency, horizon, due_count)
            execution_index = int(np.searchsorted(row_times, np.datetime64(scheduled), side="left"))
            execution = _timestamp(states.observation_time.iloc[execution_index]) if execution_index < len(states) else end
        stop = min(end, execution)
        if stop <= start:
            raise ValueError("nonadvancing member calendar")
        lo, hi = np.searchsorted(row_times, [np.datetime64(start), np.datetime64(stop)])
        event_id = "event-"+start.strftime("%Y%m%dT%H%M%S%f")
        rows = []
        if hi > lo:
            selected = X[lo:hi]
            chunk_rows = _predict_chunk_rows(params, family=family, width=selected.shape[1],
                                             rows=len(selected), resources=resources)
            probability_parts = []
            for chunk_start in range(0, len(selected), chunk_rows):
                chunk = selected[chunk_start:chunk_start + chunk_rows]
                with _lease(resources, _predict_params(params, family=family, rows=len(chunk),
                                                       width=chunk.shape[1], resources=resources)):
                    probability_parts.append(model.predict_proba(chunk))
            probabilities = np.concatenate(probability_parts)
            if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
                raise ValueError("invalid member probabilities")
            metadata = frame.iloc[lo:hi][[name for name in ("row_id", "ticker", "begin", "observation_time", "entry_price") if name in frame]].copy()
            metadata["p_up"] = probabilities
            metadata["horizon"], metadata["group"], metadata["arm"] = horizon, group, arm
            metadata["frequency"], metadata["split"] = frequency, split
            metadata["member_version"] = f"{arm}:{frequency}:v{version}"
            metadata["snapshot_id"] = event_id
            metadata["checkpoint_path"] = str(store.events/event_id)
            metadata["fit_cutoff"] = start.isoformat()
            metadata["pretrain_proof"] = proof_ref["path"]
            metadata["pretrain_proof_sha256"] = proof_ref["sha256"]
            hash_columns = ["row_id", "observation_time", "p_up", "member_version"]
            metadata["prediction_hash"] = [digest(dict(zip(hash_columns, values)))
                for values in metadata[hash_columns].itertuples(index=False, name=None)]
            if full:
                rows = metadata.to_dict("records")
            else:
                chunk = trial_directory/f"{len(trial_chunks):06d}.parquet"
                metadata["snapshot_id"], metadata["checkpoint_path"] = None, None
                metadata.to_parquet(chunk, index=False)
                trial_chunks.append(chunk)
        pending = states.loc[states.observation_time.ge(t0) & states.observation_time.lt(stop) & ~states.row_id.isin(used), "row_id"].tolist()
        pending_ref = store.persist_proof({"row_ids": pending, "as_of": stop.isoformat()})
        state = {"event_id": event_id, "event_time": start.isoformat(), "covered_until": stop.isoformat(), "identity": identity,
                 "training_hash": training_hash, "lineage": lineage, "version": version, "next_due_count": due_count,
                 "pretrain_proof": proof_ref, "used_proofs": used_proofs, "pending_proof": pending_ref,
                 "ledger": {"used_count": len(used), "pending_count": len(pending)}, "model_refs": refs,
                 "history_roots": histories, "tree_store": str(store.tree_store), "update_counts": dict(counts)}
        if full:
            store.commit(event_id, state, models={"member": model}, changed_models={"member"} if changed else set(), predictions=rows, updates=updates)
            refs = store.load_event(event_id)["state"]["model_refs"]
            callback = trajectory.get("event_callback")
            if callback is not None:
                callback(store.events/event_id)
        else:
            buffered_updates.extend(updates)
        start = stop
    if not full and trial_chunks:
        final_event = "trial-final"
        state["event_id"] = final_event
        published_event = store.commit(final_event, state, models={"member": model},
                                       prediction_files=trial_chunks, updates=buffered_updates)
        refs = store.load_event(final_event)["state"]["model_refs"]
        cleanup_published_trial(
            output,
            published_event=published_event,
            resources=resources,
            active_workers=0,
            resume_dependency=False,
        )
    final_snapshot = store.load_latest()
    if final_snapshot is None:
        raise ValueError("member has no final checkpoint")
    final_state = dict(final_snapshot["state"])
    final_state["snapshot_id"] = final_snapshot["event_id"]
    final_state["checkpoint_path"] = str(final_snapshot["path"])
    save_json(output/"final_state.json", final_state)
    # A resumed output contains all original chunks, including the prefix
    # published before interruption, not just the newly processed tail.
    result = _read_final(store, origin, end, frame, states)
    result.to_parquet(output/"predictions.parquet", index=False)
    result.attrs["final_state_path"] = str(output/"final_state.json")
    return result


def _member_state(path, horizon):
    from .models import load_model
    event = Path(path).resolve()
    if event.parent.name != "events":
        raise ValueError("exact member event directory required")
    store = CheckpointStore(event.parent.parent)
    raw = json.loads((event/"state.json").read_text(encoding="utf-8"))
    snapshot = store.load_event(raw["event_id"])
    state = snapshot["state"]
    if state["identity"]["horizon"] != horizon:
        raise ValueError("replay horizon mismatch")
    _verify_lineage(state["lineage"])
    proof = store.load_proof(state["pretrain_proof"])
    if (proof["source"] != "pretrain" or proof["training_hash"] != state["training_hash"]
            or _timestamp(proof["pretrain_end"]) != _timestamp(state["identity"]["pretrain_end"])
            or not set(proof["anchor_ids"]).issubset(proof["row_ids"])
            or _timestamp(proof["max_known_at"]) >= _timestamp(proof["pretrain_end"])
            or _timestamp(proof["max_observation_time"]) >= _timestamp(proof["pretrain_end"])):
        raise ValueError("pretrain proof integrity/lineage mismatch")
    model = store.load_models(snapshot, load_model)["member"]
    if model.feature_names != state["identity"]["feature_names"]:
        raise ValueError("member feature order integrity mismatch")
    return store, snapshot, state, proof, model


def save_ensemble_state(directory, *, member_snapshots, meta, arm, horizon, group):
    """Bind independent exact member snapshots and one frozen meta pipeline."""
    directory = Path(directory).resolve()
    validate_arm(arm, group, horizon)
    if tuple(meta.columns) != tuple(f"p_{name}" for name in member_snapshots):
        raise ValueError("ensemble member order differs from meta columns")
    records, common, cutoffs, raw_names = {}, None, [], None
    schemas, teachers, intervals = set(), set(), []
    for name, path in member_snapshots.items():
        _, _, state, proof, _ = _member_state(path, horizon)
        if state["identity"]["arm"] != arm or state["identity"]["group"] != group:
            raise ValueError("ensemble cannot mix arms/groups")
        schemas.add(tuple(state["identity"]["feature_names"]))
        teachers.add(state["lineage"].get("teacher_version"))
        intervals.append((_timestamp(state["event_time"]), _timestamp(state["covered_until"])))
        schema = state["lineage"].get("raw_feature_names")
        if raw_names is not None and schema != raw_names:
            raise ValueError("raw feature schema differs across members")
        raw_names = schema
        ids = set(proof["row_ids"])
        common = ids if common is None else common & ids
        cutoffs.append(_timestamp(state["identity"]["pretrain_end"]))
        event = Path(path).resolve()
        records[name] = {"path": str(event), "manifest_sha256": file_digest(event/"manifest.json")}
    if not common or not raw_names:
        raise ValueError("ensemble requires common pretrain donor rows and raw schema")
    if len(schemas) != 1 or len(teachers) != 1:
        raise ValueError("same arm requires the same teacher and feature schema")
    valid_start = max(start for start, _ in intervals)
    valid_end = min(end for _, end in intervals)
    if valid_start >= valid_end:
        raise ValueError("member snapshots have no common inference interval")
    directory.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".ensemble-", dir=directory.parent))
    try:
        save_meta(meta, temporary/"meta.json")
        payload = {"format": "stage4-static-ensemble-v2", "arm": arm, "horizon": horizon, "group": group,
                   "members": records, "meta_sha256": file_digest(temporary/"meta.json"), "feature_names": raw_names,
                   "pretrain_end": min(cutoffs).isoformat(), "pretrain_row_ids": sorted(common),
                   "valid_from": valid_start.isoformat(), "valid_until": valid_end.isoformat()}
        payload["snapshot_id"] = digest(payload)
        save_json(temporary/"ensemble.json", {"state": payload, "sha256": digest(payload)})
        if directory.exists():
            existing = load_state(directory, horizon=horizon)
            if existing["snapshot_id"] != payload["snapshot_id"]:
                raise ValueError("ensemble snapshot already exists with different state")
        else:
            os.replace(temporary, directory)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return {"snapshot_id": payload["snapshot_id"], "checkpoint_path": str(directory), "model_version": payload["snapshot_id"]}


def _raw_predictor(state, model):
    from .data_features import Preprocessor
    from .teachers import TeacherPair
    lineage = state["lineage"]
    if not all(name in lineage for name in ("teacher_path", "preprocessor_path", "raw_feature_names")):
        raise ValueError("raw replay needs frozen teacher/preprocessor lineage")
    transform, teacher = Preprocessor.load(lineage["preprocessor_path"]), TeacherPair.load(lineage["teacher_path"])
    if teacher.metadata["identity"] != lineage["teacher_version"] or list(transform.feature_names) != model.feature_names:
        raise ValueError("replay schema/teacher identity mismatch")
    def predict(rows):
        if not set(lineage["raw_feature_names"]).issubset(rows):
            raise ValueError("raw replay predictor missing")
        parts = []
        for start in range(0, len(rows), 8192):
            raw_chunk = rows.iloc[start:start + 8192]
            matrix = transform.transform(teacher.augment(raw_chunk, state["identity"]["family"]))
            parts.append(model.predict_proba(matrix))
        return np.concatenate(parts) if parts else np.empty(0, dtype=float)
    return predict


def load_state(state_dir, *, horizon):
    """Preserved raw replay API for exact member or static ensemble snapshots."""
    directory = Path(state_dir).resolve()
    if (directory/"ensemble.json").is_file():
        outer = json.loads((directory/"ensemble.json").read_text(encoding="utf-8"))
        payload = outer["state"]
        if digest(payload) != outer["sha256"] or payload["horizon"] != horizon or file_digest(directory/"meta.json") != payload["meta_sha256"]:
            raise ValueError("ensemble integrity/horizon mismatch")
        if payload["format"] != "stage4-static-ensemble-v2":
            raise ValueError("unsupported ensemble state format")
        predictors = {}
        for name, reference in payload["members"].items():
            event = Path(reference["path"])
            if file_digest(event/"manifest.json") != reference["manifest_sha256"]:
                raise ValueError("ensemble member manifest integrity mismatch")
            _, _, state, _, model = _member_state(event, horizon)
            predictors[f"p_{name}"] = _raw_predictor(state, model)
        meta = load_meta(directory/"meta.json")
        def predict_fn(rows):
            table = pd.DataFrame({name: predict(rows) for name, predict in predictors.items()})
            return meta_predict(meta, table)
        return {"predict_fn": predict_fn, "feature_names": payload["feature_names"], "model_version": payload["snapshot_id"],
                "snapshot_id": payload["snapshot_id"], "family": state["identity"]["family"],
                "pretrain_end": payload["pretrain_end"], "pretrain_row_ids": payload["pretrain_row_ids"],
                "background_cutoff": payload["pretrain_end"], "background_row_ids": payload["pretrain_row_ids"],
                "valid_from": payload["valid_from"], "valid_until": payload["valid_until"]}
    _, snapshot, state, proof, model = _member_state(directory, horizon)
    return {"predict_fn": _raw_predictor(state, model), "feature_names": state["lineage"]["raw_feature_names"],
            "model_version": f"{state['identity']['arm']}:{state['identity']['frequency']}:v{state['version']}",
            "snapshot_id": snapshot["event_id"], "family": state["identity"]["family"],
            "pretrain_end": state["identity"]["pretrain_end"], "pretrain_row_ids": proof["row_ids"],
            "pretrain_proof": state["pretrain_proof"],
            "pretrain_sample_weight": proof["sample_weight"]}
