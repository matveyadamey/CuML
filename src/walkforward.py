"""Calendar-block experiments, distinct from baseline's online scheduler.

Corrected protocol: mature labels, causal cleaner, team label weights and features.
No training is performed by preflight. All native fits require an explicit caller.
"""
import hashlib
import json
import time
import traceback
import uuid
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import average_precision_score

from .anomalies import CLEAN_FEATURES, AnomalyCleaner
from .data import evaluable_mask, feature_columns, normalize_timestamp, target_column, trainable_mask
from .labels import sha256
from .metrics import compute_metrics
from .online import APPEND_DROP
from .pretrain import label_weights, model_features, pretrain
from .profit import evaluate_profit, settle
from .tracking import RUNS_DIR, jsonable, log_run
from .validation import prediction_frame

PROTOCOL_ID = "calendar-block-v2-mature-causal-cleaner-team-weights"
# Override the entire upstream default bundle explicitly; this protocol's
# l2=3/random_strength=1 differs from current baseline l2=10/random_strength=2.
EXPERIMENT_PARAMS = {
    "iterations": 300, "depth": 6, "learning_rate": 0.05,
    "l2_leaf_reg": 3, "bootstrap_type": "Bayesian", "bagging_temperature": 1,
    "subsample": None, "random_strength": 1, "loss_function": "Logloss",
    "random_seed": 42, "thread_count": 16, "allow_writing_files": False,
    "verbose": False, "task_type": "CPU",
}


def save_json(path: Path, value: object) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(jsonable(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def content_sha(value: object) -> str:
    return hashlib.sha256(json.dumps(jsonable(value), sort_keys=True, allow_nan=False).encode()).hexdigest()


def source_provenance(config: dict) -> dict:
    root = Path(__file__).resolve().parents[1]
    names = ["src/walkforward.py", "src/experiment_search.py", "scripts/run_experiments.py",
             "src/features.py", "src/anomalies.py", "src/data.py", "src/labels.py",
             "src/pretrain.py", "src/validation.py", "src/metrics.py", "src/profit.py", "src/tracking.py"]
    names.extend(["src/pipeline.py", "src/online.py", "requirements.txt"])
    hashes = {name: sha256(root / name) for name in names if (root / name).is_file()}
    return {"module_sha256": hashes, "source_bundle_sha256": content_sha(hashes), "config_sha256": content_sha(config)}


def model_params(overrides: dict | None = None) -> dict:
    p = {**EXPERIMENT_PARAMS, **(overrides or {})}
    # Explicit None neutralizes pretrain's Bernoulli subsample default when
    # selecting Bayesian bootstrap; CatBoost omits unset constructor parameters.
    if p["task_type"] not in ("CPU", "GPU"):
        raise ValueError("task_type must be CPU or GPU")
    if p["iterations"] <= 0 or p["thread_count"] <= 0:
        raise ValueError("iterations and thread_count must be positive")
    return p


def append_params(base: dict, continuation: dict) -> dict:
    return {**{k: v for k, v in {**base, **continuation}.items() if k not in APPEND_DROP},
            "task_type": "CPU", "use_best_model": False}


def block_edges(blocks: int) -> list[pd.Timestamp]:
    if blocks not in (6, 12):
        raise ValueError("blocks must be 6 or 12")
    return [pd.Timestamp(year=y, month=1, day=1) for y in range(2011, 2024, 12 // blocks)]


def check_config(config: dict) -> dict:
    if "final_blocks" in config:
        raise ValueError("one blocks setting must govern both selection and final trajectory")
    cfg = {"horizons": ["1d", "1w"], "blocks": [6, 12], "modes": ["frozen", "refit", "continue"],
           "start": "2023-01-01", "end": "2025-01-01", "protocol_id": PROTOCOL_ID,
           "evidence_kind": "current", "trading_policy": {}, **config}
    if not cfg["horizons"] or any(h not in ("1d", "1w") for h in cfg["horizons"]):
        raise ValueError("horizons must contain 1d and/or 1w")
    if isinstance(cfg["blocks"], int):
        cfg["blocks"] = [cfg["blocks"]]
    if not cfg["blocks"] or len(set(cfg["blocks"])) != len(cfg["blocks"]):
        raise ValueError("blocks must be unique")
    for n in cfg["blocks"]:
        block_edges(n)
    if not cfg["modes"] or any(m not in ("frozen", "refit", "continue") for m in cfg["modes"]):
        raise ValueError("unknown mode")
    if normalize_timestamp(cfg["start"]) != pd.Timestamp("2023-01-01") or normalize_timestamp(cfg["end"]) != pd.Timestamp("2025-01-01"):
        raise ValueError("experiments use train cutoff 2023 and validation [2023,2025); no test")
    if cfg["evidence_kind"] not in ("current", "smoke"):
        raise ValueError("training evidence_kind must be current or smoke")
    if cfg.get("family") == "optuna" and (not isinstance(cfg.get("trials", 20), int) or cfg.get("trials", 20) < 1):
        raise ValueError("Optuna trials must be a positive integer")
    if cfg.get("family") == "auc" and "candidates" in cfg:
        candidates = cfg["candidates"]
        if not candidates or any(len(c) != 2 or any(not isinstance(v, int) or v <= 0 for v in c) for c in candidates):
            raise ValueError("AUC candidates must be positive iterations/depth pairs")
    model_params(cfg.get("model_params"))
    if cfg.get("family") in ("auc", "optuna") and cfg.get("model_params", {}).get("task_type", "CPU") != "CPU":
        raise ValueError("AUC/Optuna searches require CPU")
    settle(pd.DataFrame(columns=["p_up", "entry_price", "exit_price", "exit_time"]), **cfg["trading_policy"])
    return cfg


def mature_rows(data: pd.DataFrame, cutoff, horizon: str, *, previous=None) -> pd.DataFrame:
    known = trainable_mask(data, pd.Timestamp(cutoff), horizon)
    known &= data["observation_time"] >= pd.Timestamp("2011-01-01")
    # Observations at a calendar boundary belong to the next prediction block.
    known &= data["observation_time"] < pd.Timestamp(cutoff)
    if previous is not None:
        prev = trainable_mask(data, pd.Timestamp(previous), horizon) & (data["observation_time"] < pd.Timestamp(previous))
        known &= ~prev
    return data.loc[known]


def fit_cleaner(train: pd.DataFrame) -> AnomalyCleaner:
    if train.empty:
        raise ValueError("empty mature training block")
    return AnomalyCleaner([c for c in CLEAN_FEATURES if c in train]).fit(train)


def prepare_experiment(config: dict, data_path) -> tuple[pd.DataFrame, list[str], dict]:
    cfg = check_config(config)
    from .pipeline import load
    from .features import prepare_features
    path = Path(data_path).resolve()
    data, stored = load(path, cfg["horizons"], pd.Timestamp(cfg["end"]))
    base = feature_columns(data)
    data, added = prepare_features(data)
    feats = list(dict.fromkeys(base + added))
    if not feats:
        raise ValueError("no usable features")
    candidates = {}
    for horizon in cfg["horizons"]:
        candidates[horizon] = {}
        for n in cfg["blocks"]:
            edges = block_edges(n)
            folds = []
            for lo, hi in zip(edges[1:-1], edges[2:]):
                train = mature_rows(data, lo, horizon)
                chunk = data[(data["observation_time"] >= lo) & (data["observation_time"] < hi)]
                if train[target_column(horizon)].nunique() < 2 or chunk.empty:
                    raise ValueError(f"{horizon}/{n}/{lo}: training requires both classes and nonempty evaluation")
                folds.append({"cutoff": lo, "end": hi, "mature_train_rows": len(train), "prediction_rows": len(chunk),
                              "eligible_rows": int(evaluable_mask(chunk, horizon, now=hi).sum())})
            candidates[horizon][str(n)] = folds
        train = mature_rows(data, cfg["start"], horizon)
        if train[target_column(horizon)].nunique() < 2:
            raise ValueError(f"{horizon}: final fit needs both classes")
        val = data[(data["observation_time"] >= pd.Timestamp(cfg["start"])) & (data["observation_time"] < pd.Timestamp(cfg["end"]))]
        if val.empty:
            raise ValueError("empty validation period")
    manifest = {"protocol_id": cfg["protocol_id"], "config": cfg, "input": str(path), "input_sha256": sha256(path),
                "features": feats, "regenerated_stored_targets": stored, "candidate_folds": candidates,
                "preprocessing_policy": {"refit": "mature past each fit", "continue": "immutable first mature block", "frozen": "mature train cutoff"},
                "weighting": "team label_weights ticker/day or ticker/week normalized mean1", "training_performed": False,
                "training_attempted": False, "fit_count": 0, "fit_attempt_count": 0,
                **source_provenance(cfg)}
    return data, feats, manifest


def preflight(config: dict, data_path) -> dict:
    return {**prepare_experiment(config, data_path)[2], "status": "preflight_only_no_training"}


def create_output(output_dir) -> Path:
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=False)
    save_json(root / "lifecycle.json", {"status": "running", "phase": "initialization", "run_id": uuid.uuid4().hex,
                                      "training_attempted": False, "training_performed": False, "fit_count": 0, "fit_attempt_count": 0})
    return root


def lifecycle(root: Path, status: str, phase: str, **extra) -> None:
    old = json.loads((root / "lifecycle.json").read_text(encoding="utf-8"))
    save_json(root / "lifecycle.json", {**old, "status": status, "phase": phase, **extra})


def training_progress(root: Path, *, phase: str, completed: bool) -> None:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    count = manifest.get("fit_count", 0) + int(completed)
    facts = {"training_attempted": True, "training_performed": True if count else None,
             "fit_count": count, "fit_attempt_count": manifest.get("fit_attempt_count", 0) + int(not completed)}
    # None means native fitting was entered, but no successful return proves its
    # outcome yet. A later failure must not claim that no training occurred.
    save_json(root / "manifest.json", {**manifest, **facts, "status": "running", "phase": phase})
    lifecycle(root, "running", phase, **facts)


def log_failure(root: Path, config: dict, error: BaseException, *, runs_dir=RUNS_DIR, phase=None) -> None:
    state = json.loads((root / "lifecycle.json").read_text(encoding="utf-8"))
    facts = {k: state.get(k, False if k.startswith("training_") else 0)
             for k in ("training_attempted", "training_performed", "fit_count", "fit_attempt_count")}
    details = {"status": "failed", "phase": phase or state["phase"], "error": str(error), "traceback": traceback.format_exc(), **facts}
    lifecycle(root, **details)
    if (root / "manifest.json").is_file():
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        save_json(root / "manifest.json", {**manifest, **details})
    horizons = [h for h in config.get("horizons", ["1d", "1w"]) if h in ("1d", "1w")] or ["1d"]
    for h in horizons:
        log_run("catboost", h, "cv", {"roc_auc": None, "average_precision": None}, params={}, runs_dir=runs_dir,
                tags=["block-experiment", "failed"], extra={**details, "run_id": state["run_id"], "variant": config.get("family", "compare") + "_failed",
                "evidence_kind": config.get("evidence_kind", "current"), "protocol_id": config.get("protocol_id", PROTOCOL_ID), "artifact_dir": str(root)})


@dataclass
class StepModel:
    model: CatBoostClassifier
    features: list[str]
    horizon: str
    params: dict
    cleaner: AnomalyCleaner
    cleaner_cutoff: pd.Timestamp
    cutoff: pd.Timestamp
    events: list[dict] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(model_features(self.cleaner.transform(frame), self.features))[:, 1]

    def event(self, train: pd.DataFrame, action: str, applied_params: dict, elapsed: float) -> None:
        self.events.append({"action": action, "cutoff": self.cutoff, "used_rows": len(train),
                            "max_known_at": train[f"target_known_at_{self.horizon}"].max(),
                            "tree_count": self.model.tree_count_, "params": applied_params, "duration_sec": elapsed,
                            "cleaner_cutoff": self.cleaner_cutoff, "preprocessing_sha256": content_sha(self.cleaner.to_dict())})
        if action == "append":
            self.metadata["train_end"] = max(pd.Timestamp(self.metadata["train_end"]), train["begin"].max()).isoformat()
            self.metadata["n_rows"] += len(train)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(path), format="cbm")
        save_json(path.with_suffix(".json"), {**self.metadata, "format_version": 1, "model_type": "CatBoostClassifier",
                  "horizon": self.horizon, "features": self.features, "params": self.params,
                  "effective_model_params": self.model.get_all_params(), "preprocessing": self.cleaner.to_dict(),
                  "preprocessing_sha256": content_sha(self.cleaner.to_dict()), "cleaner_cutoff": self.cleaner_cutoff,
                  "fit_cutoff": self.cutoff, "tree_count": self.model.tree_count_, "training_events": self.events, "cv": None})
        return path


def fit_initial(train, features, horizon, params, cutoff, directory, metadata, *, progress=None) -> StepModel:
    started = time.perf_counter()
    cleaner = fit_cleaner(train)
    if progress:
        progress(phase=f"{directory}/pretrain", completed=False)
    path = pretrain(cleaner.transform(train), horizon, params, directory, features=features, cv_folds=None)
    if progress:
        progress(phase=f"{directory}/pretrain", completed=True)
    model = CatBoostClassifier().load_model(str(path), format="cbm")
    original = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    state = StepModel(model, features, horizon, original["params"], cleaner, pd.Timestamp(cutoff), pd.Timestamp(cutoff), metadata={**original, **metadata})
    state.event(train, "pretrain", state.params, time.perf_counter() - started)
    state.save(path)
    return state


def append_block(state, train, cutoff, continuation, *, progress=None) -> None:
    if train.empty or train[target_column(state.horizon)].nunique() < 2:
        raise ValueError("continuation block needs newly mature rows of both classes")
    started = time.perf_counter()
    params = append_params(state.params, continuation)
    clean = state.cleaner.transform(train).sort_values("begin", kind="stable")
    model = CatBoostClassifier(**params)
    if progress:
        progress(phase=f"{state.horizon}/append/{cutoff}", completed=False)
    model.fit(Pool(model_features(clean, state.features), clean[target_column(state.horizon)].astype(int),
                   weight=label_weights(clean, state.horizon)), init_model=state.model)
    if progress:
        progress(phase=f"{state.horizon}/append/{cutoff}", completed=True)
    state.model, state.cutoff = model, pd.Timestamp(cutoff)
    state.event(train, "append", params, time.perf_counter() - started)


def predict_interval(state, data, lo, hi, horizon):
    chunk = data[(data["observation_time"] >= lo) & (data["observation_time"] < hi)]
    if chunk.empty:
        raise ValueError(f"empty prediction interval [{lo}, {hi})")
    return prediction_frame(chunk, state.predict(chunk), horizon, lo, evaluable_mask(chunk, horizon, now=hi))


def evaluate_predictions(preds: pd.DataFrame, policy: dict) -> tuple[pd.DataFrame, dict]:
    eligible = preds["eligible"].astype(bool)
    y, p = preds.loc[eligible, "target"].to_numpy(float), preds.loc[eligible, "p_up"].to_numpy(float)
    trades, profit = evaluate_profit(preds, policy)
    ap = float(average_precision_score(y, p)) if len(y) and len(np.unique(y)) == 2 else None
    return trades, {**profit, **compute_metrics(y, p), "average_precision": ap}


def cross_validate(data, features, horizon, mode, blocks, params, continuation, directory, metadata, *, fold_callback=None, progress=None):
    directory.mkdir(parents=True, exist_ok=True)
    edges = block_edges(blocks)
    state, previous, predictions, folds, all_events = None, None, [], [], []
    for number, (lo, hi) in enumerate(zip(edges[1:-1], edges[2:])):
        started = time.perf_counter()
        if state is None or mode == "refit":
            state = fit_initial(mature_rows(data, lo, horizon), features, horizon, params, lo, directory / f"fold_{number}", metadata, progress=progress)
            all_events.extend(state.events)
        elif mode == "continue":
            append_block(state, mature_rows(data, lo, horizon, previous=previous), lo, continuation, progress=progress)
            all_events.append(state.events[-1])
        preds = predict_interval(state, data, lo, hi, horizon)
        predictions.append(preds)
        fold = {"number": number, "start": lo, "end": hi, "metrics": evaluate_predictions(preds, metadata.get("trading_policy", {}))[1],
                "tree_count": state.model.tree_count_, "duration_sec": time.perf_counter() - started}
        folds.append(fold)
        save_json(directory / "folds.json", folds)
        save_json(directory / "training_events.json", all_events)
        if fold_callback:
            fold_callback(folds)
        previous = lo
    pooled = pd.concat(predictions, ignore_index=True)
    pooled.to_parquet(directory / "predictions.parquet", index=False)
    state.save(directory / "last_cv.cbm")
    return pooled, folds, all_events


def final_fit(data, features, horizon, mode, blocks, params, continuation, directory, metadata, *, progress=None):
    cutoff = pd.Timestamp("2023-01-01")
    if mode != "continue":
        return fit_initial(mature_rows(data, cutoff, horizon), features, horizon, params, cutoff, directory, metadata, progress=progress)
    edges = block_edges(blocks)
    state = fit_initial(mature_rows(data, edges[1], horizon), features, horizon, params, edges[1], directory / "initial", metadata, progress=progress)
    for previous, now in zip(edges[1:-1], edges[2:]):
        append_block(state, mature_rows(data, now, horizon, previous=previous), now, continuation, progress=progress)
    return state


def save_evaluation(root, preds, horizon, split, variant, manifest, *, runs_dir, started, state=None, extra=None):
    root.mkdir(parents=True, exist_ok=True)
    trades, metrics = evaluate_predictions(preds, manifest["config"]["trading_policy"])
    preds.to_parquet(root / "predictions.parquet", index=False)
    trades.to_parquet(root / "trades.parquet", index=False)
    save_json(root / "metrics.json", metrics)
    info = {"status": "completed", "evidence_kind": manifest["config"]["evidence_kind"], "variant": variant,
            "protocol_id": manifest["protocol_id"], "run_id": manifest["run_id"], "artifact_dir": str(root),
            "source_bundle_sha256": manifest["source_bundle_sha256"], "config_sha256": manifest["config_sha256"], **(extra or {})}
    params = {}
    if state:
        params = state.model.get_all_params()
        info.update({"tree_count": state.model.tree_count_, "base_params": state.params, "training_events": state.events,
                     "preprocessing": {"cleaner_cutoff": state.cleaner_cutoff, "sha256": content_sha(state.cleaner.to_dict())}})
    elif (root / "last_cv.json").is_file():
        checkpoint = json.loads((root / "last_cv.json").read_text(encoding="utf-8"))
        params = checkpoint["effective_model_params"]
        info.update({"tree_count": checkpoint["tree_count"], "base_params": checkpoint["params"],
                     "preprocessing": {"cleaner_cutoff": checkpoint["cleaner_cutoff"], "sha256": checkpoint["preprocessing_sha256"]}})
    folds = info.get("folds", [])
    if folds:
        info["scored_interval"] = {"start": folds[0]["start"], "end": folds[-1]["end"], "fold_count": len(folds)}
    log_run("catboost", horizon, split, metrics, params=params, data_version=manifest["input_sha256"],
            features=manifest["features"], tags=["block-experiment", info["evidence_kind"]], extra=info,
            duration_sec=time.perf_counter() - started, runs_dir=runs_dir)
    return metrics


def run(config: dict, data_path, output_dir, *, runs_dir=RUNS_DIR, _reserved=False) -> Path:
    root = Path(output_dir).resolve() if _reserved else create_output(output_dir)
    started = time.perf_counter()
    try:
        data, feats, manifest = prepare_experiment(config, data_path)
        cfg = manifest["config"]
        manifest["run_id"] = json.loads((root / "lifecycle.json").read_text())["run_id"]
        save_json(root / "manifest.json", manifest)
        progress = partial(training_progress, root)
        params = model_params(cfg.get("model_params"))
        continuation = {"iterations": 50, "learning_rate": 0.05, **cfg.get("continuation_params", {})}
        cases = []
        for h in cfg["horizons"]:
            for mode in cfg["modes"]:
                # Frozen is one case per horizon, not a duplicate for every block grid.
                for blocks in ([cfg["blocks"][0]] if mode == "frozen" else cfg["blocks"]):
                    variant = "compare_" + mode + ("" if mode == "frozen" else f"_{blocks}")
                    lifecycle(root, "running", variant, horizon=h)
                    case = root / h / variant
                    meta = {"protocol_id": cfg["protocol_id"], "blocks": blocks, "mode": mode, "trading_policy": cfg["trading_policy"]}
                    cv_started = time.perf_counter()
                    cv, folds, events = cross_validate(data, feats, h, mode, blocks, params, continuation, case / "cv", meta, progress=progress)
                    cv_metrics = save_evaluation(case / "cv", cv, h, "cv", variant, manifest, runs_dir=runs_dir, started=cv_started,
                                                 extra={"folds": folds, "training_events": events, "blocks": blocks})
                    final_started = time.perf_counter()
                    state = final_fit(data, feats, h, mode, blocks, params, continuation, case / "fit", meta, progress=progress)
                    state.save(case / "final.cbm")
                    val = predict_interval(state, data, pd.Timestamp(cfg["start"]), pd.Timestamp(cfg["end"]), h)
                    val_metrics = save_evaluation(case / "val", val, h, "val", variant, manifest, runs_dir=runs_dir, started=final_started, state=state,
                                                  extra={"blocks": blocks, "selection_trajectory": meta, "final_trajectory": meta})
                    cases.append({"horizon": h, "variant": variant, "cv": cv_metrics, "val": val_metrics})
                    save_json(root / "results.json", cases)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        manifest["status"] = "completed"
        save_json(root / "manifest.json", manifest)
        lifecycle(root, "completed", "finished", duration_sec=time.perf_counter() - started)
        return root
    except Exception as error:
        log_failure(root, config, error, runs_dir=runs_dir)
        raise
