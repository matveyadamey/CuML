"""AUC complexity selection, persisted AP studies and quarantined historical import."""
import json
import math
import time
import traceback
from functools import partial
from pathlib import Path

from .tracking import RUNS_DIR, jsonable, log_run
from .walkforward import (block_edges, create_output, cross_validate, evaluate_predictions,
                          final_fit, lifecycle, log_failure, model_params, predict_interval,
                          prepare_experiment, save_evaluation, save_json, training_progress)
from .labels import sha256
import pandas as pd

AUC_CANDIDATES = [(25, 6), (50, 6), (100, 6), (300, 6), (100, 4), (300, 8)]


def select_auc(candidates: list[dict], tolerance: float = .001) -> int:
    valid = [(i, c) for i, c in enumerate(candidates) if c["cv"].get("roc_auc") is not None and math.isfinite(c["cv"]["roc_auc"])]
    if not valid:
        raise ValueError("no finite pooled CV ROC-AUC candidate")
    best = max(c["cv"]["roc_auc"] for _, c in valid)
    return min((i for i, c in valid if c["cv"]["roc_auc"] >= best - tolerance),
               key=lambda i: (candidates[i]["iterations"], candidates[i]["depth"], i))


def trial_parameters(sampled: dict, cfg: dict) -> tuple[dict, dict]:
    base = model_params({**cfg.get("model_params", {}), "iterations": sampled["base_iterations"],
                         "depth": sampled["base_depth"], "learning_rate": sampled["base_lr"]})
    return base, {"iterations": sampled["continue_trees"], "learning_rate": sampled["continue_lr"]}


def trial_record(trial) -> dict:
    return {"number": trial.number, "state": trial.state.name, "params": trial.params, "value": trial.value,
            "objective": "average_precision", "start": trial.datetime_start, "end": trial.datetime_complete,
            "duration_sec": trial.duration.total_seconds() if trial.duration else None, **trial.user_attrs}


def optimize_horizon(data, features, horizon, cfg, directory, manifest, *, runs_dir=RUNS_DIR, queued_trials=None, progress=None):
    # Lazy dependency: importing this module and CLI preflight never imports Optuna.
    import optuna
    directory.mkdir(parents=True, exist_ok=False)
    if len(cfg["blocks"]) != 1:
        raise ValueError("each persisted study has exactly one block trajectory")
    blocks = cfg["blocks"][0]
    study = optuna.create_study(study_name=f"continue_ap_{horizon}_{blocks}", direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42),
                                storage=f"sqlite:///{(directory / 'study.sqlite3').as_posix()}", load_if_exists=False)
    study.set_user_attr("objective", "average_precision")
    study.set_user_attr("protocol_id", cfg.get("protocol_id"))
    study.set_user_attr("blocks", blocks)
    study.set_user_attr("selection_final_same_trajectory", True)
    if queued_trials:
        for params in queued_trials:
            study.enqueue_trial(params)

    def objective(trial):
        fold_records = []
        trial.set_user_attr("blocks", blocks)
        trial.set_user_attr("folds", [])
        trial.set_user_attr("artifact_dir", str(directory / f"trial_{trial.number}"))
        try:
            sampled = {"base_iterations": trial.suggest_int("base_iterations", 10, 200),
                       "base_depth": trial.suggest_int("base_depth", 3, 7),
                       "base_lr": trial.suggest_float("base_lr", .02, .2, log=True),
                       "continue_trees": trial.suggest_int("continue_trees", 10, 100),
                       "continue_lr": trial.suggest_float("continue_lr", .01, .1, log=True)}
            params, continuation = trial_parameters(sampled, cfg)
            trial.set_user_attr("effective_base_params", jsonable(params))
            trial.set_user_attr("continuation_params", continuation)

            def remember(folds):
                fold_records[:] = folds
                trial.set_user_attr("folds", jsonable(folds))

            preds, folds, events = cross_validate(data, features, horizon, "continue", blocks, params, continuation,
                                                   directory / f"trial_{trial.number}", cfg, fold_callback=remember, progress=progress)
            checkpoint = json.loads((directory / f"trial_{trial.number}" / "last_cv.json").read_text(encoding="utf-8"))
            trial.set_user_attr("effective_model_params", checkpoint["effective_model_params"])
            trial.set_user_attr("tree_count", checkpoint["tree_count"])
            trial.set_user_attr("preprocessing", {"cleaner_cutoff": checkpoint["cleaner_cutoff"], "sha256": checkpoint["preprocessing_sha256"]})
            trial.set_user_attr("scored_interval", jsonable({"start": folds[0]["start"], "end": folds[-1]["end"], "fold_count": len(folds)}))
            metrics = evaluate_predictions(preds, cfg.get("trading_policy", {}))[1]
            score = metrics["average_precision"]
            if score is None or not math.isfinite(score):
                raise ValueError("undefined pooled average_precision objective")
            trial.set_user_attr("metrics", jsonable(metrics))
            trial.set_user_attr("training_events", jsonable(events))
            return score
        except Exception as error:
            trial.set_user_attr("folds", jsonable(fold_records))
            trial.set_user_attr("error", str(error))
            trial.set_user_attr("traceback", traceback.format_exc())
            raise

    def publish(study, trial):
        records = [trial_record(t) for t in study.trials]
        save_json(directory / "trials.json", records)
        record = trial_record(trial)
        save_json(directory / f"trial_{trial.number}.json", record)
        if manifest.get("run_id"):
            completed = trial.state.name == "COMPLETE"
            log_run("catboost", horizon, "cv", trial.user_attrs.get("metrics", {"roc_auc": None, "average_precision": None}),
                    params=trial.user_attrs.get("effective_model_params", trial.user_attrs.get("effective_base_params", {})), data_version=manifest["input_sha256"], features=features,
                    tags=["block-experiment", "optuna", cfg["evidence_kind"]], duration_sec=record["duration_sec"], runs_dir=runs_dir,
                    extra={"status": "completed" if completed else "failed", "evidence_kind": cfg["evidence_kind"],
                           "variant": f"optuna_{blocks}_trial_{trial.number}", "protocol_id": cfg["protocol_id"], "run_id": manifest["run_id"],
                           "study_db": str(directory / "study.sqlite3"), "source_bundle_sha256": manifest["source_bundle_sha256"],
                           "config_sha256": manifest["config_sha256"], **record})
    study.optimize(objective, n_trials=int(cfg.get("trials", 20)), n_jobs=1, catch=(Exception,), callbacks=[publish])
    # Persist an empty ledger too if the caller requests zero trials (rejected by run_search).
    save_json(directory / "trials.json", [trial_record(t) for t in study.trials])
    return study


def run_search(config: dict, data_path, output_dir, *, runs_dir=RUNS_DIR, _reserved=False) -> Path:
    root = Path(output_dir).resolve() if _reserved else create_output(output_dir)
    started = time.perf_counter()
    try:
        family = config.get("family")
        if family not in ("auc", "optuna"):
            raise ValueError("search family must be auc or optuna")
        if int(config.get("trials", 20)) < 1:
            raise ValueError("trials must be positive")
        data, feats, manifest = prepare_experiment(config, data_path)
        cfg = manifest["config"]
        manifest["run_id"] = json.loads((root / "lifecycle.json").read_text())["run_id"]
        manifest["objective"] = "roc_auc" if family == "auc" else "average_precision"
        save_json(root / "manifest.json", manifest)
        progress = partial(training_progress, root)
        results = []
        for h in cfg["horizons"]:
            for blocks in cfg["blocks"]:
                directory = root / h / f"{family}_{blocks}"
                lifecycle(root, "running", f"{family}_{blocks}", horizon=h)
                if family == "auc":
                    candidates = []
                    for i, (iterations, depth) in enumerate(cfg.get("candidates", AUC_CANDIDATES)):
                        candidate_started = time.perf_counter()
                        params = model_params({**cfg.get("model_params", {}), "iterations": iterations, "depth": depth, "learning_rate": .05})
                        candidate_dir = directory / f"candidate_{i}"
                        try:
                            cv, folds, events = cross_validate(data, feats, h, "refit", blocks, params, {}, candidate_dir,
                                                                {**cfg, "blocks": blocks}, progress=progress)
                            metrics = save_evaluation(candidate_dir, cv, h, "cv", f"auc_{blocks}_{iterations}_d{depth}", manifest,
                                                      runs_dir=runs_dir, started=candidate_started,
                                                      extra={"params": params, "folds": folds, "training_events": events, "blocks": blocks})
                            candidates.append({"iterations": iterations, "depth": depth, "cv": metrics, "folds": folds, "status": "completed"})
                        except Exception as error:
                            candidates.append({"iterations": iterations, "depth": depth, "cv": {"roc_auc": None}, "status": "failed", "error": str(error)})
                            log_run("catboost", h, "cv", {"roc_auc": None, "average_precision": None}, params=params,
                                    runs_dir=runs_dir, data_version=manifest["input_sha256"], features=feats, duration_sec=time.perf_counter() - candidate_started,
                                    extra={"status": "failed", "evidence_kind": cfg["evidence_kind"], "variant": f"auc_{blocks}_{iterations}_d{depth}",
                                           "run_id": manifest["run_id"], "protocol_id": cfg["protocol_id"], "error": str(error), "artifact_dir": str(candidate_dir)})
                        save_json(directory / "candidates.json", candidates)
                    index = select_auc(candidates)
                    chosen = candidates[index]
                    params = model_params({**cfg.get("model_params", {}), "iterations": chosen["iterations"], "depth": chosen["depth"], "learning_rate": .05})
                    continuation, mode = {}, "refit"
                    selected = {"candidate": index, "rule": "within .001 of max finite pooled CV ROC-AUC, then minimum iterations/depth/order", "cv": chosen["cv"]}
                else:
                    study_cfg = {**cfg, "blocks": [blocks]}
                    study = optimize_horizon(data, feats, h, study_cfg, directory / "study", manifest, runs_dir=runs_dir, progress=progress)
                    winner = study.best_trial  # raises honestly when every trial failed
                    params, continuation = trial_parameters(winner.params, cfg)
                    mode = "continue"
                    selected = {"trial": winner.number, "objective": "average_precision", "value": winner.value,
                                "study_db": str(directory / "study" / "study.sqlite3"), "cv": winner.user_attrs["metrics"]}
                trajectory = {"mode": mode, "blocks": blocks, "edges": block_edges(blocks), "params": params, "continuation_params": continuation}
                final_started = time.perf_counter()
                state = final_fit(data, feats, h, mode, blocks, params, continuation, directory / "winner_fit", {**cfg, **trajectory}, progress=progress)
                state.save(directory / "final.cbm")
                val = predict_interval(state, data, pd.Timestamp(cfg["start"]), pd.Timestamp(cfg["end"]), h)
                metrics = save_evaluation(directory / "val", val, h, "val", f"{family}_{blocks}_winner", manifest,
                                          runs_dir=runs_dir, started=final_started, state=state,
                                          extra={"selection": selected, "selection_trajectory": trajectory, "final_trajectory": trajectory})
                results.append({"horizon": h, "blocks": blocks, "selected": selected, "val": metrics})
                save_json(root / "results.json", results)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        manifest["status"] = "completed"
        save_json(root / "manifest.json", manifest)
        lifecycle(root, "completed", "finished", duration_sec=time.perf_counter() - started)
        return root
    except Exception as error:
        log_failure(root, config, error, runs_dir=runs_dir)
        raise


def import_history(history_dir, *, runs_dir=RUNS_DIR) -> list[Path]:
    root = Path(history_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["sha256"].items():
        if sha256(root / name).lower() != expected.lower():
            raise ValueError(f"historical archive hash mismatch: {name}")
    outputs = []

    def record(result_name, source_name, horizon, split, variant, metrics, params, protocol):
        outputs.append(log_run("catboost", horizon, split, metrics, params=params, features=None,
            notes="Historical aggregate evidence, NOT corrected CV. Top-level timestamp/git/environment describe import only; original execution provenance unknown.",
            tags=["historical", "limitations"], runs_dir=runs_dir,
            extra={"status": "historical", "evidence_kind": "historical", "variant": variant,
                   "protocol_id": "historical-scratch-v1-invalid-cv", "limitations": manifest["limitations"],
                   "original_source_sha256": manifest["sha256"][source_name], "original_result_sha256": manifest["sha256"][result_name],
                   "original_protocol": protocol, "original_execution_provenance": manifest["original_execution_provenance"],
                   "import_provenance": {"kind": "archive_import", "archive_manifest": str(root / "manifest.json")}}))

    comparison = json.loads((root / "results.json").read_text(encoding="utf-8"))
    for h in ("1d", "1w"):
        for variant, result in comparison[h].items():
            for split, metrics in result.items():
                record("results.json", "walkforward_experiment.py.txt", h, split, "historical_compare_" + variant,
                       metrics, {}, comparison["protocol"])
    auc = json.loads((root / "results_auc.json").read_text(encoding="utf-8"))
    for h in ("1d", "1w"):
        for candidate in auc[h]["candidates"]:
            record("results_auc.json", "walkforward_auc.py.txt", h, "cv", f"historical_auc_{candidate['iterations']}_d{candidate['depth']}",
                   candidate["cv"], {k: candidate[k] for k in ("iterations", "depth")}, auc["protocol"])
        winner_params = dict(zip(("iterations", "depth"), auc[h]["winner_config"]))
        for split, key in (("cv", "winner_cv"), ("val", "val")):
            record("results_auc.json", "walkforward_auc.py.txt", h, split, "historical_auc_winner", auc[h][key], winner_params, auc["protocol"])
    for h in ("1d", "1w"):
        name = f"results_optuna_{h}.json"
        result = json.loads((root / name).read_text(encoding="utf-8"))
        original = result[h]
        for split, variant, metrics in (("cv", "cv6_selection", {"average_precision": original["best_cv6_ap"]}),
                                        ("cv", "cv12", original["cv12"]), ("val", "val", original["val"])):
            record(name, "walkforward_continue_optuna.py.txt", h, split, "historical_optuna_" + variant,
                   metrics, original["best_params"], result["optuna"])
    return outputs
