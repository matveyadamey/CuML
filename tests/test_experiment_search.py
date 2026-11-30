import json
import os
import socket

import numpy as np
import pandas as pd
import pytest


def test_auc_tolerance_selects_simplest_finite_candidate():
    from src.experiment_search import select_auc
    candidates = [
        {"iterations": 300, "depth": 8, "cv": {"roc_auc": .550}},
        {"iterations": 25, "depth": 6, "cv": {"roc_auc": .5491}},
        {"iterations": 25, "depth": 4, "cv": {"roc_auc": .5492}},
        {"iterations": 10, "depth": 3, "cv": {"roc_auc": None}},
        {"iterations": 5, "depth": 3, "cv": {"roc_auc": float("nan")}},
    ]
    assert select_auc(candidates) == 2
    with pytest.raises(ValueError):
        select_auc([candidates[3], candidates[4]])


def test_ap_is_step_weighted_not_trapezoidal_pr_auc():
    from src.walkforward import evaluate_predictions
    from sklearn.metrics import auc, precision_recall_curve
    preds = pd.DataFrame({"p_up": [.9, .8, .7, .1], "target": [0, 1, 0, 1],
                          "eligible": True, "entry_price": 10., "exit_price": 11.,
                          "target_known_at": pd.Timestamp("2020-01-01"),
                          "observation_time": pd.Timestamp("2019-01-01")})
    _, metrics = evaluate_predictions(preds, {"threshold": 1.})
    assert metrics["average_precision"] == .5
    precision, recall, _ = precision_recall_curve(preds.target, preds.p_up)
    assert auc(recall, precision) != metrics["average_precision"]


def test_history_import_preserves_metrics_and_separates_provenance(tmp_path):
    from src.experiment_search import import_history
    from src.tracking import load_runs
    root = __import__("pathlib").Path(__file__).resolve().parents[1] / "experiments" / "walkforward-history"
    paths = import_history(root, runs_dir=tmp_path)
    records = load_runs(tmp_path)
    assert len(paths) == len(records) == 40  # 18 compare + 16 AUC + 6 Optuna evidence records
    assert all(r["extra"]["evidence_kind"] == "historical" for r in records)
    assert all(r["extra"]["original_execution_provenance"]["git_commit"] == "unknown" for r in records)
    assert all(r["extra"]["original_result_sha256"] for r in records)
    auc_record = next(r for r in records if r["extra"]["variant"] == "historical_auc_winner" and r["horizon"] == "1d" and r["split"] == "val")
    original = json.loads((root / "results_auc.json").read_text())
    assert auc_record["metrics"] == original["1d"]["val"]


def test_cli_config_failure_is_failed_without_training(tmp_path):
    from scripts.run_experiments import main
    root, runs = tmp_path / "job", tmp_path / "runs"
    code = main(["compare", "--config", str(tmp_path / "missing.json"), "--data", "absent.parquet",
                 "--output", str(root), "--runs-dir", str(runs)])
    assert code == 1
    state = json.loads((root / "lifecycle.json").read_text())
    assert state["status"] == "failed" and state["phase"] == "config"
    assert next(runs.glob("*.json")).is_file()


@pytest.mark.parametrize("family", ["compare", "auc", "optuna", "history"])
def test_cli_rejects_abbreviated_wrapper_owned_arguments(tmp_path, family):
    from scripts.run_experiments import main
    if family == "history":
        argv = [family, "--history-d", str(tmp_path / "absent")]
    else:
        argv = [family, "--config", str(tmp_path / "absent.json"), "--data", "absent.parquet",
                "--output", str(tmp_path / "expected"), "--out", str(tmp_path / "override"),
                "--runs-dir", str(tmp_path / "runs")]
    with pytest.raises(SystemExit) as error:
        main(argv)
    assert error.value.code == 2
    assert not (tmp_path / "override").exists()
    assert not (tmp_path / "expected").exists()


@pytest.mark.skipif(os.environ.get("CUML_REMOTE_FIT_TESTS") != "1", reason="authorized remote only")
def test_real_optuna_sqlite_complete_failed_and_fold_details(tmp_path):
    assert socket.gethostname().upper() == "DESKTOP-MD09P0K"
    from src.experiment_search import optimize_horizon
    from src.walkforward import model_params
    import optuna
    times = pd.date_range("2011-01-01", "2024-12-01", freq="7D")
    data = pd.DataFrame({"ticker": "A", "begin": times, "observation_time": times,
                         "close": 10., "high": 11., "low": 9., "volume": 100.,
                         "return_1h": np.sin(np.arange(len(times)))})
    data["target_dir_1d"] = np.arange(len(times)) % 2
    data["target_known_at_1d"] = times + pd.Timedelta(days=7)
    data["target_status_1d"] = "OK"
    data["target_price_1d"] = 11.
    cfg = {"trials": 2, "blocks": [6], "model_params": {"thread_count": 1}, "evidence_kind": "smoke", "trading_policy": {}}
    # Enqueued invalid parameters exercise the actual failing CatBoost trial, no fake fits.
    queued = [{"base_iterations": 10, "base_depth": 3, "base_lr": .05, "continue_trees": 10, "continue_lr": .05},
              {"base_iterations": 10, "base_depth": -1, "base_lr": .05, "continue_trees": 10, "continue_lr": .05}]
    study = optimize_horizon(data, ["return_1h"], "1d", cfg, tmp_path / "study", {}, queued_trials=queued)
    loaded = optuna.load_study(study_name=study.study_name, storage=f"sqlite:///{(tmp_path / 'study' / 'study.sqlite3').as_posix()}")
    assert [t.state.name for t in loaded.trials] == ["COMPLETE", "FAIL"]
    assert len(loaded.trials[0].user_attrs["folds"]) == 5
    assert loaded.trials[0].duration.total_seconds() > 0
    assert loaded.trials[1].user_attrs["error"]
    assert loaded.trials[0].user_attrs["blocks"] == 6
