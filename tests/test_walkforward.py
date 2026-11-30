"""No-fit invariants run locally; real CatBoost integration is remote-only."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def frame():
    times = pd.to_datetime(["2011-02-01", "2012-12-30", "2013-01-02", "2014-02-01", "2016-02-01"])
    d = pd.DataFrame({"ticker": "A", "begin": times, "observation_time": times,
                      "close": 10., "high": 11., "low": 9., "volume": 100.,
                      "return_1h": [0., 1., 100., 200., 300.]})
    for h in ("1d", "1w"):
        d[f"target_dir_{h}"] = [0, 1, 0, 1, 0]
        d[f"target_known_at_{h}"] = times + pd.Timedelta(days=7)
        d[f"target_status_{h}"] = "OK"
        d[f"target_price_{h}"] = 11.
    return d


def test_shared_calendar_cuts_and_maturity_purge():
    from src.walkforward import block_edges, mature_rows
    assert [t.year for t in block_edges(6)] == [2011, 2013, 2015, 2017, 2019, 2021, 2023]
    assert len(block_edges(12)) == 13
    d = frame()
    assert mature_rows(d, "2013-01-01", "1w").index.tolist() == [0]
    assert mature_rows(d, "2013-01-10", "1w", previous="2013-01-01").index.tolist() == [1, 2]


def test_refit_cleaner_uses_only_mature_past_and_preserves_prices():
    from src.walkforward import fit_cleaner, mature_rows
    d = frame()
    past = mature_rows(d, "2013-01-01", "1d")
    cleaner = fit_cleaner(past)
    assert cleaner.hi_.loc["A", "return_1h"] == 0.
    later = fit_cleaner(mature_rows(d, "2015-01-01", "1d"))
    assert later.hi_.loc["A", "return_1h"] > 100
    transformed = cleaner.transform(d)
    assert transformed["return_1h"].tolist() == [0.] * 5
    pd.testing.assert_series_equal(transformed["close"], d["close"])
    pd.testing.assert_series_equal(transformed["target_dir_1d"], d["target_dir_1d"])


def test_config_rejects_trajectory_transfer_and_test_period():
    from src.walkforward import check_config
    with pytest.raises(ValueError):
        check_config({"blocks": [6], "final_blocks": 12})
    with pytest.raises(ValueError):
        check_config({"end": "2026-01-01"})
    with pytest.raises(ValueError):
        check_config({"horizons": []})
    with pytest.raises(ValueError):
        check_config({"family": "optuna", "trials": 0})
    with pytest.raises(ValueError):
        check_config({"family": "auc", "candidates": []})


def test_gpu_full_fit_parameters_are_stripped_for_cpu_append():
    from src.walkforward import append_params, check_config, model_params
    base = model_params({"task_type": "GPU", "devices": "0", "gpu_ram_part": .8})
    assert check_config({"family": "compare", "model_params": base})["model_params"]["task_type"] == "GPU"
    actual = append_params(base, {"iterations": 7, "learning_rate": .02})
    assert actual["task_type"] == "CPU" and actual["iterations"] == 7
    assert "devices" not in actual and "gpu_ram_part" not in actual
    for family in ("auc", "optuna"):
        with pytest.raises(ValueError):
            check_config({"family": family, "model_params": base})


def test_output_reservation_never_overwrites(tmp_path):
    from src.walkforward import create_output
    root = tmp_path / "job"
    create_output(root)
    with pytest.raises(FileExistsError):
        create_output(root)
    assert json.loads((root / "lifecycle.json").read_text())["status"] == "running"


def test_failure_before_fit_has_lifecycle_and_null_team_record(tmp_path):
    from src.walkforward import run
    root, logs = tmp_path / "job", tmp_path / "runs"
    with pytest.raises(ValueError):
        run({"horizons": ["bad"]}, tmp_path / "missing.parquet", root, runs_dir=logs)
    state = json.loads((root / "lifecycle.json").read_text())
    assert state["status"] == "failed"
    record = json.loads(next(logs.glob("*.json")).read_text())
    assert record["metrics"]["roc_auc"] is None
    assert record["extra"]["status"] == "failed"


@pytest.mark.parametrize("completed", [False, True])
def test_partial_failure_keeps_incremental_training_provenance(tmp_path, completed):
    from src.walkforward import create_output, log_failure, save_json, training_progress
    root = create_output(tmp_path / "job")
    save_json(root / "manifest.json", {"training_performed": False, "training_attempted": False})
    training_progress(root, phase="1d/pretrain/2013", completed=False)
    during = json.loads((root / "manifest.json").read_text())
    assert during["training_attempted"] is True
    assert during["training_performed"] is None
    if completed:
        training_progress(root, phase="1d/pretrain/2013", completed=True)
        training_progress(root, phase="1d/append/2015", completed=False)
    try:
        raise RuntimeError("failed after entering native training")
    except RuntimeError as error:
        log_failure(root, {"horizons": ["1d"]}, error, runs_dir=tmp_path / "runs")
    manifest = json.loads((root / "manifest.json").read_text())
    lifecycle = json.loads((root / "lifecycle.json").read_text())
    assert manifest["training_performed"] is (True if completed else None)
    assert manifest["fit_count"] == (1 if completed else 0)
    assert manifest["status"] == lifecycle["status"] == "failed"
    assert lifecycle["training_attempted"] is True
    assert lifecycle["fit_count"] == manifest["fit_count"]
    assert "failed after entering native training" in lifecycle["error"]


@pytest.mark.skipif(os.environ.get("CUML_REMOTE_FIT_TESTS") != "1", reason="real fit only on authorized remote laptop")
@pytest.mark.parametrize("horizon", ["1d", "1w"])
@pytest.mark.parametrize("blocks", [6, 12])
@pytest.mark.parametrize("mode", ["frozen", "refit", "continue"])
def test_real_native_all_modes_reload(tmp_path, horizon, blocks, mode):
    import socket
    assert socket.gethostname().upper() == "DESKTOP-MD09P0K"
    from functools import partial
    from src.walkforward import create_output, cross_validate, final_fit, log_failure, model_params, save_json, training_progress
    from src.online import OnlineModel
    times = pd.date_range("2011-01-01", "2024-12-01", freq="7D")
    d = pd.DataFrame({"ticker": "A", "begin": times, "observation_time": times + pd.Timedelta(hours=1),
                      "close": 10., "high": 11., "low": 9., "volume": 100.,
                      "return_1h": np.sin(np.arange(len(times)))})
    for h in ("1d", "1w"):
        d[f"target_dir_{h}"] = np.arange(len(times)) % 2
        d[f"target_known_at_{h}"] = times + pd.Timedelta(days=7)
        d[f"target_status_{h}"] = "OK"
        d[f"target_price_{h}"] = 11.
    params = model_params({"iterations": 2, "depth": 2, "thread_count": 1})
    root = create_output(tmp_path / "lifecycle")
    save_json(root / "manifest.json", {"training_performed": False, "training_attempted": False})
    progress = partial(training_progress, root)
    cv, folds, events = cross_validate(d, ["return_1h"], horizon, mode, blocks, params, {"iterations": 1}, tmp_path / "cv", {}, progress=progress)
    state = final_fit(d, ["return_1h"], horizon, mode, blocks, params, {"iterations": 1}, tmp_path / "final", {}, progress=progress)
    path = state.save(tmp_path / "final.cbm")
    reloaded = OnlineModel(path)
    np.testing.assert_allclose(state.predict(d), reloaded.predict_proba(d), rtol=0, atol=1e-14)
    assert len(folds) == blocks - 1
    assert state.model.tree_count_ == (2 + blocks - 1 if mode == "continue" else 2)
    if mode == "continue":
        assert len({e["preprocessing_sha256"] for e in state.events}) == 1
        assert state.cleaner_cutoff == pd.Timestamp("2013-01-01" if blocks == 6 else "2012-01-01")
    assert all(pd.Timestamp(e["max_known_at"]) <= pd.Timestamp(e["cutoff"]) for e in state.events)
    trained = json.loads((root / "manifest.json").read_text())
    assert trained["training_performed"] is True
    assert trained["fit_count"] == len(events) + len(state.events)
    try:
        raise RuntimeError("evaluation failed after successful native fits")
    except RuntimeError as error:
        log_failure(root, {"horizons": [horizon]}, error, runs_dir=tmp_path / "runs")
    failed = json.loads((root / "manifest.json").read_text())
    assert failed["training_performed"] is True and failed["fit_count"] == trained["fit_count"]
    assert path.is_file()
