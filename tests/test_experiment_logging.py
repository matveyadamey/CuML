import subprocess
import sys
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from scripts import collect_runs, training_job
from src import tracking


def _log_concurrently(args: tuple[str, int]) -> tuple[str, int]:
    runs_dir, worker_id = args
    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 11, 30, 12, 34, 56, tzinfo=timezone.utc)

    tracking.dt.datetime = FixedDateTime
    path = tracking.log_run(
        "parallel-model", "1d", "cv", {"roc_auc": 0.5, "worker_id": worker_id},
        author="parallel", data_version="test", runs_dir=runs_dir,
    )
    return str(path), worker_id


def test_log_run_reserves_unique_names_for_concurrent_processes(tmp_path):
    workers = 8
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        paths = list(pool.map(_log_concurrently, [(str(tmp_path), worker_id) for worker_id in range(workers)]))

    assert len(set(paths)) == workers
    records = [json.loads(Path(path).read_text(encoding="utf-8")) for path, _ in paths]
    assert {record["schema_version"] for record in records} == {1}
    assert {record["metrics"]["worker_id"] for record in records} == set(range(workers))
    assert len(list(tmp_path.glob("*.json"))) == workers


def _logged_run(runs_dir, *, model="catboost", horizon="1d", split="cv", metric=0.5,
                status=None, evidence_kind=None, variant=None, anomaly_method=None):
    extra = {}
    if status is not None:
        extra["status"] = status
    if evidence_kind is not None:
        extra["evidence_kind"] = evidence_kind
    if variant is not None:
        extra["variant"] = variant
    if anomaly_method is not None:
        extra["anomaly_method"] = anomaly_method
    path = tracking.log_run(
        model, horizon, split, {"roc_auc": metric}, author="collector-test",
        data_version="test-data", features=["x"], extra=extra, runs_dir=runs_dir,
    )
    return {**json.loads(path.read_text(encoding="utf-8")), "_file": path.name}


def _collector_args(**overrides):
    values = dict(split=None, horizon=None, model=None, author=None, data_version=None,
                  sort="roc_auc", best=True)
    values.update(overrides)
    return SimpleNamespace(**values)


def test_collector_prefers_variant_and_excludes_untrusted_records_by_default(tmp_path):
    records = [
        _logged_run(tmp_path, metric=0.54, status="completed", evidence_kind="current",
                    variant="refit_6", anomaly_method="winsorized"),
        _logged_run(tmp_path, metric=0.52, status="completed", evidence_kind="current",
                    anomaly_method="winsorized"),
        _logged_run(tmp_path, metric=0.99, status="failed", evidence_kind="current", variant="failed"),
        _logged_run(tmp_path, metric=0.98, status="completed", evidence_kind="historical", variant="old"),
        _logged_run(tmp_path, metric=0.97, status="completed", evidence_kind="smoke", variant="smoke"),
        _logged_run(tmp_path, model="legacy", horizon="1w", split="val", metric=0.6),
    ]
    frame = collect_runs.runs_to_frame(records)
    catboost_rows = frame.loc[frame["model"] == "catboost"]
    assert catboost_rows.loc[catboost_rows["file"] == records[0]["_file"], "variant"].iloc[0] == "refit_6"
    assert catboost_rows.loc[catboost_rows["file"] == records[1]["_file"], "variant"].iloc[0] == "winsorized"
    selected = collect_runs.select(frame, _collector_args())

    assert selected["file"].tolist() == [records[5]["_file"], records[0]["_file"]]
    assert selected["variant"].tolist() == [None, "refit_6"]
    assert selected["status"].tolist() == ["completed", "completed"]
    assert selected["evidence_kind"].tolist() == ["current", "current"]


def test_collector_include_flags_expose_failed_historical_and_smoke_without_fabricating_scores(tmp_path):
    records = [
        _logged_run(tmp_path, metric=0.5, status="completed", evidence_kind="current", variant="live"),
        _logged_run(tmp_path, metric=None, status="failed", evidence_kind="current", variant="failed"),
        _logged_run(tmp_path, metric=0.8, status="completed", evidence_kind="historical", variant="old"),
        _logged_run(tmp_path, metric=0.9, status="completed", evidence_kind="smoke", variant="smoke"),
    ]
    frame = collect_runs.runs_to_frame(records)
    selected = collect_runs.select(frame, _collector_args(
        include_failed=True, include_historical=True, include_smoke=True, best=False))

    assert set(selected["status"]) == {"completed", "failed"}
    assert set(selected["evidence_kind"]) == {"current", "historical", "smoke"}
    failed = selected.loc[selected["status"] == "failed"].iloc[0]
    assert pd.isna(failed["roc_auc"])
    assert failed["variant"] == "failed"


@pytest.mark.parametrize("config_contents", ["[]", "null"])
def test_training_job_marks_wrong_interpreter_failed_before_child_start(tmp_path, config_contents):
    job_dir = tmp_path / "job"
    runs_dir = tmp_path / "runs"
    config = tmp_path / "config.json"
    config.write_text(config_contents, encoding="utf-8")
    code = training_job.main([
        "--expected-python", str(tmp_path / "not-python.exe"),
        "--data", "data.parquet", "--config", str(config), "--output", "output",
        "--job-dir", str(job_dir), "--runs-dir", str(runs_dir),
    ])

    state = json.loads((job_dir / "state.json").read_text(encoding="utf-8"))
    assert code != 0
    assert state["status"] == "failed"
    assert state["exit_code"] == code
    assert "изолированный интерпретатор" in state["error"].lower()
    assert "child_pid" not in state
    assert (job_dir / "training.log").is_file()
    records = tracking.load_runs(runs_dir)
    assert records
    assert all(record["extra"]["status"] == "failed" for record in records)
    assert all(record["metrics"]["roc_auc"] is None for record in records)
    assert all(record["metrics"]["average_precision"] is None for record in records)
    assert "logging_errors" not in state


def test_training_job_records_invalid_child_argv_as_failed(tmp_path):
    job_dir = tmp_path / "job"
    runs_dir = tmp_path / "runs"
    code = training_job.main([
        "--expected-python", training_job.sys.executable,
        "--data", "data.parquet", "--config", "config.json", "--output", "output",
        "--job-dir", str(job_dir), "--runs-dir", str(runs_dir),
        "--experiment", "compare", "--child-argv-json", "{bad-json",
    ])

    state = json.loads((job_dir / "state.json").read_text(encoding="utf-8"))
    assert code != 0
    assert state["status"] == "failed"
    assert state["exit_code"] == code
    assert state["error"]


@pytest.mark.parametrize("child_argv", ['{"args": []}', '["--horizon", 3]'])
def test_training_job_rejects_non_string_child_argument_lists(tmp_path, child_argv):
    job_dir = tmp_path / "job"

    code = training_job.main([
        "--expected-python", training_job.sys.executable,
        "--data", "data.parquet", "--config", "config.json", "--output", "output",
        "--job-dir", str(job_dir), "--experiment", "compare", "--child-argv-json", child_argv,
    ])

    state = json.loads((job_dir / "state.json").read_text(encoding="utf-8"))
    assert code != 0
    assert state["status"] == "failed"
    assert "--child-argv-json" in state["error"]


def test_collector_cli_reads_selected_runs_dir_and_no_save_then_saves(tmp_path, capsys):
    runs_dir = tmp_path / "selected-runs"
    record = _logged_run(runs_dir, model="cli-model", metric=0.73,
                         status="completed", evidence_kind="current", variant="compare_refit_6")
    report = tmp_path / "reports" / "runs"
    args = ["--runs-dir", str(runs_dir), "--out", str(report)]

    collect_runs.main([*args, "--no-save"])
    printed = capsys.readouterr().out
    assert record["_file"] in printed
    assert "compare_refit_6" in printed
    assert not report.with_suffix(".md").exists()
    assert not report.with_suffix(".csv").exists()

    collect_runs.main(args)
    assert report.with_suffix(".md").is_file()
    assert report.with_suffix(".csv").is_file()
    assert "cli-model" in report.with_suffix(".md").read_text(encoding="utf-8")


def test_collector_cli_keeps_a_header_when_filters_match_nothing(tmp_path, capsys):
    _logged_run(tmp_path, model="present", metric=0.6)
    collect_runs.main(["--runs-dir", str(tmp_path), "--model", "absent", "--no-save"])
    printed = capsys.readouterr().out

    assert "| date |" in printed
    assert "present" not in printed


def test_training_job_invokes_real_experiment_cli_and_records_prefit_failure(tmp_path):
    spaced = tmp_path / "path with spaces"
    spaced.mkdir()
    job_dir = spaced / "job"
    output = spaced / "experiment output"
    config = spaced / "malformed config.json"
    config.write_text("{not json", encoding="utf-8")
    data = spaced / "dataset.parquet"
    expected_python = Path(sys.executable).resolve()
    wrapper = Path(training_job.__file__).resolve()
    runs_dir = spaced / "runs"
    extra = json.dumps(["--horizon", "1d", "--threads", "16", "--runs-dir", str(runs_dir)])
    command = [
        str(expected_python), "-u", str(wrapper), "--expected-python", str(expected_python),
        "--data", str(data), "--config", str(config), "--output", str(output),
        "--job-dir", str(job_dir), "--experiment", "compare", "--task-type", "CPU",
        "--child-argv-json", extra,
    ]
    completed = subprocess.run(command, cwd=wrapper.parents[1], shell=False, capture_output=True, text=True)

    state = json.loads((job_dir / "state.json").read_text(encoding="utf-8"))
    assert completed.returncode == 1
    assert state["status"] == "failed"
    assert state["exit_code"] == 1
    assert "run_experiments.py" in state["command"][2]
    assert str(config) in state["command"]
    assert str(data) in state["command"]
    assert str(output) in state["command"]
    assert json.loads(extra)[0] in state["command"]
    assert json.loads(extra)[-1] in state["command"]
    assert (output / "lifecycle.json").is_file()
    lifecycle_state = json.loads((output / "lifecycle.json").read_text(encoding="utf-8"))
    assert lifecycle_state["status"] == "failed"
    assert lifecycle_state["phase"] == "config"


@pytest.mark.parametrize("extra_args", [
    ["--out", "alternate-output"],
    ["--conf", "alternate-config.json"],
])
def test_training_job_child_rejects_abbreviated_reserved_options(tmp_path, extra_args):
    spaced = tmp_path / "path with spaces"
    spaced.mkdir()
    job_dir = spaced / "job"
    output = spaced / "original output"
    runs_dir = spaced / "runs"
    config = spaced / "valid config.json"
    config.write_text("{}", encoding="utf-8")
    expected_python = Path(sys.executable).resolve()
    wrapper = Path(training_job.__file__).resolve()
    command = [
        str(expected_python), "-u", str(wrapper), "--expected-python", str(expected_python),
        "--data", str(spaced / "missing dataset.parquet"), "--config", str(config),
        "--output", str(output), "--job-dir", str(job_dir), "--experiment", "compare",
        "--child-argv-json", json.dumps([*extra_args, "--runs-dir", str(runs_dir)]),
    ]
    completed = subprocess.run(command, cwd=wrapper.parents[1], shell=False, capture_output=True, text=True)

    state = json.loads((job_dir / "state.json").read_text(encoding="utf-8"))
    assert completed.returncode == 2
    assert state["status"] == "failed"
    assert state["exit_code"] == 2
    assert not output.exists()
    assert not (spaced / "alternate-output").exists()
    records = tracking.load_runs(runs_dir)
    assert records
    assert all(record["extra"]["status"] == "failed" for record in records)
    assert all(record["metrics"]["roc_auc"] is None for record in records)


def test_collector_cli_applies_split_filter_to_real_schema_records(tmp_path, capsys):
    _logged_run(tmp_path, model="split-check", split="cv", metric=0.51)
    validation = _logged_run(tmp_path, model="split-check", split="val", metric=0.72)
    _logged_run(tmp_path, model="split-check", split="test", metric=0.63)

    collect_runs.main(["--runs-dir", str(tmp_path), "--split", "val", "--no-save"])
    printed = capsys.readouterr().out

    assert validation["_file"] in printed
    assert "0.7200" in printed
    assert "0.5100" not in printed
    assert "0.6300" not in printed
