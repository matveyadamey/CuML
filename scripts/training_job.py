"""Запускает обучение из планировщика задач Windows; сохраняет лог и состояние.

Baseline remains the default. Experiment mode routes compare/auc/optuna through
scripts/run_experiments.py using a JSON list of additional argv tokens.
"""
import argparse
import json
import os
import subprocess
import sys
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.tracking import RUNS_DIR, log_run  # noqa: E402


def _requested_horizons(args: argparse.Namespace) -> list[str]:
    """Best-effort horizon attribution for wrapper failures; never infer a score."""
    requested = []
    try:
        child_args = json.loads(args.child_argv_json)
        if isinstance(child_args, list) and all(isinstance(x, str) for x in child_args):
            for index, token in enumerate(child_args):
                if token == "--horizon" and index + 1 < len(child_args):
                    requested.append(child_args[index + 1])
                elif token.startswith("--horizon="):
                    requested.append(token.split("=", 1)[1])
    except (json.JSONDecodeError, TypeError):
        pass
    if not requested:
        try:
            config = json.loads(Path(args.config).read_text(encoding="utf-8"))
            if isinstance(config, dict):
                value = config.get("horizons", config.get("horizon", ("1d", "1w")))
                requested = [value] if isinstance(value, str) else list(value)
            else:
                requested = ["1d", "1w"]
        except (OSError, json.JSONDecodeError, TypeError):
            requested = ["1d", "1w"]
    return list(dict.fromkeys(h for h in requested if h in ("1d", "1w"))) or ["1d", "1w"]


def _requested_runs_dir(args: argparse.Namespace) -> Path:
    if args.runs_dir:
        return args.runs_dir
    try:
        child_args = json.loads(args.child_argv_json)
        if isinstance(child_args, list) and all(isinstance(x, str) for x in child_args):
            for index, token in enumerate(child_args):
                if token == "--runs-dir" and index + 1 < len(child_args):
                    return Path(child_args[index + 1])
                if token.startswith("--runs-dir="):
                    return Path(token.split("=", 1)[1])
    except (json.JSONDecodeError, TypeError):
        pass
    return RUNS_DIR


def _log_wrapper_failure(args: argparse.Namespace, run_id: str, job: Path, error: str) -> None:
    for horizon in _requested_horizons(args):
        log_run(
            "catboost", horizon, "cv", {"roc_auc": None, "average_precision": None},
            tags=["training-job", "failed"], runs_dir=_requested_runs_dir(args),
            extra={"status": "failed", "phase": "wrapper", "error": error,
                   "run_id": run_id,
                   "variant": f"{args.experiment or 'baseline'}_wrapper_failed",
                   "evidence_kind": "current", "artifact_dir": str(job)},
        )


def _resolved_output(root: Path, value: str) -> Path:
    output = Path(value)
    return output if output.is_absolute() else root / output


def main(argv: list[str] | None = None) -> int:
    """Run a child with safe argv handling and persist all wrapper lifecycle failures."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--expected-python", "--data", "--config", "--output", "--job-dir"):
        ap.add_argument(name, required=True)
    ap.add_argument("--task-type", choices=["CPU", "GPU"])
    ap.add_argument("--experiment", choices=["compare", "auc", "optuna"], default=None)
    ap.add_argument("--child-argv-json", default="[]", help="JSON array of extra experiment CLI arguments")
    ap.add_argument("--runs-dir", type=Path, help="journal directory for wrapper-side failures")
    args = ap.parse_args(argv)

    root = REPO_ROOT
    job = Path(args.job_dir).resolve()
    job.mkdir(parents=True, exist_ok=False)
    run_id = uuid.uuid4().hex
    state = {"status": "starting", "run_id": run_id, "wrapper_pid": os.getpid(),
             "python": sys.executable, "started_at": datetime.now(timezone.utc).isoformat(),
             "output": args.output}

    def save() -> None:
        tmp = job / "state.tmp"
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        tmp.replace(job / "state.json")

    log_path = job / "training.log"
    log_path.touch(exist_ok=False)
    save()
    try:
        if (os.path.normcase(os.path.realpath(sys.executable)) !=
                os.path.normcase(os.path.realpath(args.expected_python)) or sys.prefix == sys.base_prefix):
            raise RuntimeError("нужен указанный изолированный интерпретатор обучения")

        extra_args = json.loads(args.child_argv_json)
        if not isinstance(extra_args, list) or any(not isinstance(value, str) for value in extra_args):
            raise ValueError("--child-argv-json должен быть JSON-массивом строк")
        reserved = {"--config", "--data", "--output", "--train"}
        if any(token.split("=", 1)[0] in reserved for token in extra_args):
            raise ValueError("config, data, output и train передаются только через параметры wrapper")

        if args.experiment is None:
            command = [sys.executable, "-u", str(root / "scripts" / "run_baseline.py"),
                       "--config", args.config, "--data", args.data, "--output", args.output,
                       "--train", "--task-type", args.task_type or "GPU"]
        else:
            command = [sys.executable, "-u", str(root / "scripts" / "run_experiments.py"),
                       args.experiment, "--config", args.config, "--data", args.data,
                       "--output", args.output, "--train"]
            if args.task_type:
                command.extend(["--task-type", args.task_type])
            command.extend(extra_args)
        state["command"] = command
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        with log_path.open("a", encoding="utf-8") as log:
            child = subprocess.Popen(command, cwd=root, shell=False, stdout=log, stderr=subprocess.STDOUT, env=env)
            state.update(status="running", child_pid=child.pid)
            save()
            code = child.wait()
        state.update(status="completed" if code == 0 else "failed", exit_code=code)
        if code != 0:
            state["error"] = f"child exited with code {code}"
            # CLI parser errors happen before it can create lifecycle state or
            # its own failed team record. Do not duplicate handled CLI failures.
            lifecycle = _resolved_output(root, args.output) / "lifecycle.json"
            if args.experiment and not lifecycle.exists():
                try:
                    _log_wrapper_failure(args, run_id, job, state["error"])
                except Exception:
                    state.setdefault("logging_errors", []).append(traceback.format_exc())
    except Exception:
        error = traceback.format_exc()
        state.update(status="failed", exit_code=1, error=error)
        with log_path.open("a", encoding="utf-8") as log:
            log.write(error)
        if "child_pid" not in state:
            try:
                _log_wrapper_failure(args, run_id, job, error)
            except Exception:
                state.setdefault("logging_errors", []).append(traceback.format_exc())

    state["finished_at"] = datetime.now(timezone.utc).isoformat()
    save()
    return state["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
