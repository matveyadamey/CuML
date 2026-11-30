"""Запускает обучение baseline из планировщика задач Windows; пишет лог, PID и итоговый статус в --job-dir.

Запускается из scripts/start_training_task.ps1, только изолированным интерпретатором --expected-python.
"""
import argparse
import json
import os
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    """
    Вход: аргументы командной строки
    Выход: код завершения обучения; состояние и лог в --job-dir
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--expected-python", "--data", "--config", "--output", "--job-dir"):
        ap.add_argument(name, required=True)
    ap.add_argument("--task-type", choices=["CPU", "GPU"], default="GPU")
    args = ap.parse_args()
    if os.path.normcase(os.path.realpath(sys.executable)) != os.path.normcase(os.path.realpath(args.expected_python)) or sys.prefix == sys.base_prefix:
        raise RuntimeError("нужен указанный изолированный интерпретатор обучения")

    root = Path(__file__).resolve().parents[1]
    job = Path(args.job_dir).resolve()
    job.mkdir(parents=True, exist_ok=False)
    state = {"status": "starting", "wrapper_pid": os.getpid(), "python": sys.executable, "started_at": datetime.now(timezone.utc).isoformat(), "output": args.output}

    def save() -> None:
        """
        Вход: -
        Выход: None; state атомарно пишется в state.json
        """
        tmp = job / "state.tmp"
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        tmp.replace(job / "state.json")

    save()
    state["command"] = [sys.executable, "-u", str(root / "scripts" / "run_baseline.py"), "--config", args.config, "--data", args.data, "--output", args.output, "--train", "--task-type", args.task_type]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PROJECT_AUTHOR="stepan")
    try:
        with (job / "training.log").open("w", encoding="utf-8") as log:
            child = subprocess.Popen(state["command"], cwd=root, shell=False, stdout=log, stderr=subprocess.STDOUT, env=env)
            state.update(status="running", child_pid=child.pid)
            save()
            code = child.wait()
        state.update(status="completed" if code == 0 else "failed", exit_code=code)
    except Exception:
        state.update(status="failed", exit_code=1, error=traceback.format_exc())

    state["finished_at"] = datetime.now(timezone.utc).isoformat()
    save()
    return state["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
