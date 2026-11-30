"""Calendar-block experiments: preflight by default; explicit --train enables fit.

Use existing training_job.py with --experiment and --child-argv-json for scheduling.
Historical import is a separate explicit non-training action.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.tracking import RUNS_DIR  # noqa: E402
from src.walkforward import create_output, lifecycle, log_failure, preflight, run, save_json  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("compare", "auc", "optuna"):
        sub = commands.add_parser(name, allow_abbrev=False)
        sub.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "experiments" / f"{name}.json")
        sub.add_argument("--data", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True, help="new unique directory, never overwritten")
        sub.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
        sub.add_argument("--horizon", choices=("1d", "1w"), action="append")
        sub.add_argument("--threads", type=int)
        sub.add_argument("--blocks", type=int, choices=(6, 12))
        sub.add_argument("--task-type", choices=("CPU", "GPU"), help="compare full fits; append/search always CPU")
        sub.add_argument("--train", action="store_true", help="explicitly enable fitting, authorized remote only")
    history = commands.add_parser("history", allow_abbrev=False)
    history.add_argument("--history-dir", type=Path, default=Path(__file__).resolve().parents[1] / "experiments" / "walkforward-history")
    history.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    args = parser.parse_args(argv)
    if args.command == "history":
        from src.experiment_search import import_history
        try:
            paths = import_history(args.history_dir, runs_dir=args.runs_dir)
            print(json.dumps({"status": "historical_import", "training_performed": False, "records": len(paths)}))
            return 0
        except Exception as error:
            print(f"Historical import failed: {error}", file=sys.stderr)
            return 1
    config = {"family": args.command}
    try:
        root = create_output(args.output)
    except Exception as error:
        # Existing artifacts are never mutated, even to report an output collision.
        print(f"Cannot reserve output: {error}", file=sys.stderr)
        return 1
    phase = "config"
    try:
        lifecycle(root, "running", phase)
        config = {**json.loads(args.config.read_text(encoding="utf-8")), "family": args.command}
        if args.horizon:
            config["horizons"] = args.horizon
        if args.threads is not None:
            config.setdefault("model_params", {})["thread_count"] = args.threads
        if args.blocks:
            config["blocks"] = [args.blocks]
        if args.task_type:
            config.setdefault("model_params", {})["task_type"] = args.task_type
            if args.task_type == "CPU":
                for name in ("devices", "gpu_ram_part", "pinned_memory_size", "data_partition"):
                    config["model_params"].pop(name, None)
        phase = "training" if args.train else "preflight"
        lifecycle(root, "running", phase)
        if args.train:
            if args.command == "compare":
                run(config, args.data, root, runs_dir=args.runs_dir, _reserved=True)
            else:
                from src.experiment_search import run_search
                run_search(config, args.data, root, runs_dir=args.runs_dir, _reserved=True)
        else:
            report = preflight(config, args.data)
            save_json(root / "preflight.json", report)
            lifecycle(root, "completed", "preflight", training_performed=False)
        print(json.dumps({"status": "completed" if args.train else "preflight_only_no_training", "output": str(root)}))
        return 0
    except Exception as error:
        state = json.loads((root / "lifecycle.json").read_text(encoding="utf-8"))
        if state["status"] != "failed":
            log_failure(root, config, error, runs_dir=args.runs_dir, phase=phase)
        print(f"Experiment failed ({phase}): {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
