"""Проверяет конфигурацию и данные без обучения; обучение - только с --train на удалённом ноутбуке.

    python scripts/run_baseline.py --data dataset.parquet --output preflight/
    python scripts/run_baseline.py --data dataset.parquet --output runs/new --train --task-type GPU
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pipeline import preflight, run  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """
    Вход: argv - аргументы командной строки
    Выход: 0; без --train печатает и сохраняет preflight.json, с --train запускает run()
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "baseline.json")
    ap.add_argument("--data", type=Path, required=True, help="исходный Parquet без таргетов")
    ap.add_argument("--output", type=Path, required=True, help="новая папка результатов; для preflight - папка отчёта")
    ap.add_argument("--train", action="store_true", help="разрешить обучение, только на удалённом ноутбуке")
    ap.add_argument("--allow-test", action="store_true", help="разрешить финальный test, не для подбора")
    ap.add_argument("--task-type", choices=["CPU", "GPU"], help="устройство CatBoost для полного обучения; append всегда на CPU")
    args = ap.parse_args(argv)

    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.task_type:
        config.setdefault("model_params", {})["task_type"] = args.task_type

    if args.train:
        print("TRAINING ENABLED: CatBoost and configured anomaly estimators will fit.", flush=True)
        print(f"Artifacts: {run(config, args.data, args.output, allow_test=args.allow_test)}")
        return 0

    report = preflight(config, args.data, allow_test=args.allow_test)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "preflight.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": report["status"], "training_performed": False, "counts": report["counts"], "base_feature_count": len(report["base_features"]), "report": str(path.resolve())}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
