"""Строит таргеты по исходному Parquet и сохраняет размеченный датасет и сплиты; ничего не обучает.

    python scripts/prepare_dataset.py --data dataset.parquet --output labeled/
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.labels import export_labeled_dataset  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """
    Вход: argv - аргументы командной строки
    Выход: 0; размеченный датасет и сплиты в --output, печатает их размеры
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path, help="новая папка; исходный файл не меняется")
    args = ap.parse_args(argv)

    out = export_labeled_dataset(args.data, args.output)
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    print(json.dumps({"output": str(out), "master_rows": m["master_rows"], "master_columns": m["master_columns"], "splits": m["splits"], "training_performed": False}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
