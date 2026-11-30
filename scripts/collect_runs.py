"""Собирает все запуски из experiments/runs/ в сводную таблицу experiments/results.md и results.csv.

    python scripts/collect_runs.py
    python scripts/collect_runs.py --split val --horizon 1d --sort roc_auc
    python scripts/collect_runs.py --data-version v2.1 --sort brier --best

--best оставляет для каждой пары (модель, горизонт, выборка) лучший запуск по --sort.
Метрики, где меньше - лучше (brier, log_loss, ece и т.п.), сортируются по возрастанию.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.tracking import REPO_ROOT, load_runs  # noqa: E402

LOWER_IS_BETTER = ("mae", "rmse", "mse", "brier", "log_loss", "logloss", "ece")
BASE_COLS = ["date", "author", "model", "horizon", "split", "data_version", "features", "variant", "status", "evidence_kind", "tags", "commit"]
FILTERS = ["split", "horizon", "model", "author", "data_version"]


def runs_to_frame(runs: list[dict]) -> pd.DataFrame:
    """
    Вход: runs из load_runs()
    Выход: строка на запуск - BASE_COLS, метрики, notes, file; variant - обработка аномалий или вариант сетки, коммит с * - запуск с незакоммиченным кодом
    """
    rows = []
    for r in runs:
        extra = r.get("extra") or {}
        git = r.get("git") or {}
        feats = r.get("features")
        rows.append({
            "date": (r.get("timestamp") or "")[:16].replace("T", " "),
            "author": r.get("author"),
            "model": r.get("model"),
            "horizon": r.get("horizon"),
            "split": r.get("split"),
            "data_version": r.get("data_version"),
            "features": f"{len(feats)} cols" if isinstance(feats, list) else feats,
            "variant": extra.get("variant") or extra.get("anomaly_method"),
            "status": extra.get("status") or "completed",
            "evidence_kind": extra.get("evidence_kind") or "current",
            "tags": ",".join(r.get("tags") or []),
            "commit": (git.get("commit") or "")[:7] + ("*" if git.get("dirty") else ""),
            **(r.get("metrics") or {}),
            "notes": r.get("notes", ""),
            "file": r.get("_file"),
        })
    return pd.DataFrame(rows)


def select(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """
    Вход: df из runs_to_frame(), args - фильтры, sort, best
    Выход: отфильтрованные и отсортированные запуски (по --sort или по дате), при --best - лучший на (модель, горизонт, выборка)
    """
    for col in FILTERS:
        if getattr(args, col, None):
            df = df[df[col] == getattr(args, col)]
    if not getattr(args, "include_failed", False):
        df = df[df["status"] != "failed"]
    if not getattr(args, "include_historical", False):
        df = df[df["evidence_kind"] != "historical"]
    if not getattr(args, "include_smoke", False):
        df = df[df["evidence_kind"] != "smoke"]
    if df.empty:
        return df
    df = df.dropna(axis=1, how="all")
    metrics = [c for c in df.columns if c not in BASE_COLS + ["notes", "file"]]
    if args.best and not args.sort:
        sys.exit("--best нужен вместе с --sort")
    if args.sort and args.sort not in df:
        sys.exit(f"метрики {args.sort!r} нет, есть: {', '.join(metrics)}")
    if args.sort:
        df = df.sort_values(args.sort, ascending=any(k in args.sort.lower() for k in LOWER_IS_BETTER), na_position="last")
        df = df.groupby(["model", "horizon", "split"], sort=False).head(1) if args.best else df
    else:
        df = df.sort_values("date", ascending=False)

    return df[[c for c in BASE_COLS if c in df] + metrics + ["notes", "file"]]


def to_markdown(df: pd.DataFrame) -> str:
    """
    Вход: df
    Выход: markdown-таблица, float с 4 знаками, пропуски пустые
    """
    def fmt(v: object) -> str:
        """
        Вход: v - значение ячейки
        Выход: строка для таблицы
        """
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return ""
        return f"{v:.4f}" if isinstance(v, float) else str(v).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(row[c]) for c in df.columns) + " |" for _, row in df.iterrows()]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    """
    Вход: аргументы командной строки
    Выход: None; печатает таблицу, без --no-save пишет её в --out .md и .csv
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["cv", "val", "test"])
    ap.add_argument("--horizon", choices=["1d", "1w"])
    ap.add_argument("--model")
    ap.add_argument("--author")
    ap.add_argument("--data-version")
    ap.add_argument("--sort", help="метрика для сортировки, например roc_auc")
    ap.add_argument("--best", action="store_true", help="лучший запуск на (модель, горизонт, выборка)")
    ap.add_argument("--include-failed", action="store_true", help="включить неудачные запуски")
    ap.add_argument("--include-historical", action="store_true", help="включить импортированные исторические результаты")
    ap.add_argument("--include-smoke", action="store_true", help="включить проверочные запуски")
    ap.add_argument("--runs-dir", default=str(REPO_ROOT / "experiments" / "runs"),
                    help="каталог JSON-запусков")
    ap.add_argument("--no-save", action="store_true", help="только напечатать")
    ap.add_argument("--out", default=str(REPO_ROOT / "experiments" / "results"), help="путь без расширения; пишутся .md и .csv")
    args = ap.parse_args(argv)

    df = runs_to_frame(load_runs(args.runs_dir))
    if df.empty:
        print("В experiments/runs/ пока нет запусков.")
        return

    df = select(df, args)
    md = to_markdown(df)
    print(md)
    if not args.no_save:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".md").write_text(md, encoding="utf-8")
        df.to_csv(out.with_suffix(".csv"), index=False, encoding="utf-8")
        print(f"Сохранено: {out.with_suffix('.md')}, {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
