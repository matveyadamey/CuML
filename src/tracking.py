import datetime as dt
import getpass
import json
import math
import os
import platform
import re
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "experiments" / "runs"

HORIZONS = {"1d", "1w"}
SPLITS = {"cv", "val", "test"}
PACKAGES = ("numpy", "pandas", "sklearn", "lightgbm", "catboost", "xgboost", "torch", "torch_geometric", "shap", "optuna")


def log_run(
    model: str,
    horizon: str,
    split: str,
    metrics: Mapping[str, Any],
    params: Mapping[str, Any] | None = None,
    data_version: str | None = None,
    author: str | None = None,
    features: str | list[str] | None = None,
    notes: str = "",
    tags: list[str] | None = None,
    extra: Mapping[str, Any] | None = None,
    duration_sec: float | None = None,
    runs_dir: str | Path | None = None,
) -> Path:
    """
    Вход: model, horizon - 1d | 1w, split - cv | val | test, metrics - {имя: число}, params,
          data_version (иначе DATA_VERSION), author (иначе PROJECT_AUTHOR -> git user.name -> пользователь ОС),
          features - группа или список колонок, notes, tags, extra, duration_sec, runs_dir
    Выход: путь к JSON запуска в experiments/runs/; предупреждения при логировании test, без data_version и с незакоммиченным кодом
    """
    if horizon not in HORIZONS or split not in SPLITS or not metrics:
        raise ValueError(f"нужны horizon из {sorted(HORIZONS)}, split из {sorted(SPLITS)} и непустые metrics")

    now = dt.datetime.now().astimezone()
    author = author or default_author()
    data_version = data_version or os.environ.get("DATA_VERSION") or "unknown"
    git = git_info()
    for cond, msg in [
        (split == "test", "логируете test: по договорённости он используется один раз, для финальной оценки выбранной модели"),
        (data_version == "unknown", "data_version не указан: результат не привязан к версии датасета"),
        (git["dirty"], "есть незакоммиченные изменения: коммит в логе не полностью описывает код запуска"),
    ]:
        if cond:
            warnings.warn(msg, stacklevel=2)

    record = {
        "schema_version": 1,
        "timestamp": now.isoformat(timespec="seconds"),
        "author": author,
        "model": model,
        "horizon": horizon,
        "split": split,
        "data_version": data_version,
        "features": features,
        "metrics": {k: to_float(k, v) for k, v in metrics.items()},
        "params": jsonable(dict(params or {})),
        "notes": notes,
        "tags": list(tags or []),
        "extra": jsonable(dict(extra or {})),
        "duration_sec": None if duration_sec is None else round(float(duration_sec), 2),
        "git": git,
        "env": {"python": platform.python_version(), "platform": platform.platform(), "packages": package_versions()},
    }
    stem = "_".join(slug(x) for x in (now.strftime("%Y-%m-%d_%H%M%S"), author, model, horizon, split))
    runs_path = Path(runs_dir or RUNS_DIR)
    payload = json.dumps(record, ensure_ascii=False, indent=2)
    while True:
        path = free_path(runs_path, stem)
        try:
            with path.open("x", encoding="utf-8") as handle:
                handle.write(payload)
            break
        except FileExistsError:
            # Another process reserved this name after free_path checked it.
            continue

    return path


def load_runs(runs_dir: str | Path | None = None) -> list[dict]:
    """
    Вход: runs_dir (иначе experiments/runs/)
    Выход: список запусков с _file - именем файла; битые файлы пропускаются с предупреждением
    """
    runs = []
    for p in sorted(Path(runs_dir or RUNS_DIR).glob("*.json")):
        try:
            runs.append({**json.loads(p.read_text(encoding="utf-8")), "_file": p.name})
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            warnings.warn(f"пропускаю {p.name}: {e}")
    return runs


def free_path(out_dir: Path, stem: str) -> Path:
    """
    Вход: out_dir, stem - имя файла без расширения
    Выход: out_dir/stem.json или stem_2.json, stem_3.json ... - первый несуществующий; out_dir создаётся
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    path, i = out_dir / f"{stem}.json", 2
    while path.exists():
        path, i = out_dir / f"{stem}_{i}.json", i + 1
    return path


def default_author() -> str:
    """
    Вход: -
    Выход: PROJECT_AUTHOR, иначе git user.name, иначе пользователь ОС
    """
    return os.environ.get("PROJECT_AUTHOR") or run_git("config", "user.name") or getpass.getuser()


def run_git(*args: str) -> str | None:
    """
    Вход: args - аргументы git
    Выход: вывод команды в корне репозитория или None, если git недоступен или команда упала
    """
    try:
        out = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def git_info() -> dict:
    """
    Вход: -
    Выход: {commit, branch, dirty - есть ли незакоммиченные изменения отслеживаемых файлов}; вне git - None
    """
    commit = run_git("rev-parse", "HEAD")
    if commit is None:
        return {"commit": None, "branch": None, "dirty": None}
    return {"commit": commit, "branch": run_git("rev-parse", "--abbrev-ref", "HEAD"), "dirty": bool(run_git("status", "--porcelain", "--untracked-files=no"))}


def to_float(name: str, value: Any) -> float | None:
    """
    Вход: name - имя метрики, value
    Выход: float; None для None, NaN и inf (с предупреждением); не число - TypeError
    """
    if value is None:
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise TypeError(f"метрика {name!r} должна быть числом, получено {type(value).__name__}")
    if math.isnan(x) or math.isinf(x):
        warnings.warn(f"метрика {name!r} = {x}", stacklevel=3)
        return None
    return x


def jsonable(obj: Any) -> Any:
    """
    Вход: obj - словари, списки, numpy-типы, пути и т.п.
    Выход: то же, приведённое к JSON-совместимым типам; NaN и inf - None
    """
    if isinstance(obj, Mapping):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsonable(v) for v in obj]
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return None if math.isnan(obj) or math.isinf(obj) else obj
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return jsonable(obj.item())
        except (ValueError, TypeError):
            pass
    if hasattr(obj, "tolist"):
        return jsonable(obj.tolist())
    return str(obj)


def package_versions() -> dict:
    """
    Вход: -
    Выход: версии уже импортированных пакетов из PACKAGES
    """
    return {name: getattr(sys.modules[name], "__version__", "?") for name in PACKAGES if name in sys.modules}


def slug(s: str) -> str:
    """
    Вход: s
    Выход: s, пригодная для имени файла
    """
    return re.sub(r"[^\w\-.]+", "-", str(s), flags=re.UNICODE).strip("-") or "x"
