import importlib.metadata
import json
import time
from functools import partial
from pathlib import Path

import pandas as pd

from .anomalies import CLEAN_FEATURES, AnomalyCleaner, AnomalyDetectors, anomaly_features, anomaly_type
from .data import feature_columns, load_dataset, trainable_mask
from .features import feature_groups, prepare_features
from .labels import build_labels, sha256
from .metrics import compute_metrics
from .online import OnlineModel
from .pretrain import pretrain
from .profit import evaluate_profit, settle
from .scheduler import Scheduler
from .tracking import RUNS_DIR, jsonable, log_run
from .validation import validate

INDEX_TICKERS = {"IMOEX", "MOEXFN"}
PERIODS = {"cv": (None, "2023-01-01"), "val": ("2023-01-01", "2025-01-01"), "test": ("2025-01-01", None)}
FLAGS = ["statistical", "isolation_forest"]
REPORT_NOTES = [
    "CEM - средняя прибыль независимой виртуальной сделки, не доходность портфеля; без комиссий это только gross-сценарий.",
    "Качество по тикерам, годам и группам аномалий: `*/slices.json`, флаги аномалий: `anomalies_*.parquet`.",
    "CEM сравнивается внутри одного горизонта и политики вместе с n_trades; модель выбирается на val, test запускается отдельно.",
]


def save_json(path: Path, value: object) -> None:
    """
    Вход: path, value - словари, списки, numpy-типы, время
    Выход: None; JSON без NaN
    """
    Path(path).write_text(json.dumps(jsonable(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def requested_groups(feature_set: str) -> list[str]:
    base, *groups = feature_set.split("+")
    if base != "base":
        raise ValueError(f"Expected feature set base[+group...], got {feature_set}")
    return feature_groups(groups)


def check_config(config: dict, allow_test: bool) -> tuple[pd.Timestamp, pd.Timestamp]:
    """
    Вход: config, allow_test - разрешён ли финальный test
    Выход: (start, end) в московском времени; период вне своего split, test без allow_test,
           winsorized не во frozen или неизвестные параметры политики - ValueError / TypeError
    """
    start, end = (pd.Timestamp(config[k]).tz_convert("Europe/Moscow").tz_localize(None) if pd.Timestamp(config[k]).tzinfo else pd.Timestamp(config[k]) for k in ("start", "end"))
    split = config.get("split", "val")
    lo, hi = PERIODS[split]

    if start >= end or (lo and start < pd.Timestamp(lo)) or (hi and end > pd.Timestamp(hi)) or (split == "test" and not allow_test):
        raise ValueError(f"период [{start}, {end}) не подходит для split={split}; test только с allow_test и с 2025 года")
    if config.get("mode", "frozen") != "frozen" and config["anomaly_methods"] != ["keep"]:
        raise ValueError("сравнение winsorized идёт на замороженных моделях: для retrain / adaptive только anomaly_methods=['keep']")
    settle(pd.DataFrame(columns=["p_up", "entry_price", "exit_price", "exit_time"]), **config.get("trading_policy", {}))

    return start, end


def make_scheduler(config: dict) -> Scheduler:
    """
    Вход: config
    Выход: Scheduler по mode (frozen - одно обучение, retrain - раз в два месяца, adaptive - ещё ежедневное дообучение) и train_window_months
    """
    mode, window = config.get("mode", "frozen"), config.get("train_window_months")
    return Scheduler(
        retrain_every=None if mode == "frozen" else pd.DateOffset(months=2),
        pretrain_window=None if window is None else pd.DateOffset(months=window),
        update_every=pd.Timedelta(days=1) if mode == "adaptive" else None,
    )


def initial_fit_cutoff(config: dict, start: pd.Timestamp) -> pd.Timestamp:
    """
    Вход: config, start
    Выход: граница первого обучения - 2023-01-01 для замороженной модели на val / test, иначе start
    """
    return pd.Timestamp("2023-01-01") if config.get("mode", "frozen") == "frozen" and config.get("split", "val") in ("val", "test") else start


def training_frame(data: pd.DataFrame, start: pd.Timestamp, horizon: str, scheduler: Scheduler) -> pd.DataFrame:
    """
    Вход: data после build_labels(), start - момент обучения, horizon, scheduler
    Выход: строки с таргетом, известным к start, в окне scheduler.pretrain_window
    """
    mask = trainable_mask(data, start, horizon)
    if scheduler.pretrain_window is not None:
        mask &= data["observation_time"] >= start - scheduler.pretrain_window
    return data[mask]


def load(path: Path, horizons: list[str], end: pd.Timestamp) -> tuple[pd.DataFrame, bool]:
    """
    Вход: path - исходный Parquet, horizons, end - конец периода
    Выход: (акции с таргетами на срез min(end, конец данных), были ли в файле свои таргеты - они пересчитываются);
           свеча, закрытая ровно в end, нужна только для созревания прошлых таргетов
    """
    # Keep the close exactly at end for label maturation; Stage4's separately
    # gated readers enforce their own strictly exclusive pretest boundary.
    data = load_dataset("full", data_path=path, until=end, inclusive_until=True)
    stored = [c for c in data if c.startswith("target_")]
    cutoff = min(end, data["observation_time"].max())

    data = data.drop(columns=stored)[data["observation_time"] <= end]
    data = build_labels(data, horizons=tuple(horizons), as_of=cutoff)
    return data[~data["ticker"].isin(INDEX_TICKERS)].reset_index(drop=True), bool(stored)


def counts(data: pd.DataFrame, horizon: str, train: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, int]:
    """
    Вход: data, horizon, train - строки первого обучения, [start, end)
    Выход: {initial_train_rows, evaluation_rows, mature_evaluation_rows}; без обоих классов в train или без свечей в периоде - ValueError
    """
    ev = data[(data["observation_time"] >= start) & (data["observation_time"] < end)]
    if train[f"target_dir_{horizon}"].nunique() < 2 or ev.empty:
        raise ValueError(f"{horizon}: в первом обучении нужны оба класса, а в периоде оценки - свечи")
    return {
        "initial_train_rows": len(train),
        "evaluation_rows": len(ev),
        "mature_evaluation_rows": int(((ev[f"target_status_{horizon}"] == "OK") & (ev[f"target_known_at_{horizon}"] <= end)).sum()),
    }


def _prepare(config: dict, data_path: str | Path, *, with_eda: bool, allow_test: bool) -> tuple[pd.DataFrame, Scheduler, dict]:
    """
    Вход: config, data_path - исходный Parquet, with_eda - считать prepare_features(), allow_test
    Выход: (данные load() с признаками, scheduler, manifest без обучения)
    """
    start, end = check_config(config, allow_test)
    path = Path(data_path).resolve()
    data, stored = load(path, config["horizons"], end)
    base = feature_columns(data)
    requested = {key: requested_groups(key) for key in config["feature_sets"]}
    groups = feature_groups([g for subset in requested.values() for g in subset])
    catalog = {}
    if with_eda and groups:
        data, _ = prepare_features(data, groups=groups, catalog=catalog,
                                   forecast_options=config.get("forecast_options"),
                                   rl_options=config.get("rl_options"))
    grouped = {g: [k for k, info in catalog.items() if info["group"] == g] for g in groups}

    scheduler = make_scheduler(config)
    cutoff = initial_fit_cutoff(config, start)
    manifest = {
        "input": str(path),
        "data_sha256": sha256(path),
        "period": {"start": str(start), "end": str(end), "split": config.get("split", "val")},
        "base_features": base,
        "eda_features": grouped.get("eda", []),
        "feature_groups": grouped,
        "counts": {h: counts(data, h, training_frame(data, cutoff, h, scheduler), start, end) for h in config["horizons"]},
        "regenerated_stored_targets": stored,
        "initial_train_cutoff": str(cutoff),
        "versions": {p: importlib.metadata.version(p) for p in ("numpy", "pandas", "pyarrow", "catboost", "scikit-learn")},
        "config": config,
        "training_performed": False,
    }
    return data, scheduler, manifest


def preflight(config: dict, data_path: str | Path, *, allow_test: bool = False) -> dict:
    """
    Вход: config, data_path, allow_test
    Выход: manifest - проверка конфигурации, таргетов и размеров без обучения и без prepare_features()
    """
    _, _, manifest = _prepare(config, data_path, with_eda=False, allow_test=allow_test)
    return {**manifest, "status": "preflight_only_no_training", "eda_status": "safe feature API imported; full feature generation occurs in run"}


def fit_case(frame: pd.DataFrame, horizon: str, params: dict | None, *, case: Path, features: list[str], cleaner: AnomalyCleaner | None, cv: dict) -> Path:
    """
    Вход: frame - строки обучения, horizon, params, case - папка варианта, features, cleaner - границы обрезки или None, cv - cv_folds / cv_share для pretrain()
    Выход: путь к модели pretrain() в case/models; при cleaner обучение на обрезанных признаках, границы пишутся в метаданные модели
    """
    path = pretrain(cleaner.transform(frame) if cleaner else frame, horizon, params, model_dir=case / "models" / f"pretrain_{frame['observation_time'].max():%Y%m%dT%H%M%S}", features=features, **cv)
    if cleaner:
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        save_json(path.with_suffix(".json"), {**meta, "preprocessing": cleaner.to_dict()})
    return path


def audit_anomalies(data: pd.DataFrame, initial: pd.DataFrame, threshold: float, path: Path) -> pd.DataFrame:
    """
    Вход: data, initial - строки первого обучения, threshold - порог z-score, path - куда сохранить аудит
    Выход: флаги AnomalyDetectors, обученных на initial, для всех строк data; в path - флаги, принадлежность initial и тип аномалии
    """
    flags = AnomalyDetectors(threshold=threshold, seed=0).fit(initial).flags(data)
    audit = data[["ticker", "begin", "observation_time"]].join(flags)
    audit["initial_train"] = audit.index.isin(initial.index)
    audit["type"] = anomaly_type(anomaly_features(data), flags["statistical"] | flags["isolation_forest"])
    audit.to_parquet(path, index=False)
    return flags


def add_flags(preds: pd.DataFrame, data: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """
    Вход: preds из validate(), data, flags из audit_anomalies()
    Выход: preds с колонками флагов по (ticker, begin); attrs сохраняются
    """
    f = data[["ticker", "begin"]].join(flags).set_index(["ticker", "begin"])
    keys = pd.MultiIndex.from_frame(preds[["ticker", "begin"]])
    for c in flags:
        preds[c] = f[c].reindex(keys).to_numpy()
    return preds


def evaluate(preds: pd.DataFrame, policy: dict) -> tuple[pd.DataFrame, dict]:
    """
    Вход: preds из validate(), policy - параметры settle()
    Выход: (сделки, compute_metrics по eligible + profit_summary)
    """
    ok = preds["eligible"].astype(bool)
    trades, profit = evaluate_profit(preds, policy)
    return trades, {**compute_metrics(preds.loc[ok, "target"].to_numpy(float), preds.loc[ok, "p_up"].to_numpy(float)), **profit}


def slices(preds: pd.DataFrame, policy: dict) -> list[dict]:
    """
    Вход: preds, policy
    Выход: evaluate() по тикерам, годам и, если есть, по группам флагов аномалий
    """
    groups = [("ticker", preds["ticker"]), ("year", preds["observation_time"].dt.year)] + [(m, preds[m]) for m in FLAGS if m in preds]
    return [{"dimension": name, "group": bool(g) if name in FLAGS else g, **evaluate(preds.loc[idx], policy)[1]} for name, key in groups for g, idx in preds.groupby(key).groups.items()]


def save_result(directory: Path, preds: pd.DataFrame, policy: dict, descriptor: dict, manifest: dict, started: float, runs_dir: Path) -> dict:
    """
    Вход: directory - папка варианта, preds, policy, descriptor - model / horizon / features / anomaly_method, manifest, started - время старта,
          runs_dir - куда log_run пишет запуск
    Выход: строка сравнения; в directory - predictions, trades, metrics, training_events, slices; в log_run - фактические параметры
           итоговой модели (число деревьев и деревья по фолдам из final.json), у констант параметров нет
    """
    directory.mkdir(parents=True, exist_ok=True)
    events = preds.attrs.pop("training_events", [])
    trades, metrics = evaluate(preds, policy)
    preds.to_parquet(directory / "predictions.parquet", index=False)
    trades.to_parquet(directory / "trades.parquet", index=False)
    save_json(directory / "metrics.json", metrics)
    save_json(directory / "training_events.json", events)
    save_json(directory / "slices.json", slices(preds, policy))

    cfg = manifest["config"]
    meta = json.loads((directory / "final.json").read_text(encoding="utf-8")) if descriptor["model"] == "catboost" else {}
    log_run(
        model=descriptor["model"], horizon=descriptor["horizon"], split=manifest["period"]["split"], metrics=metrics,
        params=meta.get("params", {}), data_version=manifest["data_sha256"], features=descriptor["features"], notes=cfg.get("notes", ""), tags=["catboost-baseline"],
        extra={"anomaly_method": descriptor["anomaly_method"], "policy": policy, "mode": cfg.get("mode", "frozen"), "cv": meta.get("cv"), "artifact_dir": str(directory)},
        duration_sec=time.perf_counter() - started, runs_dir=runs_dir,
    )
    return {**descriptor, **metrics, "artifact_dir": directory.name}


def run_case(output: Path, data: pd.DataFrame, horizon: str, feature_set: str, method: str, initial: pd.DataFrame, scheduler: Scheduler, manifest: dict) -> tuple[Path, pd.DataFrame]:
    """
    Вход: output, data, horizon, feature_set - base[+группа...], method - keep | winsorized, initial - строки первого обучения, scheduler, manifest
    Выход: (папка варианта output/catboost_{horizon}_{features}_{method} с моделями и final.cbm, прогнозы validate())
    """
    cfg = manifest["config"]
    case = output / f"catboost_{horizon}_{feature_set.replace('+', '_')}_{method}"
    case.mkdir()
    cleaner = AnomalyCleaner(CLEAN_FEATURES).fit(initial) if method == "winsorized" else None
    features = manifest["base_features"] + [col for group in requested_groups(feature_set)
                                            for col in manifest["feature_groups"][group]]

    preds, _ = validate(
        data, pd.Timestamp(manifest["period"]["start"]), pd.Timestamp(manifest["period"]["end"]), horizon, scheduler=scheduler,
        pretrain_fn=partial(fit_case, case=case, features=features, cleaner=cleaner, cv={k: cfg[k] for k in ("cv_folds", "cv_share") if k in cfg}),
        model_cls=partial(OnlineModel, mode=cfg.get("online_mode", "recalibrate")), params=cfg.get("model_params"),
        final_model_path=case / "final.cbm", initial_train_cutoff=pd.Timestamp(manifest["initial_train_cutoff"]),
    )
    return case, preds


def run(config: dict, data_path: str | Path, output_dir: str | Path, *, allow_test: bool = False, runs_dir: str | Path = RUNS_DIR) -> Path:
    """
    Вход: config, data_path, output_dir - новая папка, allow_test, runs_dir - журнал запусков (иначе experiments/runs)
    Выход: output_dir с manifest, comparison.json, report.md, папкой на каждый вариант CatBoost (горизонт x признаки x обработка аномалий)
           и константами baseline_up / baseline_prior; запускать только на удалённом ноутбуке для обучения
    """
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    data, scheduler, manifest = _prepare(config, data_path, with_eda=True, allow_test=allow_test)
    save_json(output / "manifest.json", manifest)
    policy = config.get("trading_policy", {})
    results = []

    for h in config["horizons"]:
        initial = training_frame(data, pd.Timestamp(manifest["initial_train_cutoff"]), h, scheduler)
        flags = audit_anomalies(data, initial, config.get("anomaly_threshold", 3.5), output / f"anomalies_{h}.parquet") if config["anomaly_methods"] != ["keep"] else None
        reference = None

        for feature_set in config["feature_sets"]:
            for method in config["anomaly_methods"]:
                started = time.perf_counter()
                case, preds = run_case(output, data, h, feature_set, method, initial, scheduler, manifest)
                if flags is not None:
                    preds = add_flags(preds, data, flags)
                if reference is None:
                    reference = preds.copy()
                    reference.attrs = {}
                results.append(save_result(case, preds, policy, {"model": "catboost", "horizon": h, "features": feature_set, "anomaly_method": method}, manifest, started, Path(runs_dir)))

        for name, p in [("baseline_up", 1.0), ("baseline_prior", float(initial[f"target_dir_{h}"].mean()))]:
            results.append(save_result(output / f"{name}_{h}", reference.assign(p_up=p), policy, {"model": name, "horizon": h, "features": "constant", "anomaly_method": "keep"}, manifest, time.perf_counter(), Path(runs_dir)))

    save_json(output / "comparison.json", results)
    save_json(output / "manifest.json", {**manifest, "training_performed": True, "status": "completed"})
    write_report(output, results, manifest)

    return output


def write_report(output: Path, results: list[dict], manifest: dict) -> None:
    """
    Вход: output, results из run(), manifest
    Выход: None; report.md с хешем данных, периодом, таблицей вариантов и правилами сравнения
    """
    cols = ["model", "horizon", "features", "anomaly_method", "cem", "n_trades", "brier", "roc_auc"]
    rows = ["| " + " | ".join("не определено" if r.get(k) is None else f"{r[k]:.6g}" if isinstance(r[k], float) else str(r[k]) for k in cols) + " |" for r in results]
    lines = [
        "# CatBoost baseline", "",
        f"Датасет SHA256: `{manifest['data_sha256']}`. Период: {manifest['period']['start']} - {manifest['period']['end']}, правая граница исключена.", "",
        "| Модель | Горизонт | Признаки | Аномалии train | CEM | Сделок | Brier | ROC-AUC |",
        "|---|---|---|---|---:|---:|---:|---:|",
        *rows, "",
        *[f"- {n}" for n in REPORT_NOTES], "",
    ]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
