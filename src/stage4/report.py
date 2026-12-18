"""Data-driven Stage4 report assembly.

This module only renders aggregates returned by ``metrics.evaluate``; it never
creates placeholder results or opens the protected 2025+ test period.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .metrics import common_scored_rows, evaluate, evaluate_joined_oof
from ..data import normalize_timestamp


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(value)
    return value


def read_prediction_artifact(
    source: str | Path | pd.DataFrame,
    *,
    split: str,
    release: Mapping[str, Any] | None = None,
    row_ids: list | None = None,
    protocol: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Read an explicit CV/validation artifact with a pre-materialization cutoff.

    Test artifacts are opened only after the actual release proof validates.
    Explicit paths are mandatory: this reader never scans run directories.
    """
    if split == "test":
        from .holdout import validate_release
        if release is None:
            raise ValueError("test release proof artifacts are required before reading")
        proof = validate_release(**dict(release))
    elif split not in {"oof", "meta_cv"}:
        raise ValueError("v2 artifact split must be oof, meta_cv, or released test")
    if protocol is None or not {"B", "E"}.issubset(protocol):
        raise ValueError("artifact reader requires explicit v2 protocol B and E")
    boundary = normalize_timestamp(protocol["B"])
    end = normalize_timestamp(protocol["E"]) if split == "test" else boundary
    if not boundary < normalize_timestamp(protocol["E"]):
        raise ValueError("protocol requires B < E")
    if split == "test":
        frozen_protocol = proof["selection"]["protocol"]
        if any(normalize_timestamp(protocol[key]) != normalize_timestamp(frozen_protocol[key]) for key in ("B", "E")):
            raise ValueError("test reporting boundaries differ from the frozen release protocol")
    if isinstance(source, pd.DataFrame):
        frame = source.copy()
    else:
        filters: list[tuple] = []
        filters.append(("observation_time", "<", end))
        if split == "test":
            filters.append(("observation_time", ">=", boundary))
        if row_ids is not None:
            filters.append(("row_id", "in", list(row_ids)))
        frame = pd.read_parquet(source, engine="pyarrow", filters=filters or None)
    if row_ids is not None:
        frame = frame.loc[frame["row_id"].isin(row_ids)].copy()
    if frame.empty:
        raise ValueError("explicit prediction artifact has no scored rows")
    observed = pd.to_datetime(frame["observation_time"], utc=True, errors="coerce")
    if observed.isna().any():
        raise ValueError("artifact contains invalid observation times")
    observed_local = frame["observation_time"].map(normalize_timestamp)
    if observed_local.ge(end).any():
        raise ValueError("artifact crosses its authorized v2 cutoff")
    if split == "test" and not observed_local.ge(boundary).all():
        raise ValueError("test report must contain actual released B-E rows only")
    if split == "test":
        frozen = proof["selection"]
        bindings = {
            "source_hash": frozen["source_hash"],
            "data_hash": frozen["data_hash"],
            "selection_hash": frozen["_integrity"]["sha256"],
        }
        for name, expected in bindings.items():
            if name not in frame or not frame[name].astype(str).eq(str(expected)).all():
                raise ValueError(f"test prediction artifact lacks frozen {name} provenance")
    if "split" in frame and not frame["split"].astype(str).eq(split).all():
        inherited_walkforward = split in {"oof", "meta_cv"} and frame["split"].astype(str).eq("walkforward").all()
        if not inherited_walkforward:
            raise ValueError("artifact split does not match its explicit manifest split")
        if split == "meta_cv" and not {"fold", "meta_version", "p_final"}.issubset(frame):
            raise ValueError("meta-CV artifact needs saved fold, meta_version and p_final")
        frame = frame.copy()
        frame["split"] = split
    return frame


def _psi(train: np.ndarray, score: np.ndarray, bins: int = 10) -> float | None:
    train = train[np.isfinite(train)]
    score = score[np.isfinite(score)]
    if not len(train) or not len(score):
        return None
    quantiles = np.unique(np.quantile(train, np.linspace(0, 1, bins + 1)))
    if len(quantiles) == 1:
        center = float(quantiles[0])
        epsilon = max(1e-12, abs(center) * 1e-9)
        edges = np.array([-np.inf, center - epsilon, center + epsilon, np.inf])
    else:
        edges = np.concatenate(([-np.inf], quantiles, [np.inf]))
    train_counts, _ = np.histogram(train, edges)
    score_counts, _ = np.histogram(score, edges)
    train_rate = np.maximum(train_counts / len(train), 1e-12)
    score_rate = np.maximum(score_counts / len(score), 1e-12)
    return float(np.sum((score_rate - train_rate) * np.log(score_rate / train_rate)))


def covariate_drift(
    training_features: pd.DataFrame,
    scored_features: pd.DataFrame,
    *,
    feature_names: list[str] | None = None,
    bins: int = 10,
) -> dict[str, Any]:
    """Compute numeric train-to-score drift from actual feature frames."""
    names = feature_names or [
        col
        for col in training_features.columns
        if col in scored_features.columns
        and pd.api.types.is_numeric_dtype(training_features[col])
        and pd.api.types.is_numeric_dtype(scored_features[col])
    ]
    output: dict[str, Any] = {}
    for name in names:
        train_series, score_series = training_features[name], scored_features[name]
        missing = {
            "train_missing_fraction": float(train_series.isna().mean()),
            "score_missing_fraction": float(score_series.isna().mean()),
        }
        if not pd.api.types.is_numeric_dtype(train_series):
            train_distribution = train_series.astype("string").fillna("<missing>").value_counts(normalize=True)
            score_distribution = score_series.astype("string").fillna("<missing>").value_counts(normalize=True)
            categories = train_distribution.index.union(score_distribution.index)
            left = train_distribution.reindex(categories, fill_value=0).to_numpy(dtype=float)
            right = score_distribution.reindex(categories, fill_value=0).to_numpy(dtype=float)
            output[str(name)] = {
                "kind": "categorical",
                **missing,
                "total_variation": float(0.5 * np.abs(left - right).sum()),
                "psi": None,
                "train_distribution": train_distribution.to_dict(),
                "score_distribution": score_distribution.to_dict(),
            }
            continue
        train = pd.to_numeric(train_series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        score = pd.to_numeric(score_series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        finite_train, finite_score = train[np.isfinite(train)], score[np.isfinite(score)]
        output[str(name)] = {
            "kind": "numeric",
            **missing,
            "train_count": int(len(finite_train)),
            "score_count": int(len(finite_score)),
            "train_mean": float(finite_train.mean()) if len(finite_train) else None,
            "score_mean": float(finite_score.mean()) if len(finite_score) else None,
            "train_std": float(finite_train.std()) if len(finite_train) else None,
            "score_std": float(finite_score.std()) if len(finite_score) else None,
            "psi": _psi(train, score, bins=bins),
        }
    return {"features": output, "n_features": len(output), "bins": bins}


def _markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# CuML Stage4: фактический отчёт оценки",
        "",
        f"Статус: **{report['status']}**.",
        "Участники: unweighted pooled OOF ROC-AUC; meta: unweighted mean temporal-fold ROC-AUC. Экономика - диагностика.",
        "",
        "## Сводка по arms",
        "",
        "| Модель | Группа | Разбиение | Строки | ROC-AUC | CEM 5+5 | Baseline CEM | ΔCEM 5+5 | Сделки / baseline |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report.get("results", []):
        economics = item["metrics"]["economics"]["5+5bps"]
        baseline = item["metrics"].get("baseline", {}).get("economics", {}).get("5+5bps", {})
        comparison = item["metrics"].get("comparison", {})
        delta = comparison.get("absolute_delta_cem")
        lines.append(
            f"| {item['arm']} | {item.get('group', '')} | {item.get('split', '')} | "
            f"{item['metrics'].get('n_rows', 0)} | {item['metrics'].get('roc_auc')} | "
            f"{economics.get('cem')} | {baseline.get('cem')} | {delta} | "
            f"{economics['n_trades']} / {baseline.get('n_trades')} |"
        )
    lines.extend(["", "## Все сценарии расходов", "",
                  "| Модель | Расходы bps | CEM | Baseline CEM | ΔCEM | Сделки / baseline | Прибыль/вход | Прибыль/оборот |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for item in report.get("results", []):
        metrics = item["metrics"]
        for scenario in ("5+5bps", "0+0bps", "10+10bps"):
            economics = metrics["economics"][scenario]
            baseline = metrics.get("baseline", {}).get("economics", {}).get(scenario, {})
            delta = metrics.get("comparison", {}).get("by_cost", {}).get(scenario, {}).get("absolute_delta_cem")
            lines.append(f"| {item['arm']} | {scenario} | {economics['cem']} | {baseline.get('cem')} | {delta} | "
                         f"{economics['n_trades']} / {baseline.get('n_trades')} | "
                         f"{economics['profit_per_entry_notional']} | {economics['profit_per_turnover']} |")
    lines.extend(
        [
            "",
            "## Ограничения",
            "",
            "- Test [B,E) закрыт до lock и единого release; dev-артефакты не являются независимым test.",
            "- ΔCEM публикуется только при точном совпадении cohort и наличии сделок с обеих сторон.",
            "- Нет данных - это `not_run`, а не нулевой или выдуманный результат.",
        ]
    )
    return "\n".join(lines) + "\n"


def build_report(
    artifacts: Mapping[str, str | Path | pd.DataFrame],
    *,
    horizon: str,
    output_dir: str | Path,
    baselines: Mapping[str, str | Path | pd.DataFrame] | None = None,
    allow_test: bool = False,
    release: Mapping[str, Any] | None = None,
    split: str = "meta_cv",
    protocol: Mapping[str, Any] | None = None,
    policy: Mapping[str, Any] | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
    drift: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate actual artifacts and write JSON/Markdown report files."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for arm, source in artifacts.items():
        if split == "test" and not allow_test:
            raise ValueError("test reporting requires allow_test and a valid release proof")
        frame = read_prediction_artifact(source, split=split, release=release, protocol=protocol)
        baseline_source = (baselines or {}).get(arm)
        baseline = None
        if baseline_source is not None:
            baseline = read_prediction_artifact(baseline_source, split=split, release=release, protocol=protocol)
        metrics = evaluate(
            frame,
            baseline,
            horizon=horizon,
            cutoff=protocol["E"] if split == "test" else protocol["B"],
            policy=policy,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        results.append(
            {
                "arm": arm,
                "group": str(frame["group"].iloc[0]) if "group" in frame.columns and len(frame) else None,
                "split": str(frame["split"].iloc[0]) if "split" in frame.columns and len(frame) else None,
                "metrics": metrics,
            }
        )
    status = "final" if results and split == "test" and allow_test else ("not_final" if results else "not_run")
    report: dict[str, Any] = {
        "status": status,
        "horizon": horizon,
        "selection_metric": "roc_auc",
        "test_open": bool(allow_test and split == "test" and results),
        "split": split,
        "results": results,
        "drift": drift or {"status": "not_run", "reason": "feature frames not supplied"},
    }
    report = _jsonable(report)
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "report.md").write_text(_markdown(report), encoding="utf-8")
    return report


def summarize_update_events(path: str | Path) -> dict[str, Any]:
    """Summarize measured resource and anchor-drift fields, never infer missing ones."""
    events = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    fields = (
        "anchor_mean_abs_delta", "anchor_rms_delta", "anchor_p95_abs_delta",
        "anchor_direction_flip_rate", "anchor_mean_abs_delta_m0", "n_new", "n_groups",
        "elapsed_seconds", "fit_seconds", "update_seconds", "inference_seconds",
        "peak_ram_bytes", "peak_vram_bytes", "weights_bytes", "tree_count",
    )
    summary: dict[str, Any] = {"n_events": len(events), "fields": {}}
    for field in fields:
        values = [float(event[field]) for event in events if field in event and event[field] is not None]
        if values:
            numeric = np.asarray(values, dtype=float)
            if not np.isfinite(numeric).all():
                raise ValueError(f"nonfinite measured update field: {field}")
            summary["fields"][field] = {
                "count": len(values), "mean": float(numeric.mean()),
                "min": float(numeric.min()), "max": float(numeric.max()),
                "p95": float(np.percentile(numeric, 95)),
            }
        else:
            summary["fields"][field] = {"status": "not_recorded"}
    summary["status_counts"] = dict(pd.Series([event.get("status", "unspecified") for event in events], dtype=str).value_counts().items())
    return summary


def replay_report_manifest(manifest_path: str | Path, *, execute_explanations: bool = True) -> dict[str, Any]:
    """V2 report from explicit saved artifacts; never selects by test.

    Manifest: protocol={S,B,E}, meta_cv/test={1d:spec,1w:spec}.
    Each spec has predictions/baselines maps and members={arm:{id:path}},
    report_dir, optional family_pairs/pm_pairs/update_events.
    Same meta-CV scored row+fold intersection is used across plain and PM.
    """
    from .replay import replay_pair
    from .interpretation import compare_families
    from .metrics import _align_saved

    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = manifest_path.parent
    def resolve(value):
        path = Path(value)
        return path if path.is_absolute() else root / path
    protocol = manifest["protocol"]
    if set(manifest.get("meta_cv", {})) != {"1d", "1w"}:
        raise ValueError("v2 manifest requires saved meta_cv artifacts for BOTH horizons")
    release = None
    if manifest.get("test"):
        from .holdout import validate_release
        release = dict(manifest["release"])
        for name in ("selection_path", "release_path", "risk_report", "evidence", "audit", "protocol"):
            if isinstance(release[name], str):
                release[name] = resolve(release[name])
        validate_release(**release)
        if set(manifest["test"]) != {"1d", "1w"}:
            raise ValueError("test artifacts must cover BOTH frozen horizons")
    bundle = {
        "status": "not_final", "protocol": protocol, "reports": {}, "comparisons": {},
        "interpretation": [], "owner_decisions": manifest["owner_decisions"],
        "selection_policy": {"member": "unweighted_pooled_roc_auc", "meta": "unweighted_mean_fold_roc_auc",
                             "test": "descriptive_only_no_reselection"},
        "limitations": [
            "ОФЗ и банковская ликвидность: +1 календарный день - одобренное Стёпой исключение; историческое время раскрытия и vintages не подтверждены.",
            "Ключевая ставка исправляется календарём релизов; это не подтверждает PIT иных рядов.",
            "Meta-CV после member HPO - dev-оценка, не независимый test; квартальные scored blocks - согласованный инженерный выбор.",
            "Различия покрытия и pretrain plain/PM не позволяют выделить чистый эффект Polymarket.",
            "CEM - прибыль на независимую сделку, не доходность портфеля; пересекающиеся позиции коррелированы.",
        ],
    }
    for split in ("meta_cv", "test"):
        if split not in manifest:
            continue
        bundle["reports"][split] = {}
        cutoff = protocol["E"] if split == "test" else protocol["B"]
        for horizon, spec in manifest[split].items():
            raw = {arm: read_prediction_artifact(resolve(path), split=split, release=release, protocol=protocol)
                   for arm, path in spec["predictions"].items()}
            if split == "meta_cv":
                for frame in raw.values():
                    validate_meta_fold_rows(frame, protocol)
                artifacts, coverage = common_scored_rows(raw, horizon=horizon, cutoff=cutoff)
                for frame in artifacts.values():
                    validate_meta_fold_rows(frame, protocol)
            else:
                artifacts = raw
                coverage = {arm: {"available_rows": len(frame), "common_rows": len(frame), "excluded_rows": 0}
                            for arm, frame in raw.items()}
                first = next(iter(raw.values()))
                for frame in raw.values():
                    evaluate(first, frame, horizon=horizon, cutoff=cutoff, n_bootstrap=0)
            if set(artifacts) != set(spec["baselines"]):
                raise ValueError("every candidate needs its explicit same-cohort baseline")
            member_split = "test" if split == "test" else "oof"
            baselines = {}
            joined = {}
            for arm, frame in artifacts.items():
                baseline = read_prediction_artifact(resolve(spec["baselines"][arm]), split=split,
                                                     release=release, protocol=protocol)
                baselines[arm] = _align_saved(frame, baseline, horizon=horizon, member_id="baseline")
                members = {member: read_prediction_artifact(resolve(path), split=member_split,
                                                            release=release, protocol=protocol)
                           for member, path in spec["members"][arm].items()}
                if split == "meta_cv":
                    joined[arm] = evaluate_joined_oof(members, frame, horizon=horizon, cutoff=cutoff,
                                                      baseline=baselines[arm], n_bootstrap=0)
                else:
                    # An explicit common test block is diagnostic, not a CV objective.
                    test_frame = frame.assign(fold="released_test")
                    joined[arm] = evaluate_joined_oof(members, test_frame, horizon=horizon, cutoff=cutoff,
                                                      baseline=baselines[arm].assign(fold="released_test"), n_bootstrap=0)
                    joined[arm]["selection_metric"] = "none_test_is_descriptive"
                    joined[arm]["mean_fold_roc_auc"] = None
            report = build_report(artifacts, baselines=baselines, horizon=horizon,
                                  output_dir=resolve(spec["report_dir"]), split=split, protocol=protocol,
                                  allow_test=split == "test", release=release,
                                  n_bootstrap=int(manifest.get("n_bootstrap", 1000)))
            report.update(joined_oof=joined, coverage=coverage, update_diagnostics={
                arm: summarize_update_events(resolve(path)) for arm, path in spec.get("update_events", {}).items()
            })
            bundle["reports"][split][horizon] = report
            for pair in spec.get("family_pairs", []):
                key = f"{split}/{horizon}/{pair['candidate']}--{pair['second_family']}"
                bundle["comparisons"][key] = compare_families({
                    "candidate": artifacts[pair["candidate"]],
                    "second_family": artifacts[pair["second_family"]],
                }, horizon=horizon)
            for pair in spec.get("pm_pairs", []):
                paired = evaluate(artifacts[pair["candidate"]], artifacts[pair["counterpart"]],
                                  horizon=horizon, cutoff=cutoff, n_bootstrap=int(manifest.get("n_bootstrap", 1000)))
                bundle["comparisons"][f"{split}/{horizon}/{pair['candidate']}--{pair['counterpart']}"] = {
                    "paired": paired["comparison"], "training_periods": pair["training_periods"],
                    "interpretation": bundle["limitations"][3],
                }
    for pair in manifest.get("interpretation_pairs", []):
        def replay_spec(item):
            values = dict(item)
            for name in ("state_dir", "prediction_path", "background_path", "background_proof_path", "rows_path", "output_path"):
                values[name] = resolve(values[name])
            values["protocol"] = protocol
            if values.get("split", "meta_cv") == "test":
                if release is None:
                    raise ValueError("test explanation requires shared release proof")
                values["release"] = release
            return values
        destination = resolve(pair["output_path"])
        if execute_explanations:
            result = replay_pair(replay_spec(pair["candidate"]), replay_spec(pair["second_family"]), output_path=destination)
        else:
            result = json.loads(destination.read_text(encoding="utf-8"))
            if result.get("status") != "verified":
                raise ValueError("paired explanation artifact is not verified")
        bundle["interpretation"].append(result)
    if "test" in manifest:
        bundle["status"] = "released_test_descriptive_no_reselection"
    destination = resolve(manifest["output_path"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    bundle = _jsonable(bundle)
    destination.write_text(json.dumps(bundle, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    if manifest.get("notebook_path"):
        write_portable_notebook(bundle, resolve(manifest["notebook_path"]))
    return bundle


def validate_meta_fold_rows(frame: pd.DataFrame, protocol: Mapping[str, Any]) -> None:
    """Agreed engineering choice: common quarterly 2025 blocks, last ending at B."""
    starts = [pd.Timestamp(value) for value in ("2025-01-01", "2025-04-01", "2025-07-01", "2025-10-01")]
    boundary = normalize_timestamp(protocol["B"])
    if "fold" not in frame or frame["fold"].isna().any():
        raise ValueError("saved meta-CV rows require the approved fold start ID")
    observation = frame["observation_time"].map(normalize_timestamp)
    known = frame["target_known_at"].map(normalize_timestamp)
    assigned = pd.Series(False, index=frame.index)
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else boundary
        mask = observation.ge(start) & observation.lt(end)
        if mask.any():
            identifiers = frame.loc[mask, "fold"].map(normalize_timestamp)
            if not identifiers.eq(start).all() or not known.loc[mask].lt(end).all():
                raise ValueError("meta fold ID or strict label maturity disagrees with agreed quarterly blocks")
            assigned |= mask
    if not assigned.all():
        raise ValueError("meta-CV artifact includes rows outside the agreed scored blocks")
    actual_starts = set(frame["fold"].map(normalize_timestamp))
    if actual_starts != set(starts):
        raise ValueError("all four agreed scored meta-CV blocks are required")


def write_portable_notebook(bundle: Mapping[str, Any], path: str | Path) -> None:
    """Embed actual aggregates and explanations: no source/data/laptop dependency."""
    notebook = _portable_notebook(bundle)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(notebook, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")


def _portable_notebook(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Reuse the checked-in notebook source; replace only its bundle load line."""
    template = Path(__file__).resolve().parents[2] / "notebooks" / "stepan" / "stage4_final.ipynb"
    notebook = json.loads(template.read_text(encoding="utf-8"))
    embedded = json.dumps(_jsonable(bundle), ensure_ascii=False, allow_nan=False)
    replaced = 0
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        lines = cell["source"]
        if isinstance(lines, str):
            lines = lines.splitlines(keepends=True)
        for index, line in enumerate(lines):
            if line.startswith("bundle = json.loads("):
                lines[index] = "bundle = json.loads(" + repr(embedded) + ")\n"
                replaced += 1
        cell["source"] = lines
        cell["execution_count"] = None
        cell["outputs"] = []
    if replaced != 1:
        raise ValueError("portable notebook template needs exactly one bundle assignment")
    return notebook
