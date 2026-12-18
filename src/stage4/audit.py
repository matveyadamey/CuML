"""Observed G0 audit: vectorized scans and bounded chronological probes.

No model fit, source download or holdout read is performed here. The supplied
frame must already be a protected pre-B prefix. Feature callbacks independently rebuild
features from each bounded raw probe; an expanded-frame slice is not a rebuild.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from . import gates


class AuditBlocked(gates.GateBlocked):
    """The observed audit cannot establish a required G0 property."""


def _unknown(code, description, source, blocking=True):
    return {"code": code, "description": description, "blocking": blocking, "source": source}


def _datetime(series, timezone, pd):
    values = pd.to_datetime(series, errors="coerce")
    if values.dt.tz is None:
        if not timezone:
            raise AuditBlocked("naive timestamps require an explicit source timezone")
        values = values.dt.tz_localize(timezone, ambiguous="raise", nonexistent="raise")
    return values.dt.tz_convert("UTC")


def _stream_row_hash(ids):
    import hashlib
    digest = hashlib.sha256()
    count = 0
    for row_id in ids:
        value = str(row_id).encode("utf-8")
        digest.update(len(value).to_bytes(8, "big"))
        digest.update(value)
        count += 1
    return digest.hexdigest(), count


def _feature_frame(value, expected_rows, pd):
    if not isinstance(value, pd.DataFrame):
        value = pd.DataFrame(value)
    if len(value) != expected_rows:
        raise AuditBlocked("feature callback changed probe row count")
    return value.reset_index(drop=True)


def _same(left, right, pd, *, atol, rtol):
    try:
        pd.testing.assert_frame_equal(left, right, check_dtype=False, check_exact=False, atol=atol, rtol=rtol)
    except AssertionError:
        return False
    return True


def _probe(frame, obs, config, feature_fn, pd):
    columns = config.get("probe_columns")
    if not isinstance(columns, list) or not columns:
        return {"prefix_invariance": False, "future_perturbation": False, "samples": 0, "status": "NOT_RUN", "reason": "explicit raw probe_columns were not supplied"}
    if any(column not in frame.columns for column in columns):
        return {"prefix_invariance": False, "future_perturbation": False, "samples": 0, "status": "BLOCKED", "reason": "raw probe column is absent"}
    if feature_fn is None:
        return {"prefix_invariance": False, "future_perturbation": False, "samples": 0, "status": "NOT_RUN", "reason": "independent feature rebuild callback was not supplied"}
    max_rows = int(config.get("max_probe_rows", 512))
    if max_rows < 4 or max_rows > 4096:
        raise AuditBlocked("max_probe_rows must be between 4 and 4096")
    counts = obs.value_counts().sort_index()
    times = counts.index
    if len(times) < 3:
        return {"prefix_invariance": False, "future_perturbation": False, "samples": 0, "status": "NOT_RUN", "reason": "fewer than three distinct observation timestamps"}
    samples = []
    perturb_columns = list(dict.fromkeys(config.get("perturb_columns", []) + config.get("macro_columns", []) + [column for column in columns if str(column).startswith("target")]))
    if "close" in columns and "close" not in perturb_columns:
        perturb_columns.append("close")
    for fraction in (0.25, 0.5, 0.75):
        position = min(len(times) - 2, max(1, int((len(times) - 1) * fraction)))
        start = max(0, position - 1)
        end = position + 1
        while start > 0 and int(counts.iloc[start - 1:end + 1].sum()) <= max_rows:
            start -= 1
        if int(counts.iloc[start:end + 1].sum()) > max_rows:
            continue
        selected = frame.loc[(obs >= times[start]) & (obs <= times[end]), columns]
        # Only bounded rows and raw dependency columns are copied.
        order = obs.loc[selected.index].sort_values(kind="stable").index
        sample = selected.loc[order].copy()
        sample_times = obs.loc[order]
        cutoff = times[position]
        prefix_mask = sample_times <= cutoff
        prefix_count = int(prefix_mask.sum())
        if prefix_count == 0 or prefix_count == len(sample):
            continue
        original = _feature_frame(feature_fn(sample.copy()), len(sample), pd)
        truncated = _feature_frame(feature_fn(sample.loc[prefix_mask].copy()), prefix_count, pd)
        changed = sample.copy()
        changed_columns = []
        future_index = sample.index[~prefix_mask]
        for column in perturb_columns:
            if column not in changed or not pd.api.types.is_numeric_dtype(changed[column]):
                continue
            values = changed.loc[future_index, column]
            present_index = values.index[values.notna()]
            if len(present_index) == 0:
                continue
            present = changed.loc[present_index, column]
            if pd.api.types.is_bool_dtype(changed[column]):
                changed.loc[present_index, column] = ~present
            elif pd.api.types.is_integer_dtype(changed[column]) or column.startswith("target_dir"):
                # Binary labels/presence fields stay binary; count-like integer
                # fields stay integral. Missing values are never invented.
                changed.loc[present_index, column] = 1 - present if present.isin([0, 1]).all() else present + 1
            else:
                changed.loc[present_index, column] = present * 1.234567 + 0.123456
            available_column = config.get("availability_columns", {}).get(column)
            if available_column and available_column in changed:
                published = changed.loc[present_index, available_column].notna()
                # A changed macro value is a genuinely new future event, not
                # a contradictory revision of an already-seen publication ID.
                event_index = present_index[published.to_numpy()]
                changed.loc[event_index, available_column] = changed.loc[event_index, config.get("time_column", "observation_time")]
            changed_columns.append(column)
        perturbed = _feature_frame(feature_fn(changed), len(sample), pd)
        atol, rtol = float(config.get("probe_atol", 1e-10)), float(config.get("probe_rtol", 1e-10))
        samples.append({
            "cutoff": cutoff.isoformat(), "n_rows": len(sample), "prefix_rows": prefix_count,
            "columns": columns, "perturbed_columns": changed_columns,
            "prefix_equal": _same(original.iloc[:prefix_count].reset_index(drop=True), truncated, pd, atol=atol, rtol=rtol),
            "perturbation_equal": bool(changed_columns) and _same(original.iloc[:prefix_count].reset_index(drop=True), perturbed.iloc[:prefix_count].reset_index(drop=True), pd, atol=atol, rtol=rtol),
            "atol": atol, "rtol": rtol,
        })
    prefix_ok = bool(samples) and all(sample["prefix_equal"] for sample in samples)
    perturb_ok = bool(samples) and all(sample["perturbation_equal"] for sample in samples)
    return {"prefix_invariance": prefix_ok, "future_perturbation": perturb_ok, "samples": len(samples), "measurements": samples, "status": "PASS" if prefix_ok and perturb_ok else ("FAIL" if samples else "NOT_RUN")}


def run_g0_audit(source_path, *, frame, source_declaration, config, feature_fn, strict=False):
    """Measure supplied pre-holdout DataFrame; never materialize it as row dicts."""
    import pandas as pd

    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame)
    if frame.empty or not frame.columns.is_unique or not frame.index.is_unique:
        raise AuditBlocked("audit requires nonempty frame with unique columns/index")
    cfg = config.get("audit", config)
    unknowns = []
    actual_hash = gates.sha256_file(source_path)
    expected_hash = source_declaration.get("expected_data_sha256")
    hash_ok = actual_hash == expected_hash and actual_hash == gates.MOEX_DATA_SHA256
    if not hash_ok:
        unknowns.append(_unknown("SOURCE_HASH", "full source SHA-256 does not match the pinned MOEX source", "source_declaration.expected_data_sha256"))
    base_commit = source_declaration.get("base_git_commit")
    if base_commit != gates.STAGE4_BASE_COMMIT:
        unknowns.append(_unknown("BASE_COMMIT", "base git commit is not the pinned Stage4 base", "source_declaration.base_git_commit"))
    member = source_declaration.get("pm_member", {})
    bindings_ok = source_declaration.get("pm_archive_sha256") == gates.R05_PM_ARCHIVE_SHA256 and isinstance(member, Mapping) and all(member.get(key) == value for key, value in {"name": gates.R05_PM_MEMBER_NAME, "crc32": gates.R05_PM_MEMBER_CRC32, "sha256": gates.R05_PM_MEMBER_SHA256}.items())
    if not bindings_ok:
        unknowns.append(_unknown("PM_BINDING", "official PM archive/member bindings are absent or changed", "source_declaration"))
    required = cfg.get("required_columns", ["ticker", "begin", "observation_time", "row_id"])
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        unknowns.append(_unknown("SCHEMA_MISSING", f"required columns absent: {missing}", "frame.schema"))
    time_column = cfg.get("time_column", "observation_time")
    if time_column not in frame:
        raise AuditBlocked("observation_time column is absent")
    timezone = cfg.get("source_timezone")
    obs = _datetime(frame[time_column], timezone, pd)
    if obs.isna().any():
        unknowns.append(_unknown("TIME_NULL", "observation timestamps contain missing/unparseable values", time_column))
    holdout = pd.Timestamp(gates.B, tz="Europe/Moscow").tz_convert("UTC")
    if (obs >= holdout).any():
        raise AuditBlocked("G0 frame contains closed test rows at/after B")
    keys = [column for column in ("ticker", "begin") if column in frame]
    duplicates = int(frame.duplicated(keys).sum()) if len(keys) == 2 else None
    if duplicates is None or duplicates:
        unknowns.append(_unknown("DUPLICATE_KEYS", "ticker/begin key unavailable or duplicated", "frame.keys"))
    lineage = cfg.get("lineage", {})
    features = cfg.get("feature_columns", [])
    if not isinstance(lineage, Mapping) or not features or any(column not in lineage for column in features):
        unknowns.append(_unknown("LINEAGE", "not every allowlisted feature has a source lineage declaration", "config.audit.lineage"))
    forbidden = [column for column in features if str(column).startswith("target") or "known_at" in str(column) or "exit_price" in str(column)]
    availability = cfg.get("availability_columns", {})
    availability_results = {}
    for feature, column in availability.items():
        if column not in frame:
            availability_results[feature] = {"status": "NOT_RUN", "column": column}
            unknowns.append(_unknown("PUBLICATION_MISSING", f"availability column absent for {feature}", str(column)))
            continue
        values = _datetime(frame[column], timezone, pd)
        present = frame[feature].notna() if feature in frame else pd.Series(False, index=frame.index)
        failures = int((present & (values.isna() | (values > obs))).sum())
        availability_results[feature] = {"status": "PASS" if failures == 0 else "FAIL", "invalid_rows": failures, "column": column}
        if failures:
            unknowns.append(_unknown("PUBLICATION_FUTURE", f"{feature} is unavailable at prediction time for {failures} rows", str(column)))
    macro = cfg.get("macro_columns", [])
    if any(column not in availability for column in macro):
        unknowns.append(_unknown("PUBLICATION_NOT_MEASURED", "some macro predictors lack actual availability columns", "config.audit.availability_columns"))
    try:
        causal = _probe(frame, obs, cfg, feature_fn, pd)
    except (ValueError, TypeError, KeyError, AssertionError, AuditBlocked) as exc:
        causal = {"prefix_invariance": False, "future_perturbation": False, "samples": 0, "status": "BLOCKED", "reason": f"{type(exc).__name__}: {exc}"}
    if causal["status"] != "PASS":
        unknowns.append(_unknown("CAUSAL_PROBE", causal.get("reason", "independent truncated/future-perturbed probe did not pass"), "causal_checks"))
    cohorts = {group: {} for group in ("plain", "pm")}
    cohort_details = {group: {} for group in ("plain", "pm")}
    target_checks = {"definitions_verified": False, "known_at_verified": True, "no_future_fields": not forbidden, "known_at_rule": "<"}
    # Definition verification must come from an observed source-specific rebuild,
    # not from a nonempty target-column list.
    label_evidence = cfg.get("label_definition_evidence", {})
    if isinstance(label_evidence, Mapping) and label_evidence.get("verified") is True and label_evidence.get("observed_mismatches") == 0 and label_evidence.get("n_compared", 0) > 0:
        target_checks["definitions_verified"] = True
    else:
        unknowns.append(_unknown("LABEL_DEFINITION", "observed source-specific label rebuild comparison was not supplied", "config.audit.label_definition_evidence"))
    horizons = cfg.get("horizons", {})
    for horizon in ("1d", "1w"):
        spec = horizons.get(horizon, {})
        target = spec.get("target", f"target_dir_{horizon}")
        known = spec.get("known_at", f"target_known_at_{horizon}")
        eligible_column = spec.get("eligible")
        if target not in frame or known not in frame or "row_id" not in frame:
            target_checks["known_at_verified"] = False
            unknowns.append(_unknown(f"COHORT_{horizon}", "horizon target/known_at/row_id field is absent", "frame.schema"))
            continue
        known_at = _datetime(frame[known], timezone, pd)
        valid = frame[target].isin([0, 1]) & known_at.notna()
        if eligible_column:
            if eligible_column not in frame:
                unknowns.append(_unknown(f"ELIGIBILITY_{horizon}", "declared eligibility field absent", str(eligible_column)))
                continue
            valid &= frame[eligible_column].eq(True)
        invalid_timing = int((valid & (known_at <= obs)).sum())
        if invalid_timing:
            target_checks["known_at_verified"] = False
            unknowns.append(_unknown(f"TARGET_TIMING_{horizon}", f"{invalid_timing} targets were not strictly future-known", known))
        if f"target_status_{horizon}" in frame:
            valid &= frame[f"target_status_{horizon}"].eq("OK")
        for group, group_spec in gates.default_protocol()["groups"].items():
            start = pd.Timestamp(group_spec["S"], tz="Europe/Moscow").tz_convert("UTC")
            mask = valid & obs.ge(start) & obs.lt(holdout) & known_at.lt(holdout) & known_at.gt(obs)
            ids = frame.loc[mask, "row_id"].sort_values(kind="stable")
            if ids.duplicated().any():
                unknowns.append(_unknown(f"ROW_ID_{group}_{horizon}", "eligible walk-forward row_ids are duplicated", "row_id"))
            digest, n = _stream_row_hash(ids)
            cohorts[group][horizon] = digest
            cohort_details[group][horizon] = {"n_rows": n, "row_id_hash": digest, "start": group_spec["S"], "end": gates.B, "known_at_rule": "<", "target": target, "known_at": known}
            if n == 0:
                unknowns.append(_unknown(f"COHORT_EMPTY_{group}_{horizon}", "eligible mature walk-forward cohort is empty", "row_id"))
    policy = dict(cfg.get("policy", {}))
    vintage = policy.get("historical_vintages", {})
    if vintage.get("available") is False:
        unknowns.append(_unknown("NO_VINTAGES", "historical vintages and original intraday publications remain unconfirmed; owner approved nominal +1 calendar day for OFZ/liquidity without removing any row/column", "config.audit.policy", blocking=False))
    source = {"path": str(source_path), "source_commit": base_commit, "code_commit": source_declaration.get("code_commit", base_commit), "base_git_commit": base_commit, "data_sha256": actual_hash, "expected_data_sha256": expected_hash, "moex_data_sha256_prefix": gates.MOEX_DATA_SHA256_PREFIX, "schema_hash": gates.canonical_hash({str(column): str(dtype) for column, dtype in frame.dtypes.items()}), "pm_archive_sha256": source_declaration.get("pm_archive_sha256"), "pm_member": member}
    audit = {"schema_version": 2, "verified": True, "synthetic": False, "source": source, "source_hash_check": {"status": "PASS" if hash_ok else "BLOCKED", "actual": actual_hash, "expected": expected_hash}, "read_contract": {"predicate": "observation_time < B", "until": gates.B, "test_rows_materialized": int(obs.ge(holdout).sum())}, "row_count": len(frame), "time_min": obs.min().isoformat(), "time_max": obs.max().isoformat(), "columns": list(frame.columns), "missing_columns": missing, "duplicate_key_count": duplicates, "lineage": lineage, "causal_checks": causal, "target_checks": target_checks, "cohort_hashes": cohorts, "cohort_details": cohort_details, "publication_checks": availability_results, "policy": policy, "unknowns": unknowns}
    # The source scan is incomplete until production provenance attaches the
    # independently corrected five-field reference and working-code hashes.
    audit["audit_status"] = "BLOCKED" if any(item["blocking"] for item in unknowns) else "SOURCE_SCAN_COMPLETE"
    audit["data_gate"] = {"status": "NOT_RUN", "reason": "production provenance not yet attached"}
    if strict and audit["audit_status"] != "PASS":
        raise AuditBlocked("G0 is blocked; inspect measured audit.unknowns")
    return audit


def run_audit_and_emit(output_dir, *, source_path, frame, source_declaration, config, feature_fn, mode="audit", measured_checks=None, junit_paths=None, expected_tests=None, risk_sources=None, unknowns=None, decisions=None):
    """One runner/ops call producing observed audit plus v2 R01–R42 artifacts."""
    from .evidence import RISK_TEST_REQUIREMENTS, emit_gate_artifacts
    audit = run_g0_audit(source_path, frame=frame, source_declaration=source_declaration, config=config, feature_fn=feature_fn)
    checks = dict(measured_checks or {})
    checks["observed_g0"] = {"kind": "audit", "verified": True, "synthetic": False, "result": "BLOCKED", "observations": [f"source hash check: {audit['source_hash_check']['status']}", f"actual rows: {audit['row_count']}", "use production_gate_artifacts to attach complete measured provenance"], "risk_ids": ["R01"]}
    paths = dict(junit_paths or {})
    expected = dict(expected_tests or {})
    sources = {risk: list(ids) for risk, ids in (risk_sources or {}).items()}
    # A single focused Stage4 JUnit artifact is enough; case-level matching,
    # including parameterized families, remains mandatory.
    for risk, test_names in RISK_TEST_REQUIREMENTS.items():
        check_id = f"pytest_{risk}"
        expected[check_id] = test_names
        if "stage4" in paths:
            paths[check_id] = paths["stage4"]
        sources.setdefault(risk, []).append(check_id)
    for risk in checks["observed_g0"]["risk_ids"]:
        sources.setdefault(risk, []).append("observed_g0")
    prior = config.get("audit", config).get("prior_holdout_access")
    if prior is not None:
        audit["prior_holdout_access"] = prior
        # Context does not establish private activity or model-scoring use,
        # and cannot by itself close R36.
        audit["prior_holdout_scope"] = "tracked records only; no inference about private activity or scoring use"
    return emit_gate_artifacts(output_dir, mode=mode, audit=audit, measured_checks=checks, junit_paths=paths, expected_tests=expected, risk_sources=sources, unknowns=list(unknowns or []), decisions=decisions)


def _verify_key_rate_reference(raw, frame, *, cutoff):
    """Compare only five source fields against an independently corrected prefix."""
    import numpy as np
    import pandas as pd
    from Data.Parser.key_rate_availability import (
        MUTABLE_COLUMNS, KeyRateAvailabilityBlocked, correct_key_rate_prefix,
        correction_identity,
    )

    keys = ["ticker", "begin", "observation_time"]
    fields = list(MUTABLE_COLUMNS)
    identity = correction_identity()
    result = {
        "status": "BLOCKED", "identity": identity,
        "missing_raw_columns": sorted(set(keys + fields) - set(raw)),
        "missing_frame_columns": sorted(set(keys + fields) - set(frame)),
        "compared_rows": 0, "compared_cells": 0,
        "mismatched_rows": 0, "mismatched_cells": 0,
        "changed_by_column": {field: 0 for field in fields},
        "missing_reference_keys": 0,
    }
    if result["missing_raw_columns"] or result["missing_frame_columns"]:
        result["reason"] = "all five original key-rate fields and observation keys are required"
        return result
    if not raw.columns.is_unique or not frame.columns.is_unique:
        result["reason"] = "duplicate source columns"
        return result
    if raw.duplicated(keys).any() or frame.duplicated(keys).any():
        result["reason"] = "duplicate source keys"
        return result
    # Only the narrow raw source is copied by the shared corrector, never the
    # expanded feature frame. Complete antecedent history remains intact.
    reference_columns = keys + fields
    if "key_rate_revision_observed_at" in raw:
        reference_columns.append("key_rate_revision_observed_at")
    try:
        corrected, correction = correct_key_rate_prefix(
            raw[reference_columns], cutoff=cutoff,
        )
    except KeyRateAvailabilityBlocked as exc:
        result["reason"] = str(exc)
        return result
    result["helper_status"] = correction["status"]
    if correction["status"] != "PASS":
        result["reason"] = "shared correction did not establish a reference"
        return result
    for name in ("algorithm_version", "registry_file_sha256",
                 "registry_canonical_sha256", "source_sha256"):
        if correction.get(name) != identity.get(name):
            result["reason"] = "release registry or correction source changed during audit"
            return result
    reference_keys = pd.MultiIndex.from_frame(corrected[keys])
    actual_keys = pd.MultiIndex.from_frame(frame[keys])
    stock_reference = reference_keys[~corrected["ticker"].isin(["IMOEX", "MOEXFN"])]
    result["expected_stock_rows"] = len(stock_reference)
    result["missing_input_keys"] = int((~stock_reference.isin(actual_keys)).sum())
    positions = reference_keys.get_indexer(actual_keys)
    absent = positions < 0
    result["missing_reference_keys"] = int(absent.sum())
    if result["missing_input_keys"]:
        result["reason"] = "input omitted permitted source rows; old/truncated cache cannot establish v2 G0"
        return result
    if absent.any():
        result["reason"] = "input rows are absent from the corrected permitted source prefix"
        return result
    different_rows = np.zeros(len(frame), dtype=bool)
    for field in fields:
        actual = frame[field].reset_index(drop=True)
        expected = corrected[field].iloc[positions].reset_index(drop=True)
        same = actual.eq(expected) | (actual.isna() & expected.isna())
        different = ~same.fillna(False)
        count = int(different.sum())
        result["changed_by_column"][field] = count
        different_rows |= different.to_numpy(dtype=bool)
    result["compared_rows"] = len(frame)
    result["compared_cells"] = len(frame) * len(fields)
    result["mismatched_cells"] = sum(result["changed_by_column"].values())
    result["mismatched_rows"] = int(different_rows.sum())
    result["status"] = "PASS" if len(frame) and not result["mismatched_cells"] else "FAIL"
    result["reference_correction_changed_rows"] = correction["changed_rows"]
    result["reference_correction_changed_cells"] = correction["changed_cells"]
    return result


def production_gate_artifacts(output_dir, *, source_path, frame, metadata, config, pm_path, junit_path=None, mode="audit"):
    """Automatic production declarations and measured audit for runner/ops.

    Uses an Arrow-filtered narrow raw prefix to independently rebuild labels
    with index-calendar rows intact and strict pre-B protection. No native model fit is performed.
    """
    import numpy as np
    import pandas as pd
    from ..data import LEAKY_COLS, feature_columns, prepare
    from ..labels import build_labels
    from ..features import feature_groups, prepare_features
    from .data_features import PM_FEATURES, PM_TOPICS, RATIO_WINDOWS, _read_prefix, add_price_ratios, audit_frame
    from Data.Parser.key_rate_availability import MUTABLE_COLUMNS
    from .evidence import RISK_TEST_REQUIREMENTS, collect_tracked_access_evidence, emit_gate_artifacts

    declared_columns = metadata.get("feature_columns")
    if declared_columns is None:
        declared_columns = frame.attrs.get("base_feature_columns")
    columns = list(declared_columns if declared_columns is not None else feature_columns(frame))
    lineage = {}
    raw_features = set(frame.attrs.get("base_feature_columns", metadata.get("frame_attrs", {}).get("base_feature_columns", [])))
    ratio_names = {f"price_ratio_{window}" for window in RATIO_WINDOWS}
    catalog = metadata.get("feature_catalog", {})
    groups = metadata.get("identity", {}).get("groups", feature_groups(("expanded",)))
    for column in columns:
        if column in PM_FEATURES:
            topic = next((name for name in sorted(PM_TOPICS, key=len, reverse=True) if column.startswith(f"pm_{name}_")), None)
            lineage[column] = {"source": "official_pm", "topic": topic, "member": gates.R05_PM_MEMBER_NAME}
        elif column in ratio_names:
            lineage[column] = {"source": "src/stage4/data_features.py:add_price_ratios", "formula": "close / trailing calendar SMA", "window": column.removeprefix("price_ratio_")}
        elif column in raw_features:
            lineage[column] = {"source": "pinned MOEX 122-column input", "documentation": "Data/Data description.md", "data_sha256": gates.MOEX_DATA_SHA256}
        else:
            lineage[column] = {"source": "src/features.py:prepare_features", "catalog": catalog.get(column), "groups": groups}
    checks = {}
    unknowns = []
    # Reuse the same authorized narrow source read for labels and all five
    # key-rate fields, with indices and complete antecedent context preserved.
    narrow = ["ticker", "begin", "observation_time", "close"] + list(MUTABLE_COLUMNS)
    raw = _read_prefix(source_path, gates.B, columns=narrow)
    key_rate_reference = _verify_key_rate_reference(raw, frame, cutoff=gates.B)
    key_rate_ok = key_rate_reference["status"] == "PASS"
    checks["key_rate_reference"] = {
        "kind": "audit", "verified": True, "synthetic": False,
        "result": key_rate_reference["status"],
        "observations": [
            f"independent corrected source comparison: {key_rate_reference}",
            "scope: five key-rate fields only; no claim about other macro vintages",
        ],
        "measurements": key_rate_reference, "risk_ids": ["R03"],
    }
    if not key_rate_ok:
        unknowns.append(_unknown(
            "KEY_RATE_REFERENCE",
            "source key-rate fields differ from the independently corrected permitted prefix or are incomplete",
            "production_provenance.key_rate_reference",
        ))
    rebuilt = build_labels(raw, as_of=gates.B)
    reference = rebuilt.set_index(["ticker", "begin"])
    keys = pd.MultiIndex.from_frame(frame[["ticker", "begin"]])
    mismatches = 0
    compared = 0
    for horizon in ("1d", "1w"):
        for column in (f"target_dir_{horizon}", f"target_known_at_{horizon}", f"target_status_{horizon}", f"target_price_{horizon}"):
            if column not in frame or column not in reference:
                unknowns.append(_unknown("LABEL_FIELD", f"label reference field absent: {column}", "src.labels.build_labels"))
                continue
            left = frame[column].reset_index(drop=True)
            right = reference[column].reindex(keys).reset_index(drop=True)
            equal = left.eq(right) | (left.isna() & right.isna())
            mismatches += int((~equal).sum())
            compared += len(left)
    label_evidence = {"verified": True, "n_compared": compared, "observed_mismatches": mismatches, "source": "independent build_labels on strictly filtered raw prefix including IMOEX/MOEXFN"}
    checks["label_reference"] = {"kind": "audit", "verified": True, "synthetic": False, "result": "PASS" if compared and not mismatches else "FAIL", "observations": [f"compared {compared} label/known_at/status/price values against independent raw-prefix rebuild; mismatches={mismatches}"], "risk_ids": ["R04"]}
    del reference, rebuilt, raw
    # Compare official PM member values without expanding the 1400-column frame.
    pm_ok = False
    if pm_path is not None and gates.sha256_file(pm_path) == gates.R05_PM_MEMBER_SHA256:
        sidecar = _read_prefix(pm_path, gates.B, columns=["ticker", "begin", "observation_time"] + list(PM_FEATURES))
        duplicate_pm = bool(sidecar.duplicated(["ticker", "begin"]).any())
        if not duplicate_pm:
            sidecar = sidecar.set_index(["ticker", "begin"])
            pm_mismatches = 0
            active = pd.to_datetime(frame["observation_time"]).ge(pd.Timestamp("2022-12-22 18:00:00"))
            for column in PM_FEATURES:
                if column not in frame:
                    pm_mismatches += int(active.sum())
                    continue
                actual = frame.loc[active, column].to_numpy(dtype=float)
                expected = sidecar[column].reindex(keys[active]).to_numpy(dtype=float)
                pm_mismatches += int((~np.isclose(actual, expected, equal_nan=True, atol=1e-7, rtol=1e-6)).sum())
            for topic in PM_TOPICS:
                for suffix, driver in (("gap", "opening_gap"), ("peerlag", "peer_relative_lag_1h")):
                    cross = f"pm_{topic}_qd24h_x_{suffix}"
                    if cross not in frame or driver not in frame or f"pm_{topic}_qd24h" not in frame:
                        pm_mismatches += int(active.sum())
                        continue
                    actual = frame.loc[active, cross].to_numpy(dtype=float)
                    expected = (frame.loc[active, f"pm_{topic}_qd24h"] * frame.loc[active, driver]).astype("float32").to_numpy(dtype=float)
                    pm_mismatches += int((~np.isclose(actual, expected, equal_nan=True, atol=1e-7, rtol=1e-6)).sum())
            pm_ok = pm_mismatches == 0
            observations = [f"compared all 153 official PM fields by unique ticker/begin and verified qd24h x gap/peerlag; mismatches={pm_mismatches}"]
        else:
            observations = ["official PM member has duplicate ticker/begin keys"]
        del sidecar
    else:
        observations = ["official PM member path/hash was not available for a measured join comparison"]
    checks["official_pm_join"] = {"kind": "audit", "verified": True, "synthetic": False, "result": "PASS" if pm_ok else "BLOCKED", "observations": observations, "risk_ids": ["R01", "R08"]}
    available_map = {}
    macro_columns = []
    for column in columns:
        prefix = None
        if column.startswith("ofz_"):
            prefix = "zcyc"
        elif column.startswith("key_rate_"):
            prefix = "key_rate"
        elif column.startswith("liquidity_"):
            prefix = "liquidity"
        elif column.startswith(("rgbi_", "cny_", "gold_")):
            prefix = column.split("_", 1)[0]
        if prefix and not column.endswith("_is_missing"):
            macro_columns.append(column)
            available_map[column] = f"{prefix}_available_from"
    # Check every actual availability timestamp, including report metadata;
    # declared numeric source fields additionally require nonmissing availability.
    for column in frame.columns:
        if column.endswith("_available_from"):
            available_map.setdefault(column, column)
    publication_measurements = {}
    observation = pd.to_datetime(frame["observation_time"])
    for column in (name for name in frame.columns if name.endswith("_available_from")):
        values = pd.to_datetime(frame[column], errors="coerce")
        n_future = int((values.notna() & values.gt(observation)).sum())
        publication_measurements[column] = {"n_nonmissing": int(values.notna().sum()), "future_rows": n_future}
    hourly_ok = bool(pd.to_datetime(frame["observation_time"]).eq(pd.to_datetime(frame["begin"]) + pd.Timedelta(hours=1)).all())
    nominal_ok = True
    for prefix in ("zcyc", "liquidity"):
        date_column, available_column = f"{prefix}_source_date", f"{prefix}_available_from"
        if date_column not in frame or available_column not in frame:
            nominal_ok = False
            continue
        dates = pd.to_datetime(frame[date_column], errors="coerce")
        available = pd.to_datetime(frame[available_column], errors="coerce")
        valid = dates.notna() & available.notna()
        nominal_ok &= bool(valid.any() and available.loc[valid].ge(dates.loc[valid].dt.normalize() + pd.Timedelta(days=1)).all())
    pub_ok = key_rate_ok and hourly_ok and nominal_ok and bool(publication_measurements) and all(item["future_rows"] == 0 for item in publication_measurements.values())
    checks["source_publication"] = {"kind": "audit", "verified": True, "synthetic": False, "result": "PASS" if pub_ok else "BLOCKED", "observations": [f"hour-close equality={hourly_ok}; approved OFZ/liquidity +1 calendar day timing={nominal_ok}; independently corrected key-rate equality={key_rate_ok}", f"actual availability measurements: {publication_measurements}", "Owner approved retaining OFZ/liquidity with +1 calendar day; no rows or columns removed. Historical vintages and original publication times remain unconfirmed."], "risk_ids": ["R03", "R04"]}
    policy = {
        "moex_data_sha256_prefix": gates.MOEX_DATA_SHA256_PREFIX,
        "official_pm_source": gates.R05_OFFICIAL_PM_SOURCE,
        "ofz_next_day_nominal": {"status": "documented_nominal", "source": "Data/Data description.md; build_feature_store.py zcyc lag_days=1", "publication_checks": pub_ok},
        "liquidity": {"status": "documented_nominal", "source": "Data/Data description.md; build_feature_store.py liquidity lag_days=1", "publication_checks": pub_ok},
        "hour_close_market": {"status": "documented_nominal", "source": "MOEX ISS candle begin+1 hour, Europe/Moscow", "publication_checks": hourly_ok},
        "historical_vintages": {"available": False, "documented_limitation": True, "agreed_source": "user-selected pinned upstream data source (not specific vintage approval)", "unknowns": ["no archived original macro vintages; later revisions may be present"]},
        "publication_checks": pub_ok, "unknowns": ["OFZ/liquidity exact historical publication time is unknown; owner-approved nominal next calendar day", "market hour-close availability is nominal", "historical revisions lack archived vintages"],
        "macro_lag_protocol": {"decision": "USER_APPROVED", "lag_calendar_days": 1, "sources": ["zcyc", "liquidity"], "timing_verified": bool(pub_ok), "historical_vintages_verified": False, "caveat": "original historical publication times and archived vintages are unconfirmed; explicit owner exception retains OFZ/liquidity at nominal next calendar day without deleting rows or columns"},
    }
    # Rebuild deterministic non-model groups only. Forecast/RL are separately
    # guarded native fits and must supply their own causal evidence before HPO.
    probe_groups = [group for group in groups if group not in {"forecast", "rl"}]
    probe_catalog = {}
    probe_columns = [column for column in frame if column in raw_features or column in MUTABLE_COLUMNS or column in {"ticker", "begin", "observation_time", "open", "high", "low", "close", "volume", "value", "ohlc_is_valid"} or column.startswith("target_") or column.endswith("_available_from")]
    def feature_fn(sample):
        # Exclude original label fields from X, but perturb them in the probe
        # input to demonstrate they cannot affect generated predictors.
        raw_sample = sample.drop(columns=[column for column in sample if column.startswith("target_")])
        generated, added = prepare_features(raw_sample, groups=probe_groups, catalog=probe_catalog)
        generated = add_price_ratios(generated)
        names = [name for name in added if name in generated] + [f"price_ratio_{window}" for window in RATIO_WINDOWS]
        output = generated.set_index(["ticker", "begin"])[names]
        sample_keys = pd.MultiIndex.from_frame(sample[["ticker", "begin"]])
        return output.reindex(sample_keys).reset_index(drop=True)
    audit_cfg = {
        "required_columns": ["ticker", "begin", "observation_time", "row_id", "close"],
        "source_timezone": "Europe/Moscow", "feature_columns": columns, "lineage": lineage,
        "probe_columns": probe_columns, "macro_columns": macro_columns, "availability_columns": available_map,
        "perturb_columns": [name for name in probe_columns if name not in {"ticker", "begin", "observation_time"}],
        "max_probe_rows": 512, "label_definition_evidence": label_evidence, "policy": policy,
        "horizons": {h: {"target": f"target_dir_{h}", "known_at": f"target_known_at_{h}"} for h in ("1d", "1w")},
    }
    declaration = {"base_git_commit": gates.STAGE4_BASE_COMMIT, "code_commit": config.get("code_commit", "uncommitted-with-measured-source-hashes"), "expected_data_sha256": gates.MOEX_DATA_SHA256, "moex_data_sha256_prefix": gates.MOEX_DATA_SHA256_PREFIX, "pm_archive_sha256": gates.R05_PM_ARCHIVE_SHA256, "pm_member": {"name": gates.R05_PM_MEMBER_NAME, "crc32": gates.R05_PM_MEMBER_CRC32, "sha256": gates.R05_PM_MEMBER_SHA256}}
    audit = run_g0_audit(source_path, frame=frame, source_declaration=declaration, config=audit_cfg, feature_fn=feature_fn)
    src = Path(__file__).parents[1]
    code_files = [Path(__file__), Path(__file__).with_name("gates.py"), Path(__file__).with_name("evidence.py"), Path(__file__).with_name("data_features.py"), src / "labels.py", src / "features.py", src / "feature_bank.py", src / "feature_forecasts.py", src / "data.py"]
    audit["source"]["code_hashes"] = {str(path.relative_to(src)): gates.sha256_file(path) for path in code_files}
    audit["source"]["code_sha256"] = gates.canonical_hash(audit["source"]["code_hashes"])
    key_rate_reference["source_data_sha256"] = audit["source"]["data_sha256"]
    protocol = gates.default_protocol(audit["cohort_hashes"])
    readiness = {}
    frequency_coverage = {}
    for group, spec in protocol["groups"].items():
        group_columns = [c for c in columns if group == "pm" or not c.startswith("pm_")]
        teacher_start = str(frame.observation_time.min()) if group == "plain" else "2022-12-22T18:00:00"
        trajectory = {"name": group, "teacher_start": teacher_start,
                      "pretrain_start": spec["T0"], "pretrain_end": spec["S"]}
        for horizon in ("1d", "1w"):
            check = audit_frame(frame, group_columns, [trajectory], horizon=horizon, group=group)
            teacher_stage = check["stages"][f"{group}/teacher"]
            minimum_rows, minimum_days = (1000, 180) if group == "plain" else (256, 60)
            known = pd.to_datetime(frame[f"target_known_at_{horizon}"])
            mask = (frame.observation_time.ge(pd.Timestamp(teacher_start))
                    & frame.observation_time.lt(pd.Timestamp(spec["T0"]))
                    & known.lt(pd.Timestamp(spec["T0"]))
                    & frame[f"target_status_{horizon}"].eq("OK")
                    & frame[f"target_dir_{horizon}"].isin([0, 1]))
            times = frame.loc[mask, "observation_time"]
            days = int(times.dt.normalize().nunique())
            span_days = float((times.max() - times.min()).total_seconds() / 86400) if len(times) else 0.
            teacher_stage["independent_observed_days"] = days
            teacher_stage["calendar_span_days"] = span_days
            teacher_stage["min_rows_required"] = minimum_rows
            teacher_stage["min_days_required"] = minimum_days
            if teacher_stage["rows"] < minimum_rows or span_days < minimum_days:
                check["status"] = "BLOCKED"
                check["blockers"].append({"risk_id": "R09", "reason": "teacher context below fixed minimum", "rows": teacher_stage["rows"], "days": days})
            readiness[f"{group}/{horizon}"] = check
            start, end = pd.Timestamp(spec["S"]), pd.Timestamp(gates.B)
            frequencies = {}
            for frequency in spec["frequencies"][horizon]:
                step = pd.DateOffset(weeks=frequency) if horizon == "1d" else pd.DateOffset(months=frequency)
                base_step = pd.DateOffset(weeks=1) if horizon == "1d" else pd.DateOffset(months=1)
                first_due = start + step
                first_observation = frame.loc[frame.observation_time.ge(first_due) & frame.observation_time.lt(end), "observation_time"].min()
                remaining = bool(pd.notna(first_observation) and first_observation + base_step < end)
                frequencies[str(frequency)] = {"first_due": first_due.isoformat(),
                    "first_permitted_observation": first_observation.isoformat() if pd.notna(first_observation) else None,
                    "subsequent_base_step_before_B": remaining, "eligible_calendar": remaining}
                if not remaining:
                    check["status"] = "BLOCKED"
                    check["blockers"].append({"risk_id": "R09", "reason": "frequency lacks an update and subsequent scored base step", "frequency": frequency})
            frequency_coverage[f"{group}/{horizon}"] = frequencies
            if check["status"] != "PASS":
                unknowns.append(_unknown("TRAIN_CONTEXT", f"{group}/{horizon}: {check['blockers']}", "production_provenance.train_readiness"))
    audit["train_readiness"] = {"status": "PASS" if all(c["status"] == "PASS" for c in readiness.values()) else "BLOCKED",
                               "checks": readiness, "frequency_coverage": frequency_coverage,
                               "policy": "frozen source no_history guard; unknown all-empty fields block; no columns removed"}
    for name, description in probe_catalog.items():
        if name in lineage:
            lineage[name]["catalog"] = description
    audit["production_provenance"] = {"source_datacard": "Data/Data description.md", "feature_groups": groups, "probe_groups": probe_groups, "unprobed_native_fit_groups": [group for group in groups if group in {"forecast", "rl"}], "unverified_financial_columns": [name for name in LEAKY_COLS if name in columns], "pm_join_verified": pm_ok, "publication_measurements": publication_measurements, "label_reference": label_evidence, "upstream_source_regeneration": "prepared source rows are not archived-vintage source regeneration"}
    audit["production_provenance"]["key_rate_reference"] = key_rate_reference
    if audit["production_provenance"]["unverified_financial_columns"]:
        audit["unknowns"].append(_unknown("UNVERIFIED_FINANCE", "unverified numeric financial columns occur in allowlist", "feature_columns"))
    # Typed unprobed scopes are retained for downstream algorithm gates; G0
    # establishes source availability, not forecast/RL model correctness.
    audit["unknowns"].extend(unknowns)
    audit["prior_holdout_access"] = {
        "source": "prior tracked-log/notebook inspection supplied to this workstream",
        "scope": "50 tracked logs: 14 CV, 36 validation, 0 test; old notebooks mechanically read full files",
        "limitation": "does not establish model-scoring use or absence of private activity; not independently rerun by this audit",
    }
    checks["observed_g0"] = {"kind": "audit", "verified": True, "synthetic": False, "result": "NOT_RUN", "observations": [f"observed rows={audit['row_count']}; causal probe samples={audit['causal_checks']['samples']}", f"full pinned source hash checked: {audit['source_hash_check']['status']}", "v2 strict pre-B source/data scan; no model fit"], "risk_ids": ["R01", "R02", "R05", "R07", "R08"]}
    checks["train_context"] = {"kind": "audit", "verified": True, "synthetic": False,
        "result": audit["train_readiness"]["status"], "observations": [f"teacher/pretrain schemas, classes and frequency coverage: {audit['train_readiness']}"],
        "risk_ids": ["R07", "R09"]}
    checks["tracked_holdout_headers"] = collect_tracked_access_evidence(Path(__file__).parents[2])
    audit["test_exposure"] = {"status": checks["tracked_holdout_headers"]["result"],
        "scope": checks["tracked_holdout_headers"]["documentary_review"], "tracked_logs": checks["tracked_holdout_headers"]["tracked_logs"],
        "private_exposure": "UNKNOWN", "model_scoring_on_last_year": "NO_EVIDENCE_IN_REVIEWED_PUBLIC_MATERIAL"}
    try:
        gates.validate_data_gate(audit)
    except gates.GateError as exc:
        audit["audit_status"] = "BLOCKED"
        audit["data_gate"] = {"status": "BLOCKED", "reason": str(exc)}
    else:
        audit["audit_status"] = "PASS"
        audit["data_gate"] = {"status": "PASS"}
    checks["observed_g0"]["result"] = audit["audit_status"]
    expected = {f"pytest_{risk}": names for risk, names in RISK_TEST_REQUIREMENTS.items()}
    paths = {check: junit_path for check in expected} if junit_path is not None else {}
    sources = {}
    for check, record in checks.items():
        for risk in record["risk_ids"]:
            sources.setdefault(risk, []).append(check)
    for risk in RISK_TEST_REQUIREMENTS:
        sources.setdefault(risk, []).append(f"pytest_{risk}")
    return emit_gate_artifacts(output_dir, mode=mode, audit=audit, measured_checks=checks, junit_paths=paths, expected_tests=expected, risk_sources=sources,
        decisions={"R03": {"owner_decision": "USER_APPROVED: retain all OFZ/liquidity fields and rows with +1 calendar day; historical vintages and exact original publication times remain unconfirmed",
                           "remediation": "verify nominal lag, key-rate reference, publication joins and causal checks; retain vintage caveat"}})


__all__ = ["AuditBlocked", "run_g0_audit", "run_audit_and_emit", "production_gate_artifacts"]
