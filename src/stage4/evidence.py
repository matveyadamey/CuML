"""Observed v2 R01-R42 evidence and G0-G6 milestone artifacts."""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from collections.abc import Mapping

from . import gates


class EvidenceError(ValueError):
    """Malformed or unobserved evidence claim."""


def _test(module, name):
    return f"tests/test_stage4_{module}.py::{name}"


# Case IDs are actual consumer-behavior checks, not source-text wiring checks.
# Missing v2 cases remain NOT_RUN; v1 statuses never migrate to a new risk ID.
RISK_TEST_REQUIREMENTS = {
    "R02": ["tests/test_expanded_features.py::test_forecast_prefix_including_latest_candle_and_missing_values", "tests/test_expanded_features.py::test_rl_simultaneous_transitions_permutation_neutral_and_missing", "tests/test_expanded_features.py::test_expanded_causal_order_and_catalog", _test("online", "test_distinct_pretrain_strict_labels_resume_future_prefix"), "tests/test_stage4_online.py::test_fixed_params_causal_prefix_before_future_changes"],
    "R03": [_test("audit", "test_reference_rejects_nominal_midnight_even_when_available_before_observation"), _test("audit", "test_reference_matches_corrected_prefix_by_key_and_binds_registry_identities"), _test("audit", "test_future_macro_probe_creates_new_publication_preserves_nulls_and_binary_targets")],
    "R04": [_test("data", "test_v2_strict_maturity_excludes_labels_exactly_at_cutoff"), _test("audit", "test_g0_accepts_dev_2025_rows_before_actual_B_and_purges_labels_equal_B"), "tests/test_labels.py::test_observation_closure_is_begin_plus_hour_in_moscow", "tests/test_labels.py::test_cross_year_training_purges_weekly_label_until_mature"],
    "R05": [_test("data", "test_calendar_ratio_excludes_exact_left_boundary_and_other_tickers"), _test("data", "test_full_eight_month_window_remains_missing_without_prehistory")],
    "R07": [_test("data", "test_transform_never_learns_future_statistics_or_fabricates_absent_quote"), _test("data", "test_v2_structural_no_history_retains_columns_and_later_true_signals"), _test("teachers", "test_teacher_transform_records_strict_boundary_and_no_history_without_later_statistics")],
    "R08": [_test("online", "test_polynomial_terms_and_immutable_join")],
    "R10": [_test("teachers", "test_frozen_cross_family_shap_has_raw_logit_additivity_and_native_reload"), _test("teachers", "test_teacher_transform_records_strict_boundary_and_no_history_without_later_statistics")],
    "R11": [_test("teachers", "test_frozen_cross_family_shap_has_raw_logit_additivity_and_native_reload")],
    "R14": [_test("online", "test_distinct_pretrain_strict_labels_resume_future_prefix"), _test("online", "test_failed_update_rolls_back_without_consuming_ids"), _test("online", "test_minimum_batch_and_single_class_retain_ids"), _test("online", "test_converged_noop_consumes_batch_once")],
    "R15": [_test("online", "test_distinct_pretrain_strict_labels_resume_future_prefix")],
    "R16": [_test("online", "test_calendar_frequency_caps_and_batch_local_pairs")],
    "R19": [_test("models", "test_ts_stability_and_weighted_bce_gradient_matches_finite_differences"), _test("models", "test_penalties_change_real_multistep_updates_and_anchor_drift")],
    "R20": [_test("models", "test_union_coalesces_shared_row_id_and_adds_both_objective_roles"), _test("models", "test_external_boost_union_gradient_adds_anchor_and_ts_contributions"), _test("online", "test_weights_do_not_use_future_intraday_counts")],
    "R21": [_test("models", "test_proximal_l1_shrinks_an_irrelevant_coefficient_to_exact_zero"), _test("models", "test_reference_elastic_net_without_ts_or_upd"), _test("online", "test_static_polynomial_meta_causal_folds_and_reload")],
    "R23": [_test("models", "test_actual_pretrain_update_clone_and_native_reload"), _test("models", "test_penalties_change_real_multistep_updates_and_anchor_drift"), _test("models", "test_external_leaf_l2_effect_and_margin")],
    "R25": [_test("models", "test_v2_online_step_is_not_pretrain_step_and_individual_members_are_independent"), _test("online", "test_distinct_pretrain_strict_labels_resume_future_prefix"), _test("runner", "test_exact_architectures_have_independent_frequency_studies")],
    "R28": [_test("online", "test_polynomial_terms_and_immutable_join"), _test("online", "test_static_polynomial_meta_causal_folds_and_reload")],
    "R29": [_test("online", "test_static_polynomial_meta_causal_folds_and_reload")],
    "R31": [_test("gates", "test_lock_binds_all_member_configs_and_is_immutable"), _test("gates", "test_test_release_explicit_single_use_and_mutation_detected"), _test("data", "test_selection_reader_corrects_rate_before_derived_generation_and_keeps_source_bytes"), "tests/test_stage4_online.py::test_synthetic_holdout_isolated_from_member_hpo_oof_meta"],
    "R32": [_test("online", "test_test_continuation_keeps_late_labels_schedule_and_no_pretrain"), _test("online", "test_static_polynomial_meta_causal_folds_and_reload")],
    "R37": ["tests/test_profit.py::test_long_short_round_trip_costs_and_normalized_profit", "tests/test_profit.py::test_no_trade_and_empty_summaries_leave_cem_undefined", "tests/test_metrics.py::test_invalid_probabilities_or_labels_are_rejected"],
    "R38": [_test("online", "test_atomic_event_pointer_cut_and_integrity"), _test("online", "test_distinct_pretrain_strict_labels_resume_future_prefix"), _test("models", "test_actual_pretrain_update_clone_and_native_reload")],
    "R41": [_test("runner", "test_exact_architectures_have_independent_frequency_studies"), _test("online", "test_static_polynomial_meta_causal_folds_and_reload"), _test("models", "test_v2_online_step_is_not_pretrain_step_and_individual_members_are_independent")],
}


def _normal_status(value):
    mapping = {"PASS": "PASS", "passed": "PASS", "observed": "PASS", "verified": "PASS", "FAIL": "FAIL", "failed": "FAIL", "BLOCKED": "BLOCKED", "blocked": "BLOCKED", "NOT_RUN": "NOT_RUN", "not_run": "NOT_RUN", "skipped": "NOT_RUN"}
    if value not in mapping:
        raise EvidenceError(f"unknown evidence status {value!r}")
    return mapping[value]


def _case_matches(case, expected):
    path, name = expected.rsplit("::", 1)
    actual = case.get("name", "")
    if actual != name and actual.split("[", 1)[0] != name:
        return False
    klass = case.get("classname", "").replace("\\", "/")
    stem = path.removesuffix(".py").replace("\\", "/")
    return klass in {stem, stem.replace("/", "."), Path(stem).name} or klass.replace(".", "/") == stem


def collect_junit_results(junit_paths, expected_tests):
    results = {}
    for check_id, expected in expected_tests.items():
        if not isinstance(expected, (list, tuple)) or not expected or any("::" not in x for x in expected):
            raise EvidenceError("expected test cases must be explicit nodeids")
        value = junit_paths.get(check_id)
        record = {"kind": "test", "verified": True, "synthetic": True, "scope": "fixture", "result": "NOT_RUN", "observations": [], "tests": [], "matched_tests": [], "source": str(value) if value else "not supplied"}
        if value is None:
            record["observations"] = ["JUnit artifact not supplied; no tests claimed"]
            results[check_id] = record; continue
        try:
            root = ET.parse(value).getroot()
        except (OSError, ET.ParseError) as exc:
            record["result"] = "FAIL"; record["observations"] = [f"JUnit unreadable: {type(exc).__name__}"]
            results[check_id] = record; continue
        cases = list(root.iter("testcase")); statuses = []; missing = []
        for nodeid in expected:
            matches = [case for case in cases if _case_matches(case, nodeid)]
            if not matches:
                missing.append(nodeid); statuses.append("NOT_RUN"); continue
            for case in matches:
                state = "FAIL" if case.find("failure") is not None or case.find("error") is not None else ("NOT_RUN" if case.find("skipped") is not None else "PASS")
                statuses.append(state)
                record["tests"].append({"nodeid": nodeid, "actual_name": case.get("name"), "status": state})
            record["matched_tests"].append(nodeid)
        record["result"] = "FAIL" if "FAIL" in statuses else ("NOT_RUN" if "NOT_RUN" in statuses else "PASS")
        record["observations"] = [f"parsed actual JUnit: {len(cases)} cases; {len(record['matched_tests'])}/{len(expected)} required nodeids matched"]
        record["missing_tests"] = missing; record["artifact_sha256"] = gates.sha256_file(value)
        results[check_id] = record
    return results


def _validate_check(check_id, record):
    if not isinstance(record, Mapping):
        raise EvidenceError(f"{check_id} requires structured measurements")
    result = dict(record); result["result"] = _normal_status(record.get("result"))
    if result["result"] == "PASS" and (record.get("verified") is not True or record.get("path_only") is True):
        raise EvidenceError(f"unverified/path-only PASS {check_id}")
    if not isinstance(record.get("synthetic"), bool) or not record.get("observations"):
        raise EvidenceError(f"scope/observations missing for {check_id}")
    risks = record.get("risk_ids", [])
    if any(risk not in gates.RISK_IDS for risk in risks):
        raise EvidenceError("v1/unknown risk ID cannot migrate")
    if record.get("synthetic") is True and any(risk not in gates.FIXTURE_RISKS for risk in risks):
        raise EvidenceError("synthetic checks cannot establish real source provenance")
    result["check_id"] = check_id
    return result


def _atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload); handle.flush(); os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


def _combined(records):
    if not records:
        return "NOT_RUN", None
    statuses = [r["result"] for r in records]
    status = "FAIL" if "FAIL" in statuses else ("BLOCKED" if "BLOCKED" in statuses else ("NOT_RUN" if "NOT_RUN" in statuses else "PASS"))
    if status != "PASS":
        return status, None
    synthetic = all(r.get("synthetic") for r in records)
    result = {"kind": "test" if synthetic else "audit", "verified": True, "synthetic": synthetic, "scope": "fixture" if synthetic else "real_data", "result": "PASS", "observations": [s for r in records for s in r["observations"]], "tests": [t for r in records for t in r.get("tests", [])], "source_checks": [r["check_id"] for r in records]}
    return status, result


def emit_gate_artifacts(output_dir, *, mode, audit, measured_checks, junit_paths=None, expected_tests=None, risk_sources=None, unknowns=None, decisions=None):
    if mode not in {"audit", "fixture", "smoke", "real_smoke", "profile", "hpo-members", "replay-members", "hpo-meta", "lock", "test"}:
        raise EvidenceError(f"unknown v2 evidence phase {mode}")
    checks = {name: _validate_check(name, record) for name, record in measured_checks.items()}
    # Preserve only measured milestones; never embed an old data audit into its
    # replacement, or carry old per-risk statuses across an audit refresh.
    prior_path = Path(output_dir) / "evidence.json"
    if prior_path.is_file():
        try:
            prior = json.loads(prior_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise EvidenceError("existing evidence artifact is corrupt") from exc
        if prior.get("schema_version") == 2:
            for name, record in prior.get("checks", {}).items():
                if "milestone" in record and name not in checks:
                    checks[name] = _validate_check(name, record)
    for name, record in collect_junit_results(junit_paths or {}, expected_tests or {}).items():
        checks[name] = _validate_check(name, record)
    unknowns = list(audit.get("unknowns", [])) + [u for u in (unknowns or []) if u not in audit.get("unknowns", [])]
    for unknown in unknowns:
        if not isinstance(unknown, Mapping) or not isinstance(unknown.get("blocking"), bool) or not all(unknown.get(k) for k in ("code", "description", "source")):
            raise EvidenceError("unknowns require typed code/description/source/blocking")
    sources = {risk: [] for risk in gates.RISK_IDS}
    for name, record in checks.items():
        for risk in record.get("risk_ids", []): sources[risk].append(name)
    for risk, names in (risk_sources or {}).items():
        if risk not in gates.RISK_IDS: raise EvidenceError("unknown risk source")
        sources[risk] = list(dict.fromkeys(names))
    by_risk = {}; rows = []; decisions = dict(decisions or {})
    old_report = Path(output_dir) / "risk_report.json"
    if "R03" not in decisions and old_report.is_file():
        try:
            old = json.loads(old_report.read_text(encoding="utf-8"))
            if old.get("schema_version") == 2:
                entry = next((r for r in old["risks"] if r["risk_id"] == "R03"), {})
                if entry.get("owner_decision", "").startswith("USER_APPROVED:"):
                    decisions["R03"] = {key: entry[key] for key in ("owner_decision", "remediation")}
        except (OSError, json.JSONDecodeError, KeyError) as exc:
            raise EvidenceError("existing v2 owner-decision artifact is corrupt") from exc
    for risk in gates.RISK_IDS:
        names = sources[risk]
        if any(name not in checks for name in names): status, combined = "NOT_RUN", None
        else: status, combined = _combined([checks[name] for name in names])
        if combined is not None and combined.get("synthetic") is True and risk not in gates.FIXTURE_RISKS:
            # A green algorithm fixture cannot certify real source availability.
            status, combined = "NOT_RUN", None
        by_risk[risk] = combined
        decision = decisions.get(risk, {})
        if isinstance(decision, str): decision = {"owner_decision": decision}
        rows.append({"risk_id": risk, "priority": gates.RISK_PRIORITIES[risk], "status": status,
                     "evidence_path": f"evidence.json#by_risk/{risk}", "affected_arms": decision.get("affected_arms", list(gates.ARM_IDS)),
                     "remediation": decision.get("remediation", "retain exact measured scope" if status == "PASS" else "produce missing observed v2 evidence for the applicable phase"),
                     "owner_decision": decision.get("owner_decision", "not supplied; no approval inferred")})
    by_risk["_milestones"] = {record["milestone"]: record for record in checks.values() if "milestone" in record}
    report = {"schema_version": 2, "risks": rows}
    gates.validate_risk_report(report); gates.validate_evidence(report, by_risk)
    data_audit = dict(audit); data_audit["unknowns"] = unknowns
    if audit.get("synthetic") is True:
        data_audit["data_gate"] = {"status": "NOT_APPLICABLE", "reason": "fixture is not a real-data G0 audit"}
    else:
        try: gates.validate_data_gate(data_audit)
        except gates.GateError as exc:
            data_audit["data_gate"] = {"status": "BLOCKED", "reason": str(exc)}; data_audit["audit_status"] = "BLOCKED"
        else:
            data_audit["data_gate"] = {"status": "PASS"}; data_audit["audit_status"] = "PASS"
    gate_status = {}
    row_by_id = {r["risk_id"]: r for r in rows}
    for gate, required in gates.GATE_RISKS.items():
        states = [row_by_id[r]["status"] for r in required]
        gate_status[gate] = "FAIL" if "FAIL" in states else ("BLOCKED" if "BLOCKED" in states else ("NOT_RUN" if "NOT_RUN" in states else "PASS"))
    evidence = {"schema_version": 2, "mode": mode, "checks": checks, "by_risk": by_risk, "gate_status": gate_status, "unknowns": unknowns}
    output = Path(output_dir)
    _atomic_json(output / "data_audit.json", data_audit); _atomic_json(output / "evidence.json", evidence); gates.write_risk_report(output / "risk_report.json", report)
    return {"data_audit": data_audit, "evidence": evidence, "evidence_by_risk": by_risk, "risk_report": report, "unknowns": unknowns,
            "paths": {name: output / f"{name}.json" for name in ("data_audit", "evidence", "risk_report")}}


def collect_tracked_access_evidence(repo_root):
    import hashlib
    counts = {"total": 0, "cv": 0, "validation": 0, "test": 0, "unknown": 0}; records = []
    for path in sorted((Path(repo_root) / "experiments" / "runs").glob("*.json")):
        header = []; split = None
        with path.open(encoding="utf-8") as handle:
            for _ in range(20):
                line = handle.readline()
                if not line or re.match(r'\s*"metrics"\s*:', line): break
                header.append(line)
                match = re.match(r'\s*"split"\s*:\s*"(cv|val|validation|test)"', line)
                if match: split = match.group(1); break
        kind = "validation" if split in {"val", "validation"} else split
        counts["total"] += 1; counts[kind if kind in counts else "unknown"] += 1
        records.append({"path": path.relative_to(repo_root).as_posix(), "declared_split": split, "header_sha256": hashlib.sha256("".join(header).encode()).hexdigest()})
    return {"kind": "tracked_log_review", "verified": True, "synthetic": False, "result": "BLOCKED" if counts["test"] else ("PASS" if counts["total"] and not counts["unknown"] else "NOT_RUN"), "observations": [f"measured tracked headers only: {counts}", "public documentary review covered 7 published branches and 4 PRs; no evidence of HPO on the last year found", "old notebook source read full files mechanically; no inference that loaded holdout was used for scoring", "private exposure remains unknown; document-limited evidence does not prove absence"], "private_activity_asserted": False, "tracked_logs": counts, "records": records, "documentary_review": {"branches": 7, "pull_requests": 4, "main": "2cd9dbd419bb2c83ea14f25740b84124c5536aa8", "scope": "code/source cells/headers only; not metrics or data", "finding": "no observed last-year HPO use; private exposure unknown", "links": ["https://github.com/matveyadamey/CuML/tree/2cd9dbd419bb2c83ea14f25740b84124c5536aa8", "https://github.com/matveyadamey/CuML/pull/3"]}, "risk_ids": ["R31"]}


def _positive(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def refresh_operational_evidence(output_dir, *, mode, manifest_path, junit_path=None):
    output = Path(output_dir)
    try:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        audit = json.loads((output / "data_audit.json").read_text(encoding="utf-8")) if (output / "data_audit.json").is_file() else {"schema_version": 2, "synthetic": True, "scope": "fixture-only; official rows not read"}
        previous = json.loads((output / "evidence.json").read_text(encoding="utf-8")) if (output / "evidence.json").is_file() else {"schema_version": 2, "checks": {}}
    except (OSError, json.JSONDecodeError) as exc: raise EvidenceError("unreadable operational artifacts") from exc
    if mode not in {"smoke", "real_smoke"} and audit.get("synthetic") is True:
        raise EvidenceError("real operational milestone requires an existing real G0 audit")
    if manifest.get("schema_version") != 2: raise EvidenceError("v1 manifests cannot establish v2 milestones")
    checks = {k: v for k, v in previous.get("checks", {}).items() if not k.startswith("pytest_")}
    status = "BLOCKED"; measurements = {}; milestone = "smoke" if mode in {"smoke", "real_smoke"} else mode
    if milestone == "smoke":
        arms = manifest.get("arms", {})
        valid = set(arms) == set(gates.ARM_IDS) and manifest.get("fixture") is True and manifest.get("official_rows_read") == 0
        for arm, record in arms.items():
            ok = isinstance(record, Mapping) and _positive(record.get("wall_seconds")) and all(record.get(k) is True for k in ("checkpoint_verified", "resume_verified", "frozen_meta_verified")) and bool(record.get("member_ids"))
            valid &= ok
            if ok: measurements[arm] = {k: record[k] for k in ("wall_seconds", "checkpoint_verified", "resume_verified", "frozen_meta_verified", "member_ids")}
        status = "PASS" if valid and manifest.get("status") == "COMPLETED" else "BLOCKED"
    elif milestone == "profile":
        pairs = set(); valid = True
        for member, record in manifest.get("members", {}).items():
            arm = record.get("arm_id", "")
            group = record.get("group", gates.ARM_GROUPS.get(arm))
            family = record.get("family", "cb" if "_cb" in arm else ("lr" if "_lr" in arm else None))
            ok = _positive(record.get("wall_seconds")) and record.get("checkpoint_verified") is True and record.get("complete_walkforward") is True
            valid &= ok
            if ok: pairs.add((group, family)); measurements[member] = dict(record)
        meta = manifest.get("meta", {})
        resources = manifest.get("resource_measurements", {})
        valid &= pairs >= {(g, f) for g in ("plain", "pm") for f in ("lr", "cb")}
        valid &= set(meta) == {"plain", "pm"} and all(isinstance(item, Mapping) and _positive(item.get("wall_seconds")) for item in meta.values())
        peak = resources.get("peak_rss_bytes", max((r.get("process_peak_rss_bytes", r.get("rss_bytes", 0)) for r in measurements.values()), default=0))
        disk = resources.get("disk_bytes", sum(r.get("disk_bytes", 0) for r in measurements.values()))
        valid &= _positive(peak) and _positive(disk)
        measurements = {"members": measurements, "meta": meta, "peak_rss_bytes": peak, "disk_bytes": disk}
        status = "PASS" if valid and manifest.get("status") == "COMPLETED" else "BLOCKED"
    elif milestone in {"replay-members", "hpo-meta"}:
        records = manifest.get("members" if milestone == "replay-members" else "arms", {})
        complete = bool(records) and (milestone != "hpo-meta" or set(records) == set(gates.ARM_IDS))
        complete &= all(r.get("checkpoint_verified") is True and _positive(r.get("wall_seconds")) for r in records.values())
        status = "PASS" if complete and manifest.get("status") == "COMPLETED" else "BLOCKED"; measurements = records
    else: raise EvidenceError(f"unsupported measured milestone {mode}")
    checks[f"measured_{milestone}"] = {"kind": "runtime", "result": status, "verified": True, "synthetic": milestone == "smoke", "scope": "fixture" if milestone == "smoke" else "real_data", "observations": [f"actual v2 {milestone} manifest {manifest_path}; measured status {status}", "completion only establishes the recorded checks; no quality or resource authorization inferred"], "measurements": measurements, "manifest_sha256": gates.sha256_file(manifest_path), "milestone": milestone, "authorization_granted": False, "risk_ids": []}
    expected = {f"pytest_{risk}": names for risk, names in RISK_TEST_REQUIREMENTS.items()}; paths = {name: junit_path for name in expected} if junit_path else {}
    sources = {}
    for name, record in checks.items():
        for risk in record.get("risk_ids", []): sources.setdefault(risk, []).append(name)
    for risk in RISK_TEST_REQUIREMENTS: sources.setdefault(risk, []).append(f"pytest_{risk}")
    return emit_gate_artifacts(output, mode=mode, audit=audit, measured_checks=checks, junit_paths=paths, expected_tests=expected, risk_sources=sources)
