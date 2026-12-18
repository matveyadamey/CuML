"""Stage4 v2 gate contracts; no fits or production inputs."""
from copy import deepcopy

import pytest

from src.stage4 import gates


def report(status="NOT_RUN"):
    return {"schema_version": 2, "risks": [
        {"risk_id": risk, "priority": gates.RISK_PRIORITIES[risk], "status": status,
         "evidence_path": f"evidence.json#by_risk/{risk}", "affected_arms": list(gates.ARM_IDS),
         "remediation": "retain measured scope", "owner_decision": "not supplied"}
        for risk in gates.RISK_IDS
    ]}


def protocol():
    return gates.default_protocol({group: {h: "a" * 64 for h in ("1d", "1w")} for group in ("plain", "pm")})


def audit():
    return {
        "schema_version": 2, "verified": True, "synthetic": False,
        "source": {"data_sha256": gates.MOEX_DATA_SHA256, "expected_data_sha256": gates.MOEX_DATA_SHA256,
                   "schema_hash": "a" * 64, "code_sha256": "b" * 64,
                   "pm_archive_sha256": gates.R05_PM_ARCHIVE_SHA256,
                   "pm_member": {"name": gates.R05_PM_MEMBER_NAME, "crc32": gates.R05_PM_MEMBER_CRC32, "sha256": gates.R05_PM_MEMBER_SHA256}},
        "row_count": 5, "time_max": "2025-11-28T14:00:00+03:00",
        "read_contract": {"predicate": "observation_time < B", "until": gates.B, "test_rows_materialized": 0},
        "source_hash_check": {"status": "PASS"}, "missing_columns": [], "duplicate_key_count": 0,
        "lineage": {"close": {"source": "pinned"}},
        "target_checks": {"definitions_verified": True, "known_at_verified": True, "no_future_fields": True, "known_at_rule": "<"},
        "causal_checks": {"prefix_invariance": True, "future_perturbation": True, "samples": 3},
        "cohort_hashes": protocol()["cohort_hashes"],
        "policy": {"macro_lag_protocol": {"decision": "USER_APPROVED", "lag_calendar_days": 1,
                    "sources": ["zcyc", "liquidity"], "timing_verified": True,
                    "historical_vintages_verified": False, "caveat": "original publication times and archived vintages unconfirmed"}},
        "production_provenance": {"key_rate_reference": {"status": "PASS", "compared_rows": 5, "mismatched_cells": 0,
            "source_data_sha256": gates.MOEX_DATA_SHA256,
            "identity": {"registry_file_sha256": "c" * 64, "registry_canonical_sha256": "d" * 64, "source_sha256": "e" * 64}}},
        "train_readiness": {"status": "PASS", "checks": {f"{g}/{h}": {"status": "PASS", "blockers": []} for g in ("plain", "pm") for h in ("1d", "1w")}},
        "test_exposure": {"status": "PASS", "private_exposure": "UNKNOWN"},
        "unknowns": [],
    }


def evidence_for(risks):
    return {risk: {"kind": "test", "result": "PASS", "verified": True, "synthetic": True,
                  "scope": "fixture", "observations": ["measured controlled behavior"],
                  "tests": [{"nodeid": "tests/test_fixture.py::case", "status": "PASS"}]} for risk in risks}


def passed(risks):
    value = report()
    for row in value["risks"]:
        if row["risk_id"] in risks:
            row["status"] = "PASS"
    return value


def test_v2_risks_exact_priorities_and_two_eight_arm_groups():
    assert gates.RISK_IDS == tuple(f"R{i:02d}" for i in range(1, 43))
    assert gates.RISK_PRIORITIES["R03"] == "P0"
    assert gates.RISK_PRIORITIES["R06"] == "P1"
    assert gates.RISK_PRIORITIES["R31"] == "P0"
    assert gates.RISK_PRIORITIES["R42"] == "P2"
    assert {g: sum(gates.arm_group(a) == g for a in gates.ARM_IDS) for g in ("plain", "pm")} == {"plain": 8, "pm": 8}
    gates.validate_risk_report(report())
    broken = report(); broken["risks"][-1]["risk_id"] = "R43"
    with pytest.raises(ValueError):
        gates.validate_risk_report(broken)


def test_exact_v2_chronology_strict_boundaries_and_frequency_contract():
    gates.validate_split_protocol(protocol())
    for field, value in (("B", "2025-01-01"), ("known_at_rule", "<="), ("seed", 7)):
        broken = protocol(); broken[field] = value
        with pytest.raises(gates.GateBlocked):
            gates.validate_split_protocol(broken)


def test_early_g0_allows_teacher_without_late_g5_or_g6_evidence():
    gates.assert_ready_for_fit(report(), evidence={}, audit=audit(), protocol=protocol(), stage="teacher")
    broken = audit(); broken["production_provenance"]["key_rate_reference"]["mismatched_cells"] = 1
    with pytest.raises(gates.GateBlocked):
        gates.assert_ready_for_fit(report(), evidence={}, audit=broken, protocol=protocol(), stage="teacher")


def test_profile_prerequisites_include_source_publication_and_frozen_empty_guard():
    assert {"R01", "R03"} <= set(gates.STAGE_RISKS["profile"])
    broken = audit()
    broken["train_readiness"]["checks"]["plain/1d"]["blockers"] = ["unknown all-empty field"]
    with pytest.raises(gates.GateBlocked):
        gates.assert_ready_for_fit(report(), evidence={}, audit=broken, protocol=protocol(), stage="teacher")


def test_fixture_can_produce_smoke_evidence_before_real_audit_or_profile():
    gates.assert_ready_for_fit(report(), evidence={}, stage="fixture", real_data=False)
    with pytest.raises(gates.GateBlocked):
        gates.assert_ready_for_fit(report(), evidence={}, stage="teacher", real_data=True)


def test_r03_approved_lag_is_not_false_vintage_confirmation():
    gates.validate_data_gate(audit())
    broken = audit(); broken["policy"]["macro_lag_protocol"]["timing_verified"] = False
    with pytest.raises(gates.GateBlocked): gates.validate_data_gate(broken)
    broken = audit(); broken["unknowns"] = [{"code": "x", "description": "unresolved", "blocking": True, "source": "check"}]
    with pytest.raises(gates.GateBlocked): gates.validate_data_gate(broken)


def test_hpo_requires_measured_smoke_profile_and_explicit_budget_authorization():
    required = gates.STAGE_RISKS["hpo-members"]
    rep = passed(required); ev = evidence_for(required)
    # Data risks cannot be closed by fixture evidence.
    for risk in ("R01", "R03"):
        if risk in ev: ev[risk].update(kind="audit", synthetic=False, scope="real_data")
    with pytest.raises(gates.GateBlocked):
        gates.assert_ready_for_fit(rep, evidence=ev, audit=audit(), protocol=protocol(), stage="hpo-members")
    auth = {"full_hpo": True, "budget_hash": "f" * 64}
    with pytest.raises(gates.GateBlocked):
        gates.assert_ready_for_fit(rep, evidence=ev, audit=audit(), protocol=protocol(), stage="hpo-members", authorization=auth)


def locked_manifest(tmp_path, monkeypatch):
    proto = protocol()
    state = tmp_path / "synthetic-state.json"; state.write_text('{"value":"состояние"}', encoding="utf-8")
    config_file = tmp_path / "config.json"; config_file.write_text('{"seed":42}', encoding="utf-8")
    pm = tmp_path / "synthetic-pm"; pm.write_bytes(b"synthetic PM binding only")
    state_hash = gates.sha256_file(state)
    config_hash = gates.sha256_file(config_file)
    pm_hash = gates.sha256_file(pm)
    auth_file = tmp_path / "authorization.json"
    auth = {"full_hpo": True, "profile_sha256": state_hash}
    import json
    auth_file.write_text(json.dumps(auth), encoding="utf-8")
    authorization = {**auth, "budget_hash": gates.canonical_hash(auth)}
    monkeypatch.setattr(gates, "R05_PM_MEMBER_SHA256", pm_hash)
    binding = {"path": str(state), "sha256": state_hash}
    artifacts = {"config": {"path": str(config_file), "sha256": config_hash},
                 "pm": {"path": str(pm), "sha256": pm_hash}, "profile": dict(binding),
                 "authorization": {"path": str(auth_file), "sha256": gates.sha256_file(auth_file)}}
    for g in ("plain", "pm"):
        for h in ("1d", "1w"):
            artifacts[f"teacher/{g}/{h}"] = dict(binding)
            artifacts[f"reference/{g}/{h}"] = dict(binding)
    configs = {}
    for arm in gates.ARM_IDS:
        h = arm.split("_", 1)[0]; g = gates.arm_group(arm)
        configs[arm] = {"members": {str(f): {"params": {"seed": 42, "lambda": 1., "gamma": 1. if "_ts" in arm else 0.},
            "pretrain_hash": "a" * 64, "state_at_B_hash": state_hash,
            "transform_hash": state_hash, "oof_hash": state_hash} for f in proto["groups"][g]["frequencies"][h]},
            "meta": {"params": {"degree": 2, "C": 1., "rho": .5}, "state_at_B_hash": state_hash,
                     "pipeline_hash": state_hash}, "cohort_hash": proto["cohort_hashes"][g][h]}
        artifacts[f"meta/{arm}"] = dict(binding)
        for f in proto["groups"][g]["frequencies"][h]:
            for kind in ("member", "transform", "oof"):
                artifacts[f"{kind}/{arm}/{f}"] = dict(binding)
    scores = {h: {a: {"roc_auc": .6, "cohort_hash": "a" * 64} for a in gates.ARM_IDS if a.startswith(h + "_")} for h in ("1d", "1w")}
    return {"schema_version": 2, "protocol": proto, "source_hash": "1" * 64, "data_hash": gates.MOEX_DATA_SHA256,
            "config_hash": config_hash, "pm_hash": pm_hash, "artifact_bindings": artifacts,
            "authorization": authorization,
            "selection_scores": scores, "winners_by_horizon": {"1d": "1d_cb", "1w": "1w_cb"},
            "winner_tie_rule": "lexicographic_arm_id",
            "selected_configurations": configs, "cohort_hashes": proto["cohort_hashes"],
            "gate_bindings": {name: "2" * 64 for name in ("risk_report", "evidence", "audit")},
            "selection_policy": {"member_objective": "pooled_oof_roc_auc", "meta_objective": "mean_temporal_fold_roc_auc",
                                 "tie_rule": "lowest_completed_trial_number"}}


def test_lock_binds_all_member_configs_and_is_immutable(tmp_path, monkeypatch):
    path = tmp_path / "locked.json"
    gates.lock_run(path, locked_manifest(tmp_path, monkeypatch))
    assert gates.load_locked_run(path)["protocol"]["B"] == gates.B
    with pytest.raises(gates.IntegrityError): gates.lock_run(path, locked_manifest(tmp_path, monkeypatch))
    wrong = locked_manifest(tmp_path, monkeypatch); wrong["selected_configurations"]["1d_lr"]["members"].pop("64")
    with pytest.raises(gates.GateBlocked): gates.lock_run(tmp_path / "bad.json", wrong)


def test_test_release_explicit_single_use_and_mutation_detected(tmp_path, monkeypatch):
    path = tmp_path / "locked.json"; marker = tmp_path / "release.json"
    gates.lock_run(path, locked_manifest(tmp_path, monkeypatch))
    with pytest.raises(gates.GateBlocked): gates.release_test_once(marker, path)
    gates.release_test_once(marker, path, allow_test=True)
    with pytest.raises(gates.IntegrityError): gates.release_test_once(marker, path, allow_test=True)
    path.write_text(path.read_text().replace('"seed":42', '"seed":7'))
    with pytest.raises(gates.IntegrityError): gates.load_locked_run(path)


def test_lock_checks_actual_state_bytes_and_winner_cohort(tmp_path, monkeypatch):
    manifest = locked_manifest(tmp_path, monkeypatch)
    manifest["selection_scores"]["1d"]["1d_lr"]["cohort_hash"] = "b" * 64
    with pytest.raises(gates.GateBlocked):
        gates.lock_run(tmp_path / "bad.json", manifest)
    manifest = locked_manifest(tmp_path, monkeypatch)
    gates.lock_run(tmp_path / "locked.json", manifest)
    (tmp_path / "synthetic-state.json").write_text("changed", encoding="utf-8")
    with pytest.raises(gates.IntegrityError):
        gates.load_locked_run(tmp_path / "locked.json")


def _ensemble_only_lock(tmp_path, monkeypatch):
    import json

    value = locked_manifest(tmp_path, monkeypatch)
    spec = {"name": "ensemble-only-102", "excluded": ["1w_cb__64mo", "1w_cb_ts__64mo"],
            "classification_threshold": .5, "trade_confidence": .6}
    value["protocol"]["evaluation"] = spec
    artifacts = value["artifact_bindings"]
    for key in list(artifacts):
        if key.startswith("reference/"):
            del artifacts[key]
    roster = {}
    for arm, config in value["selected_configurations"].items():
        if arm in ("1w_cb", "1w_cb_ts"):
            del config["members"]["64"]
            for kind in ("member", "transform", "oof"):
                del artifacts[f"{kind}/{arm}/64"]
        unit = "w" if arm.startswith("1d_") else "mo"
        roster[arm] = [f"{arm}__{f}{unit}" for f in config["members"]]
        path = tmp_path / f"{arm}.json"
        path.write_text(json.dumps({"state": {"columns": [f"p_{f}{unit}" for f in config["members"]],
                                              "fit_cutoff": gates.B}}), encoding="utf-8")
        sha = gates.sha256_file(path)
        config["meta"].update(state_at_B_hash=sha, pipeline_hash=sha)
        artifacts[f"meta/{arm}"] = {"path": str(path), "sha256": sha}
    path = tmp_path / "scope.json"
    path.write_text(json.dumps({"members_by_arm": roster, "excluded": dict.fromkeys(spec["excluded"]),
                                "test_open": False}), encoding="utf-8")
    artifacts["ensemble_scope"] = {"path": str(path), "sha256": gates.sha256_file(path)}
    return value


def test_ensemble_only_release_keeps_102_members_and_forbids_reopening(tmp_path, monkeypatch):
    lock, marker = tmp_path / "locked.json", tmp_path / "released.json"
    gates.lock_run(lock, _ensemble_only_lock(tmp_path, monkeypatch))
    gates.release_test_once(marker, lock, allow_test=True)
    frozen = gates.load_locked_run(lock)
    assert sum(len(c["members"]) for c in frozen["selected_configurations"].values()) == 102
    assert "64" in frozen["selected_configurations"]["1w_lr"]["members"]
    assert "64" not in frozen["selected_configurations"]["1w_cb"]["members"]
    with pytest.raises(gates.IntegrityError):
        gates.release_test_once(marker, lock, allow_test=True)


@pytest.mark.parametrize("damage", ["extra_omission", "missing_scope", "swapped_inputs", "wrong_threshold",
                                    "new_exclusion", "wrong_cutoff", "reference_in_scope"])
def test_ensemble_only_rejects_contract_changes(tmp_path, monkeypatch, damage):
    import json

    value = _ensemble_only_lock(tmp_path, monkeypatch)
    files = value["artifact_bindings"]
    if damage == "extra_omission":
        del value["selected_configurations"]["1w_lr"]["members"]["64"]
    elif damage == "missing_scope":
        del files["ensemble_scope"]
    elif damage == "wrong_threshold":
        value["protocol"]["evaluation"]["trade_confidence"] = .5
    elif damage == "new_exclusion":
        value["protocol"]["evaluation"]["excluded"].append("1d_lr__1w")
    elif damage == "reference_in_scope":
        files["reference/plain/1w"] = dict(files["config"])
    else:
        path = tmp_path / "1w_cb.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        if damage == "swapped_inputs":
            payload["state"]["columns"].reverse()
        else:
            payload["state"]["fit_cutoff"] = gates.E
        path.write_text(json.dumps(payload), encoding="utf-8")
        sha = gates.sha256_file(path)
        files["meta/1w_cb"]["sha256"] = sha
        value["selected_configurations"]["1w_cb"]["meta"].update(state_at_B_hash=sha, pipeline_hash=sha)
    with pytest.raises(gates.GateError):
        gates.lock_run(tmp_path / "bad.json", value)
    assert not (tmp_path / "bad.json").exists()


def test_canonical_evidence_hash_is_utf8_stable():
    import hashlib
    assert gates.canonical_hash({"decision": "лаг"}) == hashlib.sha256('{"decision":"лаг"}'.encode()).hexdigest()


def test_resume_can_skip_completed_update_but_never_repeat_completed_test(tmp_path):
    ledger = tmp_path / "events.jsonl"
    assert gates.check_resume_event(ledger, "update-1", "payload") == "new"
    assert gates.check_resume_event(ledger, "update-1", "payload") == "resume"
    gates.complete_resume_event(ledger, "update-1", "payload")
    assert gates.check_resume_event(ledger, "update-1", "payload") == "complete"
    gates.check_resume_event(ledger, "test", "payload", kind="test")
    gates.complete_resume_event(ledger, "test", "payload", kind="test")
    with pytest.raises(gates.IntegrityError): gates.check_resume_event(ledger, "test", "payload", kind="test")
