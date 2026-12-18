"""Measured v2 evidence; no project execution or real data."""
import json
from pathlib import Path

import pytest

from src.stage4 import gates
from src.stage4.evidence import EvidenceError, collect_junit_results, collect_tracked_access_evidence, emit_gate_artifacts, refresh_operational_evidence


def test_junit_requires_actual_expected_cases_and_all_parameterized_variants(tmp_path):
    xml = tmp_path / "actual.xml"
    xml.write_text("<testsuite><testcase classname='tests.test_stage4_models' name='test_actual_pretrain_update_clone_and_native_reload[lr]'/><testcase classname='tests.test_stage4_models' name='test_actual_pretrain_update_clone_and_native_reload[cb]'><failure>reload differs</failure></testcase></testsuite>")
    result = collect_junit_results({"reload": xml}, {"reload": ["tests/test_stage4_models.py::test_actual_pretrain_update_clone_and_native_reload"]})
    assert result["reload"]["result"] == "FAIL"
    missing = collect_junit_results({"reload": xml}, {"reload": ["tests/test_stage4_models.py::test_unknown"]})
    assert missing["reload"]["result"] == "NOT_RUN"


def test_algorithm_fixture_p1_evidence_does_not_close_market_source_claims(tmp_path):
    xml = tmp_path / "actual.xml"
    xml.write_text("<testsuite><testcase classname='tests.test_stage4_online' name='test_calendar_frequency_caps_and_batch_local_pairs'/><testcase classname='tests.test_profit' name='test_long_short_round_trip_costs_and_normalized_profit'/></testsuite>")
    art = emit_gate_artifacts(tmp_path, mode="fixture", audit={"synthetic": True}, measured_checks={},
        junit_paths={"cadence": xml, "profit": xml},
        expected_tests={"cadence": ["tests/test_stage4_online.py::test_calendar_frequency_caps_and_batch_local_pairs"],
                        "profit": ["tests/test_profit.py::test_long_short_round_trip_costs_and_normalized_profit"]},
        risk_sources={"R16": ["cadence"], "R37": ["profit"]})
    states = {row["risk_id"]: row["status"] for row in art["risk_report"]["risks"]}
    assert states["R16"] == states["R37"] == "PASS"
    assert states["R03"] == states["R06"] == "NOT_RUN"


def test_r03_owner_exception_survives_refresh_without_reusing_pass(tmp_path):
    decision = "USER_APPROVED: лаг +1 день, архивные vintages не подтверждены"
    emit_gate_artifacts(tmp_path, mode="audit", audit={"synthetic": False}, measured_checks={},
                        decisions={"R03": {"owner_decision": decision, "remediation": "verify timing"}})
    refreshed = emit_gate_artifacts(tmp_path, mode="audit", audit={"synthetic": False}, measured_checks={})
    row = next(r for r in refreshed["risk_report"]["risks"] if r["risk_id"] == "R03")
    assert row["owner_decision"] == decision
    assert row["status"] == "NOT_RUN"


def test_source_claim_cannot_be_closed_by_synthetic_fixture_or_filename(tmp_path):
    with pytest.raises(EvidenceError):
        emit_gate_artifacts(tmp_path, mode="fixture", audit={"synthetic": True}, measured_checks={
            "source": {"kind": "test", "result": "PASS", "verified": True, "synthetic": True,
                       "scope": "fixture", "observations": ["toy"], "risk_ids": ["R03"]}})
    art = emit_gate_artifacts(tmp_path, mode="fixture", audit={"synthetic": True}, measured_checks={})
    assert len(art["risk_report"]["risks"]) == 42
    assert all(r["status"] == "NOT_RUN" for r in art["risk_report"]["risks"])


def test_documentary_access_review_is_scoped_context_not_private_proof(tmp_path):
    logs = tmp_path / "experiments" / "runs"; logs.mkdir(parents=True)
    for i, split in enumerate(("cv", "val")):
        (logs / f"{i}.json").write_text(json.dumps({"split": split, "metrics": {"not_read": 1}}, indent=2))
    observed = collect_tracked_access_evidence(tmp_path)
    assert observed["tracked_logs"] == {"total": 2, "cv": 1, "validation": 1, "test": 0, "unknown": 0}
    assert observed["private_activity_asserted"] is False
    assert observed["risk_ids"] == ["R31"]


def test_smoke_milestone_requires_all_sixteen_actual_continuation_checks(tmp_path):
    manifest = {"schema_version": 2, "mode": "smoke", "status": "COMPLETED", "fixture": True, "official_rows_read": 0,
        "arms": {a: {"wall_seconds": 1., "checkpoint_verified": True, "resume_verified": True,
                     "frozen_meta_verified": True, "member_ids": [a + "__1w"]} for a in gates.ARM_IDS}}
    path = tmp_path / "smoke_manifest.json"; path.write_text(json.dumps(manifest))
    art = refresh_operational_evidence(tmp_path, mode="real_smoke", manifest_path=path)
    assert art["evidence_by_risk"]["_milestones"]["smoke"]["result"] == "PASS"
    manifest["arms"]["1d_lr"]["resume_verified"] = False
    path.write_text(json.dumps(manifest))
    art = refresh_operational_evidence(tmp_path, mode="real_smoke", manifest_path=path)
    assert art["evidence_by_risk"]["_milestones"]["smoke"]["result"] == "BLOCKED"


def test_audit_refresh_preserves_smoke_without_recursive_evidence_or_stale_pass(tmp_path):
    manifest = {"schema_version": 2, "mode": "smoke", "status": "COMPLETED", "fixture": True, "official_rows_read": 0,
        "arms": {a: {"wall_seconds": 1., "checkpoint_verified": True, "resume_verified": True,
                     "frozen_meta_verified": True, "member_ids": [a + "__1w"]} for a in gates.ARM_IDS}}
    path = tmp_path / "smoke_manifest.json"; path.write_text(json.dumps(manifest))
    refresh_operational_evidence(tmp_path, mode="smoke", manifest_path=path)
    for _ in range(2):
        art = emit_gate_artifacts(tmp_path, mode="audit", audit={"synthetic": False, "unknowns": []}, measured_checks={})
    assert art["evidence_by_risk"]["_milestones"]["smoke"]["result"] == "PASS"
    assert art["evidence_by_risk"]["R03"] is None
    assert "gate_evidence" not in art["data_audit"]
    assert art["unknowns"] == []


def test_profile_measures_four_group_family_members_and_meta_trial_without_authorizing_hpo(tmp_path):
    emit_gate_artifacts(tmp_path, mode="audit", audit={"synthetic": False}, measured_checks={})
    members = {f"{g}-{f}": {"group": g, "family": f, "wall_seconds": 2., "checkpoint_verified": True,
                           "complete_walkforward": True} for g in ("plain", "pm") for f in ("lr", "cb")}
    manifest = {"schema_version": 2, "mode": "profile", "status": "COMPLETED", "members": members,
                "meta": {g: {"wall_seconds": 1.} for g in ("plain", "pm")}, "resource_measurements": {"peak_rss_bytes": 1024, "disk_bytes": 20}}
    path = tmp_path / "profile_manifest.json"; path.write_text(json.dumps(manifest))
    art = refresh_operational_evidence(tmp_path, mode="profile", manifest_path=path)
    check = art["evidence_by_risk"]["_milestones"]["profile"]
    assert check["result"] == "PASS"
    assert check["authorization_granted"] is False
    del manifest["members"]["pm-cb"]; path.write_text(json.dumps(manifest))
    art = refresh_operational_evidence(tmp_path, mode="profile", manifest_path=path)
    assert art["evidence_by_risk"]["_milestones"]["profile"]["result"] == "BLOCKED"
