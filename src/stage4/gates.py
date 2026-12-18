"""Stage4 v2 phase-specific safety gates; data readiness is not HPO readiness."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Mapping


class GateError(ValueError):
    """Rejected safety contract."""


class GateBlocked(GateError):
    """Required observed evidence is incomplete."""


class IntegrityError(GateError):
    """Immutable state or provenance has changed."""


BASE_ARM_IDS = ("1d_cb", "1d_cb_ts", "1d_lr", "1d_lr_ts", "1w_cb", "1w_cb_ts", "1w_lr", "1w_lr_ts")
ARM_IDS = BASE_ARM_IDS + tuple(f"{arm}__short" for arm in BASE_ARM_IDS)
ARM_GROUPS = {arm: "pm" if arm.endswith("__short") else "plain" for arm in ARM_IDS}
RISK_IDS = tuple(f"R{i:02d}" for i in range(1, 43))
P0_IDS = frozenset(f"R{i:02d}" for i in (1, 2, 3, 4, 5, 7, 8, 10, 11, 14, 15, 19, 20, 21, 23, 25, 28, 29, 31, 32, 38, 41))
RISK_PRIORITIES = {risk: "P2" if risk == "R42" else ("P0" if risk in P0_IDS else "P1") for risk in RISK_IDS}
RISK_STATUSES = ("PASS", "FAIL", "BLOCKED", "NOT_RUN")
B = "2025-11-28T15:00:00"
E = "2026-11-28T15:00:00"
STAGE4_BASE_COMMIT = "2dd5c299d76714a178fb60ac50876a33fa8ece72"
MOEX_DATA_SHA256_PREFIX = "72cab430"
MOEX_DATA_SHA256 = "72cab430f29f84957faeec038c6138891a07eb30b11443437608cc7c74269534"
R05_OFFICIAL_PM_SOURCE = "official_pm"
R05_PM_ARCHIVE_SHA256 = "cabf658dd45bb2ec34d80d4e8c350cc096b00bc19cdf61ada54c05d0636d58b3"
R05_PM_MEMBER_NAME = "pm_bank_features.parquet"
R05_PM_MEMBER_CRC32 = "59fdb489"
R05_PM_MEMBER_SHA256 = "528cfc0e65ae03ddb9667d25b2191b52c51c44e93528b60222afc127b7c6817b"
GATE_RISKS = {
    "G0": ("R01", "R02", "R03", "R04", "R05", "R07", "R08", "R31"),
    "G1": ("R02", "R04", "R05", "R07", "R08", "R10", "R11", "R14", "R15", "R31"),
    "G2": ("R19", "R20", "R21", "R23", "R25", "R28", "R29", "R38", "R41"),
    "G3": ("R32", "R38", "R41"),
    "G4": ("R39",),
    "G5": ("R25", "R28", "R29", "R31", "R41"),
    "G6": ("R32", "R38"),
}
# Teacher verification creates SHAP evidence; it must not require its own result.
EARLY_RISKS = ("R01", "R02", "R03", "R04", "R05", "R07", "R08", "R31")
VERIFIED_ALGORITHM_RISKS = tuple(sorted(set(EARLY_RISKS + GATE_RISKS["G1"] + GATE_RISKS["G2"] + GATE_RISKS["G3"])))
STAGE_RISKS = {"teacher": EARLY_RISKS, "prefit": EARLY_RISKS, "real_smoke": EARLY_RISKS,
               "profile": VERIFIED_ALGORITHM_RISKS,
               **{stage: VERIFIED_ALGORITHM_RISKS for stage in ("hpo-members", "replay-members", "hpo-meta", "lock", "test")}}
_REPORT_KEYS = {"risk_id", "priority", "status", "evidence_path", "affected_arms", "remediation", "owner_decision"}
# Fixtures establish algorithms (including P1 diagnostics), never actual source
# provenance, publication/vintage policy, corporate-action history or resources.
FIXTURE_RISKS = frozenset(RISK_IDS) - {"R01", "R03", "R06", "R09", "R13", "R26", "R33", "R34", "R39", "R40"}


def _mapping(value, label):
    if not isinstance(value, Mapping):
        raise GateBlocked(f"{label} must be an object")
    return value


def _sha(value, label):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise GateBlocked(f"{label} must be a SHA-256 digest")
    return value


def _json_bytes(value):
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError) as exc:
        raise IntegrityError("noncanonical JSON artifact") from exc


def canonical_hash(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def arm_group(arm_id):
    if arm_id not in ARM_GROUPS:
        raise GateBlocked(f"unknown arm {arm_id}")
    return ARM_GROUPS[arm_id]


def default_protocol(cohort_hashes=None):
    frequencies = [1, 2, 4, 8, 16, 32, 64]
    return {"spec_version": 2, "seed": 42, "timezone": "Europe/Moscow", "B": B, "E": E,
            "known_at_rule": "<", "observation_rule": "<", "test_opened": False,
            "groups": {"plain": {"T0": "2015-01-01T00:00:00", "S": "2020-01-01T00:00:00",
                                   "frequencies": {"1d": frequencies.copy(), "1w": frequencies.copy()}},
                       "pm": {"T0": "2023-10-01T00:00:00", "S": "2024-04-01T00:00:00",
                                "frequencies": {"1d": frequencies.copy(), "1w": frequencies[:5]}}},
            "cohort_hashes": cohort_hashes or {}}


def validate_split_protocol(protocol, *, require_cohorts=True):
    protocol = _mapping(protocol, "protocol")
    fixed = default_protocol()
    for key in ("spec_version", "seed", "timezone", "B", "E", "known_at_rule", "observation_rule", "groups"):
        if protocol.get(key) != fixed[key]:
            raise GateBlocked(f"v2 protocol mismatch: {key}")
    if protocol.get("test_opened") is not False:
        raise GateBlocked("test must remain closed before immutable lock")
    if require_cohorts:
        cohorts = _mapping(protocol.get("cohort_hashes"), "cohort_hashes")
        for group in ("plain", "pm"):
            for horizon in ("1d", "1w"):
                _sha(_mapping(cohorts.get(group), group).get(horizon), f"cohort {group}/{horizon}")


def _entries(report):
    if not isinstance(report, Mapping) or report.get("schema_version") != 2 or not isinstance(report.get("risks"), list):
        raise GateBlocked("risk report must be v2 with a risks list; v1 statuses cannot migrate")
    return report["risks"]


def validate_risk_report(report, *, require_all=True):
    seen = set()
    for entry in _entries(report):
        entry = _mapping(entry, "risk")
        risk = entry.get("risk_id")
        if set(entry) != _REPORT_KEYS or risk not in RISK_PRIORITIES or risk in seen:
            raise GateBlocked(f"invalid/duplicate v2 risk {risk}")
        if entry["priority"] != RISK_PRIORITIES[risk] or entry["status"] not in RISK_STATUSES:
            raise GateBlocked(f"wrong priority/status for {risk}")
        if not isinstance(entry["affected_arms"], list) or any(a not in ARM_IDS for a in entry["affected_arms"]):
            raise GateBlocked("unknown affected arm")
        for key in ("evidence_path", "remediation", "owner_decision"):
            if not isinstance(entry[key], str) or not entry[key].strip():
                raise GateBlocked(f"missing {risk}.{key}")
        seen.add(risk)
    if require_all and seen != set(RISK_IDS):
        raise GateBlocked("risk report must contain exactly R01-R42")


def assert_p0_complete(report, *, risks=None):
    validate_risk_report(report)
    required = set(P0_IDS if risks is None else risks)
    blocked = [r["risk_id"] for r in _entries(report) if r["risk_id"] in required and r["status"] != "PASS"]
    if blocked:
        raise GateBlocked("incomplete stage risks: " + ", ".join(blocked))


def validate_evidence(report, evidence, *, tests=None):
    validate_risk_report(report)
    evidence = _mapping(evidence, "evidence by risk")
    for row in _entries(report):
        if row["status"] != "PASS":
            continue
        risk = row["risk_id"]
        record = _mapping(evidence.get(risk), risk)
        if record.get("result") != "PASS" or record.get("verified") is not True or record.get("path_only") is True:
            raise GateBlocked(f"unverified PASS {risk}")
        if record.get("kind") not in {"audit", "test", "runtime", "tracked_log_review", "manual_review"}:
            raise GateBlocked(f"unmeasured evidence kind for {risk}")
        if record.get("synthetic") is True and (record.get("scope") != "fixture" or risk not in FIXTURE_RISKS):
            raise GateBlocked(f"fixture cannot close source risk {risk}")
        if not record.get("observations") or not all(isinstance(s, str) and s.strip() for s in record["observations"]):
            raise GateBlocked(f"missing observations {risk}")
        for test in record.get("tests", []):
            if not isinstance(test, Mapping) or test.get("status") != "PASS":
                raise GateBlocked(f"failed/missing measured test for {risk}")
    for test in tests or []:
        if not isinstance(test, Mapping) or test.get("status") != "PASS":
            raise GateBlocked("failed external gate test")


def validate_data_gate(audit, *, required_fields=None):
    audit = _mapping(audit, "data audit")
    if audit.get("schema_version") != 2 or audit.get("verified") is not True or audit.get("synthetic") is not False:
        raise GateBlocked("G0 requires measured nonsynthetic v2 audit")
    source = _mapping(audit.get("source"), "source")
    if source.get("data_sha256") != MOEX_DATA_SHA256 or source.get("expected_data_sha256") != MOEX_DATA_SHA256:
        # A corrected artifact must explicitly bind its original and own digest.
        if source.get("original_data_sha256") != MOEX_DATA_SHA256 or source.get("data_sha256") != source.get("expected_data_sha256"):
            raise GateBlocked("source identity does not bind pinned original")
        _sha(source.get("data_sha256"), "corrected artifact data hash")
        _sha(source.get("correction_manifest_sha256"), "correction manifest hash")
    for key in ("schema_hash", "code_sha256"):
        _sha(source.get(key), key)
    if source.get("pm_archive_sha256") != R05_PM_ARCHIVE_SHA256:
        raise GateBlocked("PM archive binding mismatch")
    pm = _mapping(source.get("pm_member"), "PM member")
    if any(pm.get(k) != v for k, v in {"name": R05_PM_MEMBER_NAME, "crc32": R05_PM_MEMBER_CRC32, "sha256": R05_PM_MEMBER_SHA256}.items()):
        raise GateBlocked("PM member binding mismatch")
    if audit.get("source_hash_check", {}).get("status") != "PASS" or audit.get("row_count", 0) <= 0:
        raise GateBlocked("source hash or observed coverage incomplete")
    read = _mapping(audit.get("read_contract"), "protected read contract")
    if read.get("predicate") != "observation_time < B" or read.get("until") != B or read.get("test_rows_materialized") != 0:
        raise GateBlocked("G0 requires protected Arrow prefix to actual B, not old 2025-01 cache")
    try:
        maximum = datetime.fromisoformat(audit["time_max"])
        if maximum.tzinfo is not None:
            from zoneinfo import ZoneInfo
            maximum = maximum.astimezone(ZoneInfo("Europe/Moscow")).replace(tzinfo=None)
        if maximum >= datetime.fromisoformat(B):
            raise GateBlocked("G0 materialized test rows")
    except (KeyError, TypeError, ValueError) as exc:
        raise GateBlocked("missing/invalid observed time maximum") from exc
    if audit.get("missing_columns") or audit.get("duplicate_key_count") != 0 or not audit.get("lineage"):
        raise GateBlocked("schema/lineage/key audit incomplete")
    targets = _mapping(audit.get("target_checks"), "target checks")
    if any(targets.get(key) is not True for key in ("definitions_verified", "known_at_verified", "no_future_fields")) or targets.get("known_at_rule") != "<":
        raise GateBlocked("label definitions/strict maturity/allowlist not verified")
    causal = _mapping(audit.get("causal_checks"), "causal checks")
    if causal.get("prefix_invariance") is not True or causal.get("future_perturbation") is not True or causal.get("samples", 0) <= 0:
        raise GateBlocked("G0 source causality probes incomplete")
    lag = _mapping(_mapping(audit.get("policy"), "policy").get("macro_lag_protocol"), "approved macro lag")
    if lag.get("decision") != "USER_APPROVED" or lag.get("lag_calendar_days") != 1 or set(lag.get("sources", [])) != {"zcyc", "liquidity"} or lag.get("timing_verified") is not True:
        raise GateBlocked("approved nominal next-day OFZ/liquidity protocol not verified")
    if lag.get("historical_vintages_verified") is not False or not lag.get("caveat"):
        raise GateBlocked("R03 nominal lag must retain unconfirmed historical-vintage caveat")
    rate = _mapping(_mapping(audit.get("production_provenance"), "production provenance").get("key_rate_reference"), "key-rate reference")
    if rate.get("status") != "PASS" or rate.get("compared_rows", 0) <= 0 or rate.get("mismatched_cells") != 0 or rate.get("source_data_sha256") != source["data_sha256"]:
        raise GateBlocked("five corrected key-rate fields not independently verified")
    for key in ("registry_file_sha256", "registry_canonical_sha256", "source_sha256"):
        _sha(_mapping(rate.get("identity"), "key-rate identity").get(key), key)
    cohorts = _mapping(audit.get("cohort_hashes"), "audit cohorts")
    for group in ("plain", "pm"):
        for h in ("1d", "1w"):
            _sha(_mapping(cohorts.get(group), group).get(h), f"cohort {group}/{h}")
    readiness = _mapping(audit.get("train_readiness"), "teacher/pretrain readiness")
    if readiness.get("status") != "PASS" or set(readiness.get("checks", {})) != {"plain/1d", "plain/1w", "pm/1d", "pm/1w"}:
        raise GateBlocked("teacher/pretrain classes, empty-column guards or frequency coverage incomplete")
    for value in readiness["checks"].values():
        if value.get("status") != "PASS" or value.get("blockers"):
            raise GateBlocked("unsafe teacher/pretrain context")
    exposure = _mapping(audit.get("test_exposure"), "document-limited test exposure")
    if exposure.get("status") != "PASS" or exposure.get("private_exposure") != "UNKNOWN":
        raise GateBlocked("holdout exposure documentary audit incomplete or contaminated")
    for unknown in audit.get("unknowns", []):
        if _mapping(unknown, "unknown").get("blocking") is True:
            raise GateBlocked(f"blocking G0 unknown: {unknown.get('code')}")
    for field in required_fields or []:
        if field not in audit:
            raise GateBlocked(f"missing audit field {field}")


def _milestone(evidence, name):
    record = _mapping(evidence.get("_milestones", {}).get(name), f"measured {name}")
    if record.get("result") != "PASS" or record.get("verified") is not True or not record.get("observations"):
        raise GateBlocked(f"actual measured {name} has not passed")
    return record


def assert_ready_for_fit(report, *, evidence, audit=None, protocol=None, stage="hpo-members", real_data=True, authorization=None):
    if stage == "fixture":
        if real_data:
            raise GateBlocked("fixture phase cannot read or fit real data")
        return
    if stage not in STAGE_RISKS:
        raise GateBlocked(f"unknown v2 stage {stage}")
    if not real_data:
        raise GateBlocked("nonsynthetic stage requires real-data scope")
    validate_data_gate(audit)
    validate_split_protocol(protocol)
    if audit["cohort_hashes"] != protocol["cohort_hashes"]:
        raise GateBlocked("audit and protocol cohorts differ")
    # G0 evidence is measured directly in the data audit. Teacher/limited real
    # smoke must be possible before they generate SHAP, numeric or G5 evidence.
    if stage in {"teacher", "prefit", "real_smoke"}:
        return
    assert_p0_complete(report, risks=STAGE_RISKS[stage])
    validate_evidence(report, evidence)
    _milestone(evidence, "smoke")
    if stage == "profile":
        return
    profile = _milestone(evidence, "profile")
    authorization = _mapping(authorization, "full HPO budget authorization")
    if authorization.get("full_hpo") is not True:
        raise GateBlocked("full HPO requires separate explicit authorization after measured smoke/profile")
    _sha(authorization.get("budget_hash"), "authorized measured budget hash")
    if authorization.get("profile_sha256") != profile.get("manifest_sha256"):
        raise GateBlocked("budget authorization does not bind the measured profile")
    if stage in {"hpo-meta", "lock", "test"}:
        _milestone(evidence, "replay-members")
    if stage in {"lock", "test"}:
        _milestone(evidence, "hpo-meta")


def _ensemble_roster(protocol):
    """The original grid is immutable. Only the two failed 64-month CB inputs may be absent."""
    if "evaluation" not in protocol:
        return None
    if protocol["evaluation"] != {
        "name": "ensemble-only-102",
        "excluded": ["1w_cb__64mo", "1w_cb_ts__64mo"],
        "classification_threshold": .5,
        "trade_confidence": .6,
    }:
        raise GateBlocked("unapproved ensemble evaluation policy")
    roster = {}
    for arm in ARM_IDS:
        horizon = arm.split("_", 1)[0]
        frequencies = protocol["groups"][arm_group(arm)]["frequencies"][horizon]
        roster[arm] = [f for f in frequencies if not (arm in ("1w_cb", "1w_cb_ts") and f == 64)]
    return roster


def _validate_ensemble_inputs(protocol, roster, artifacts):
    scope = _read_json(artifacts["ensemble_scope"]["path"])
    by_arm = _mapping(scope.get("members_by_arm"), "ensemble member roster")
    if (set(by_arm) != set(ARM_IDS) or scope.get("test_open") is not False
            or set(_mapping(scope.get("excluded"), "excluded studies")) != set(protocol["evaluation"]["excluded"])):
        raise GateBlocked("ensemble scope mismatch")
    for arm, frequencies in roster.items():
        unit = "w" if arm.startswith("1d_") else "mo"
        names = [f"{f}{unit}" for f in frequencies]
        if by_arm[arm] != [f"{arm}__{name}" for name in names]:
            raise GateBlocked(f"{arm} roster mismatch")
        saved = _read_json(artifacts[f"meta/{arm}"]["path"])
        state = _mapping(saved.get("state"), "frozen meta")
        if state.get("columns") != [f"p_{name}" for name in names] or state.get("fit_cutoff") != B:
            raise GateBlocked(f"{arm} frozen meta columns or cutoff mismatch")


def _validate_lock(manifest):
    value = dict(_mapping(manifest, "locked manifest"))
    if value.get("schema_version") != 2:
        raise GateBlocked("immutable lock must use v2 schema")
    validate_split_protocol(value.get("protocol"))
    roster = _ensemble_roster(value["protocol"])
    for key in ("source_hash", "data_hash", "config_hash", "pm_hash"):
        _sha(value.get(key), key)
    if value["pm_hash"] != R05_PM_MEMBER_SHA256:
        raise GateBlocked("lock PM hash is not the measured official member")
    authorization = _mapping(value.get("authorization"), "saved budget authorization")
    if authorization.get("full_hpo") is not True:
        raise GateBlocked("lock requires saved explicit budget authorization")
    _sha(authorization.get("budget_hash"), "saved budget hash")
    _sha(authorization.get("profile_sha256"), "saved measured profile hash")
    if value.get("cohort_hashes") != value["protocol"]["cohort_hashes"]:
        raise GateBlocked("lock cohorts differ from protocol")
    configs = _mapping(value.get("selected_configurations"), "all arm configurations")
    if set(configs) != set(ARM_IDS):
        raise GateBlocked("lock requires exactly two groups of eight arms")
    for arm, config in configs.items():
        group, horizon = arm_group(arm), arm.split("_", 1)[0]
        members = _mapping(config.get("members"), f"{arm} own members")
        frequencies = roster[arm] if roster is not None else value["protocol"]["groups"][group]["frequencies"][horizon]
        if set(members) != {str(f) for f in frequencies}:
            raise GateBlocked(f"{arm} member frequency coverage mismatch")
        if config.get("cohort_hash") != value["cohort_hashes"][group][horizon]:
            raise GateBlocked(f"{arm} uses a different cohort")
        for frequency, state in members.items():
            params = _mapping(state.get("params"), f"{arm}/{frequency} own params")
            if not params or params.get("seed") != 42 or params.get("lambda", 0) <= 0:
                raise GateBlocked("member params require seed42 and positive update lambda")
            gamma = params.get("gamma")
            if gamma is None or (gamma <= 0 if "_ts" in arm else gamma != 0):
                raise GateBlocked("member TS/no-TS gamma contract violated")
            for key in ("pretrain_hash", "state_at_B_hash", "transform_hash", "oof_hash"):
                _sha(state.get(key), f"{arm}/{frequency}/{key}")
        meta = _mapping(config.get("meta"), f"{arm} static polynomial meta")
        params = _mapping(meta.get("params"), "meta parameters")
        if params.get("degree") not in (1, 2, 3) or params.get("C", 0) <= 0 or not 0 <= params.get("rho", -1) <= 1:
            raise GateBlocked("invalid polynomial Elastic Net meta parameters")
        for key in ("state_at_B_hash", "pipeline_hash"):
            _sha(meta.get(key), key)
    expected_policy = {"member_objective": "pooled_oof_roc_auc", "meta_objective": "mean_temporal_fold_roc_auc", "tie_rule": "lowest_completed_trial_number"}
    if value.get("selection_policy") != expected_policy:
        raise GateBlocked("selection must use only proper ROC-AUC objectives and frozen tie rule")
    scores = _mapping(value.get("selection_scores"), "comparable dev winner scores")
    winners = _mapping(value.get("winners_by_horizon"), "per-horizon winners")
    if value.get("winner_tie_rule") != "lexicographic_arm_id":
        raise GateBlocked("arm winner tie rule must be frozen separately from study ties")
    import math
    for horizon in ("1d", "1w"):
        own = {arm for arm in ARM_IDS if arm.startswith(horizon + "_")}
        horizon_scores = _mapping(scores.get(horizon), horizon)
        if set(horizon_scores) != own:
            raise GateBlocked("winner selection requires all own-horizon arms")
        common = set()
        for arm, score in horizon_scores.items():
            _sha(score.get("cohort_hash"), "winner common cohort")
            common.add(score["cohort_hash"])
            auc = score.get("roc_auc")
            if isinstance(auc, bool) or not isinstance(auc, (int, float)) or not math.isfinite(auc) or not 0 <= auc <= 1:
                raise GateBlocked("winner must use finite ROC-AUC only")
        if len(common) != 1:
            raise GateBlocked("winner AUCs are not on the same scored cohort")
        top = max(score["roc_auc"] for score in horizon_scores.values())
        winner = min(arm for arm, score in horizon_scores.items() if score["roc_auc"] == top)
        if winners.get(horizon) != winner:
            raise GateBlocked("per-horizon winner does not follow frozen ROC-AUC rule")
    for key in ("risk_report", "evidence", "audit"):
        _sha(_mapping(value.get("gate_bindings"), "gate bindings").get(key), key)
    artifacts = _mapping(value.get("artifact_bindings"), "actual immutable state artifact bindings")
    required = {"config", "pm", "profile", "authorization"}
    required.update(f"teacher/{g}/{h}" for g in ("plain", "pm") for h in ("1d", "1w"))
    if roster is None:
        required.update(f"reference/{g}/{h}" for g in ("plain", "pm") for h in ("1d", "1w"))
    else:
        required.add("ensemble_scope")
        if any(name.startswith("reference/") for name in artifacts):
            raise GateBlocked("ensemble-only evaluation cannot include reference models")
    for arm, config in configs.items():
        required.add(f"meta/{arm}")
        for frequency in config["members"]:
            required.update(f"{kind}/{arm}/{frequency}" for kind in ("member", "transform", "oof"))
    if not required <= set(artifacts):
        raise GateBlocked("lock is missing config/PM/teacher/reference/member/meta/transform/OOF artifact bindings")
    for name, binding in artifacts.items():
        _sha(binding.get("sha256"), f"artifact {name}")
        path = binding.get("path")
        if not isinstance(path, str) or not path:
            raise GateBlocked(f"artifact {name} has no path")
        try:
            actual = sha256_file(path)
        except OSError as exc:
            raise IntegrityError(f"locked artifact unavailable: {name}") from exc
        if actual != binding["sha256"]:
            raise IntegrityError(f"locked artifact changed: {name}")
    if roster is not None:
        _validate_ensemble_inputs(value["protocol"], roster, artifacts)
    if artifacts["config"]["sha256"] != value["config_hash"] or artifacts["pm"]["sha256"] != value["pm_hash"]:
        raise IntegrityError("config/PM artifact does not bind lock identity")
    if artifacts["profile"]["sha256"] != authorization["profile_sha256"]:
        raise IntegrityError("saved authorization does not bind actual profile artifact")
    saved_authorization = _read_json(artifacts["authorization"]["path"])
    for key, expected in authorization.items():
        if key != "budget_hash" and saved_authorization.get(key) != expected:
            raise IntegrityError("saved budget authorization differs from locked decision")
    if canonical_hash({k: v for k, v in saved_authorization.items() if k != "budget_hash"}) != authorization["budget_hash"]:
        raise IntegrityError("saved budget authorization digest mismatch")
    for arm, config in configs.items():
        if artifacts[f"meta/{arm}"]["sha256"] != config["meta"]["state_at_B_hash"]:
            raise IntegrityError("meta state binding mismatch")
        for frequency, state in config["members"].items():
            for kind, field in (("member", "state_at_B_hash"), ("transform", "transform_hash"), ("oof", "oof_hash")):
                if artifacts[f"{kind}/{arm}/{frequency}"]["sha256"] != state[field]:
                    raise IntegrityError(f"{kind} state binding mismatch")
    return value


def _create_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    payload = _json_bytes(value) + b"\n"
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload); handle.flush(); os.fsync(handle.fileno())
        # Hard-link publishes the complete inode exclusively; interruption never
        # exposes a half-written lock or overwrites an existing selection.
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise IntegrityError(f"immutable artifact already exists: {path}") from exc
    finally:
        os.unlink(temporary)


def _read_json(path):
    try:
        return dict(_mapping(json.loads(Path(path).read_text(encoding="utf-8")), "artifact"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IntegrityError(f"unreadable integrity artifact: {path}") from exc


def lock_run(path, manifest):
    payload = _validate_lock(manifest)
    payload["_integrity"] = {"sha256": canonical_hash(payload)}
    _create_json(path, payload)
    return payload


def load_locked_run(path, *, source_hash=None, data_hash=None, protocol_hash=None):
    payload = _read_json(path)
    integrity = payload.pop("_integrity", None)
    if not isinstance(integrity, Mapping) or integrity.get("sha256") != canonical_hash(payload):
        raise IntegrityError("locked manifest integrity mismatch")
    _validate_lock(payload)
    for key, expected in (("source_hash", source_hash), ("data_hash", data_hash)):
        if expected is not None and payload[key] != expected:
            raise IntegrityError(f"locked {key} mismatch")
    if protocol_hash is not None and canonical_hash(payload["protocol"]) != protocol_hash:
        raise IntegrityError("locked protocol hash mismatch")
    payload["_integrity"] = integrity
    return payload


def release_test_once(state_path, freeze_path, *, allow_test=False):
    if allow_test is not True:
        raise GateBlocked("test remains closed without explicit --allow-test")
    locked = load_locked_run(freeze_path)
    marker = {"schema_version": 2, "status": "released", "freeze_hash": locked["_integrity"]["sha256"], "B": B, "E": E}
    marker["_integrity"] = {"sha256": canonical_hash(marker)}
    _create_json(state_path, marker)
    return marker


def verify_test_release(release_path, freeze_path, *, report, evidence, audit, protocol, source_hash, data_hash):
    # Authorization is already immutable in the lock, not fabricated here.
    locked = load_locked_run(freeze_path, source_hash=source_hash, data_hash=data_hash, protocol_hash=canonical_hash(protocol))
    assert_ready_for_fit(report, evidence=evidence, audit=audit, protocol=protocol, stage="test", authorization=locked.get("authorization"))
    for key, artifact in (("risk_report", report), ("evidence", evidence), ("audit", audit)):
        if locked["gate_bindings"][key] != canonical_hash(artifact):
            raise IntegrityError(f"locked {key} evidence changed")
    marker = _read_json(release_path); integrity = marker.pop("_integrity", None)
    if not isinstance(integrity, Mapping) or integrity.get("sha256") != canonical_hash(marker) or marker.get("freeze_hash") != locked["_integrity"]["sha256"] or marker.get("status") != "released":
        raise IntegrityError("release marker does not bind immutable lock")
    return locked


def _ledger_records(path):
    if not Path(path).exists():
        return []
    records = []
    previous = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line); digest = record.pop("_integrity")
        except (json.JSONDecodeError, KeyError) as exc:
            raise IntegrityError("incomplete/corrupt event ledger") from exc
        if record.get("previous_hash") != previous or digest != canonical_hash(record):
            raise IntegrityError("event ledger hash chain mismatch")
        previous = digest; records.append((record, digest))
    return records


def _append_ledger(path, record, records):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    record = {**record, "previous_hash": records[-1][1] if records else None}
    record["_integrity"] = canonical_hash(record)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(_json_bytes(record).decode() + "\n"); handle.flush(); os.fsync(handle.fileno())


def _event_state(records, event_id, payload_hash, kind):
    state = None
    for record, _ in records:
        if record["event_id"] != event_id:
            continue
        if record["payload_hash"] != payload_hash or record.get("kind") != kind:
            raise IntegrityError("resume payload or scope changed")
        if state == "completed" or record["status"] not in {"started", "completed"}:
            raise IntegrityError("event repeated after completion")
        state = record["status"]
    return state


def check_resume_event(path, event_id, payload_hash, *, kind="update"):
    records = _ledger_records(path); state = _event_state(records, event_id, payload_hash, kind)
    if state == "completed":
        if kind == "test":
            raise IntegrityError("completed test cannot be repeated")
        return "complete"
    if state == "started":
        return "resume"
    _append_ledger(path, {"event_id": event_id, "payload_hash": payload_hash, "kind": kind, "status": "started"}, records)
    return "new"


def complete_resume_event(path, event_id, payload_hash, *, kind="update"):
    records = _ledger_records(path); state = _event_state(records, event_id, payload_hash, kind)
    if state != "started":
        raise IntegrityError("cannot complete unstarted or already completed event")
    _append_ledger(path, {"event_id": event_id, "payload_hash": payload_hash, "kind": kind, "status": "completed"}, records)


def write_risk_report(path, report):
    validate_risk_report(report)
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(_json_bytes(report) + b"\n"); handle.flush(); os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)
