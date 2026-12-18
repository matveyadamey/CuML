"""Stage 4 selection, checkpoint binding and holdout isolation."""
from pathlib import Path

import pytest

from src.stage4 import gates
from src.stage4.gates import ARM_IDS
from src.stage4.runner import (B, E, RunnerError, Member, _compact_replay_rows, _lock, _smoke,
                               build_members, load_config, member_params, meta_folds,
                               require_authorization)
from src.stage4.search import pooled_roc_auc, remaining_trials
from src.stage4.resources import estimate_fit_ram_gib

CONFIG = Path(__file__).parents[1] / 'configs/stage4.json'


def test_compact_replay_rows_preserves_causal_known_at_from_horizon_field():
    import pandas as pd

    consumer = pd.DataFrame({
        'row_id': ['r1'],
        'ticker': ['AAA'],
        'begin': pd.to_datetime(['2024-01-01']),
        'observation_time': pd.to_datetime(['2024-01-01 10:00']),
        'target_known_at_1d': pd.to_datetime(['2024-01-02']),
        'feature': [1.0],
    })
    replay = _compact_replay_rows(consumer, ['feature'], horizon='1d')
    assert replay['known_at'].tolist() == [pd.Timestamp('2024-01-02')]
    assert replay['feature'].tolist() == [1.0]


def test_invalid_ensemble_scope_cannot_drop_another_frequency(tmp_path):
    import json
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    config['protocol']['evaluation']['excluded'].append('1d_lr__1w')
    path = tmp_path / 'changed.json'
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(gates.GateBlocked):
        load_config(path)


def test_larger_teacher_design_needs_more_memory():
    plain = estimate_fit_ram_gib(source_rows=279102, source_columns=1211,
        train_rows=279102, design_columns=1211)
    pm = estimate_fit_ram_gib(source_rows=279102, source_columns=1364,
        train_rows=279102, design_columns=1364)
    assert 0 < plain < pm


def test_teacher_ram_estimate_rejects_nonpositive_counts():
    with pytest.raises(ValueError):
        estimate_fit_ram_gib(source_rows=279102, source_columns=1364,
                             train_rows=-1, design_columns=1364)


def test_exact_architectures_have_independent_frequency_studies():
    members = build_members(load_config(CONFIG))
    assert {m.arm_id for m in members} == set(ARM_IDS)
    assert len(members) == len({m.member_id for m in members}) == 102
    assert len([m for m in members if m.group == 'plain']) == 54
    by_arm = {arm: [m.frequency for m in members if m.arm_id == arm] for arm in ARM_IDS}
    assert by_arm['1w_cb'] == by_arm['1w_cb_ts'] == [1, 2, 4, 8, 16, 32]
    assert by_arm['1w_lr'] == by_arm['1w_lr_ts'] == [1, 2, 4, 8, 16, 32, 64]
    assert by_arm['1d_cb'] == by_arm['1d_cb_ts__short'] == [1, 2, 4, 8, 16, 32, 64]
    assert len([m for m in members if m.group == 'pm']) == 48
    for member in members:
        assert member.group == ('pm' if member.arm_id.endswith('__short') else 'plain')
        assert member.temporal_smooth == member.arm_id.removesuffix('__short').endswith('_ts')


def test_shared_meta_validation_blocks_are_quarters_for_both_groups():
    config = load_config(CONFIG)
    plain = meta_folds(config, 'plain')
    assert plain == meta_folds(config, 'pm')
    assert [f['train_end'] for f in plain] == ['2025-01-01', '2025-04-01', '2025-07-01', '2025-10-01']
    assert plain[-1]['validation_end'] == B
    assert B == '2025-11-28T15:00:00'
    assert E == '2026-11-28T15:00:00'


def test_no_ts_gamma_and_distinct_pretrain_online_rates():
    config = load_config(CONFIG)
    for member in build_members(config):
        params = member_params(config, member, {'eta_start': .02, 'eta_online': .007})
        assert params['eta_start'] == .02
        assert params['eta_online'] == .007
        assert params['gamma'] == (.1 if member.temporal_smooth else 0.)


def test_profile_does_not_authorize_hpo(tmp_path):
    with pytest.raises(RunnerError):
        require_authorization(load_config(CONFIG), tmp_path, requested=False)
    with pytest.raises(RunnerError):
        require_authorization(load_config(CONFIG), tmp_path, requested=True)

def test_lock_emits_exact_contract_bindings_and_canonical_config(tmp_path, monkeypatch):
    import json

    config = load_config(CONFIG)
    members = tuple(next(member for member in build_members(config)
                         if member.arm_id == arm and member.frequency == 1)
                   for arm in config['arms'])
    digest = "a" * 64
    pm_path = tmp_path / "pm.parquet"
    pm_path.write_bytes(b"pm")
    profile_path = tmp_path / "profile_manifest.json"
    profile_path.write_text("{}", encoding="utf-8")
    authorization_path = tmp_path / config["hpo"]["authorization_file"]
    authorization_path.write_text("{}", encoding="utf-8")
    authorization = {"full_hpo": True, "profile_sha256": gates.sha256_file(profile_path),
                     "budget_hash": digest}

    for member in members:
        base = tmp_path / "members" / member.member_id
        base.mkdir(parents=True)
        native = base / "native.json"
        transform = base / "transform.json"
        teacher = base / "teacher"
        teacher.mkdir()
        (teacher / "teacher.json").write_text("{}", encoding="utf-8")
        transform.write_text("{}", encoding="utf-8")
        (base / "best-run").mkdir()
        (base / "best-run" / "predictions.parquet").write_bytes(b"oof")
        native.write_text(json.dumps({
            "lineage": {"preprocessor_path": str(transform), "teacher_path": str(teacher)}
        }), encoding="utf-8")
        state = {
            "params": member_params(config, member),
            "pretrain_hash": digest,
            "transform_hash": digest,
            "oof_hash": digest,
            "state_path": str(native),
        }
        (base / "state_at_B.json").write_text(json.dumps(state), encoding="utf-8")

    for arm in config["arms"]:
        meta = tmp_path / "meta" / arm
        meta.mkdir(parents=True)
        (meta / "best_params.json").write_text(
            json.dumps({"params": config["meta_defaults"]}), encoding="utf-8")
        (meta / "state_at_B.json").write_text("{}", encoding="utf-8")
        (meta / "cv_predictions.parquet").write_bytes(b"cv")
    (tmp_path / "selection_scores.json").write_text(json.dumps({
        "selection_scores": {
            horizon: {arm: {"roc_auc": .6, "cohort_hash": digest}
                      for arm in config["arms"] if arm.startswith(horizon + "_")}
            for horizon in ("1d", "1w")
        },
        "winners_by_horizon": {"1d": "1d_cb", "1w": "1w_cb"},
        "winner_tie_rule": "lexicographic_arm_id",
    }), encoding="utf-8")

    captured = {}
    monkeypatch.setattr(gates, "lock_run", lambda path, payload: captured.update(payload))
    gate = {"audit": {"cohort_hashes": {
        group: {horizon: digest for horizon in ("1d", "1w")}
        for group in ("plain", "pm")
    }}, "protocol": config["protocol"], "report": {}, "evidence": {}}
    identity = {"source_hash": digest, "data_hash": digest,
                "config_hash": gates.canonical_hash(config), "pm_hash": digest,
                "pm_path": str(pm_path), "config": config}

    _lock(config, members, tmp_path, gate, identity, authorization, None, None, None)

    artifacts = captured["artifact_bindings"]
    assert {"config", "pm", "profile", "authorization"} <= set(artifacts)
    assert {f"teacher/{group}/{horizon}" for group in ("plain", "pm")
            for horizon in ("1d", "1w")} <= set(artifacts)
    assert not any(key.startswith("reference/") for key in artifacts)
    scope_path = Path(artifacts["ensemble_scope"]["path"])
    scope = json.loads(scope_path.read_text(encoding="utf-8"))
    assert scope["members_by_arm"] == {m.arm_id: [m.member_id] for m in members}
    assert set(scope["excluded"]) == {"1w_cb__64mo", "1w_cb_ts__64mo"}
    assert gates.sha256_file(scope_path) == artifacts["ensemble_scope"]["sha256"]
    assert {f"member/{member.arm_id}/1" for member in members} <= set(artifacts)
    assert artifacts["config"]["sha256"] == identity["config_hash"]


 

def test_hpo_resume_respects_total_not_incremental_budget():
    assert remaining_trials(8, 3) == 5
    assert remaining_trials(8, 8) == 0
    assert remaining_trials(8, 9) == 0


def test_smoke_keeps_prepared_until_continuation(monkeypatch, tmp_path):
    import numpy as np
    import pandas as pd

    member = Member("1d_lr__1w", "1d_lr", "plain", "1d", "lr", False, 1, "w")
    fixture_config = {"arms": ["1d_lr"], "member_defaults": {}, "meta_defaults": {}}
    prepared = (
        pd.DataFrame(),
        np.empty((0, 0), dtype="float64"),
        {},
        pd.DataFrame(),
    )
    monkeypatch.setattr("src.stage4.runner._fixture",
                        lambda config: (fixture_config, pd.DataFrame(), {}))
    monkeypatch.setattr("src.stage4.runner.build_members", lambda config: (member,))
    monkeypatch.setattr("src.stage4.runner._prepare_fixture",
                        lambda *args: prepared)
    calls = []

    class SmokeReachedContinuation(RuntimeError):
        pass

    def fake_run(*args, **kwargs):
        calls.append(True)
        if len(calls) == 2:
            raise SmokeReachedContinuation
        return pd.DataFrame({"row_id": [], "p_up": []}), {
            "state_hash": "state", "final_snapshot": "snapshot"
        }
    monkeypatch.setattr("src.stage4.runner._run_member", fake_run)

    def fake_join(members):
        result = pd.DataFrame({"p_1w": []}, index=pd.RangeIndex(0))
        result.attrs["member_columns"] = ["p_1w"]
        return result
    monkeypatch.setattr("src.stage4.stacking.join_oof", fake_join)
    monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda self, *args, **kwargs: None)
    monkeypatch.setattr("src.stage4.runner._fit_meta_cv",
                        lambda *args, **kwargs: {"predictions": pd.DataFrame(), "fold_auc": []})
    def fake_freeze(*args, **kwargs):
        path = args[-1]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
        return {}
    monkeypatch.setattr("src.stage4.runner._freeze_meta", fake_freeze)
    with pytest.raises(SmokeReachedContinuation):
        _smoke(tmp_path, {"_source_hash": "source"}, object())
    assert len(calls) == 2


def test_joined_member_columns_exclude_mean_from_static_meta():
    import pandas as pd
    from src.stage4.stacking import join_oof
    frame = pd.DataFrame({'row_id':['a','b'],'ticker':['X','X'],
        'observation_time':pd.to_datetime(['2024-01-01','2024-01-02']),
        'target_known_at':pd.to_datetime(['2024-01-03','2024-01-04']),
        'horizon':['1d','1d'],'target':[0.,1.],'p_up':[.2,.8]})
    joined = join_oof({'1w':frame,'2w':frame.assign(p_up=[.3,.7])})
    assert joined.attrs['member_columns'] == ['p_1w','p_2w']
    assert joined['p_mean'].tolist() == [.25,.75]


def test_member_objective_ignores_pending_labels_and_uses_unweighted_auc():
    import pandas as pd
    from src.stage4.runner import _member_auc
    frame = pd.DataFrame({'row_id':['a','b','pending'],'horizon':['1d']*3,
        'observation_time':pd.to_datetime(['2025-01-01']*3),
        'target_known_at':[pd.Timestamp('2025-01-02'),pd.Timestamp('2025-01-02'),pd.Timestamp(B)],
        'eligible':[True,True,False],'target':[0.,1.,None],'p_up':[.2,.8,.99],
        'sample_weight':[100.,.01,None]})
    assert _member_auc(frame,'1d',B) == 1.


def test_undefined_member_auc_is_not_a_winning_trial():
    for value in (None, float('nan'), -.01, 1.01):
        with pytest.raises(RuntimeError):
            pooled_roc_auc(value)
