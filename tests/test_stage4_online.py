"""Causal online updates, recovery and inference checks."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.labels import sha256
from src.stage4.checkpoints import CheckpointStore
from src.stage4.data_features import load_inputs
from src.stage4.online import (run_member, load_state, save_ensemble_state, _pairs, _weights,
                               member_frequencies, cleanup_published_trial)
from src.stage4.runner import _release_prepared
from src.stage4.stacking import (join_oof, polynomial_design, fit_meta, meta_predict,
                                cross_validate_meta, serialize_meta, deserialize_meta)
from src.stage4.search import run_search


def _causal_edge_source():
    """Only invented candles; includes an explicit locked-year sentinel."""
    from src.stage4.data_features import HOLDOUT
    rows = []
    for i, day in enumerate(pd.bdate_range("2025-06-02", "2025-11-28")):
        for j, ticker in enumerate(("SYNTH_A", "SYNTH_B")):
            observation = day + pd.Timedelta(hours=10)
            rows.append({"ticker": ticker, "begin": observation-pd.Timedelta(hours=1),
                         "observation_time": observation,
                         "close": 100.+j*10.+2.*np.sin(i*.71+j)+.015*i})
    for j, ticker in enumerate(("SYNTH_A", "SYNTH_B")):
        rows.append({"ticker": ticker, "begin": HOLDOUT-pd.Timedelta(hours=1),
                     "observation_time": HOLDOUT, "close": 1.e8+j})
    return pd.DataFrame(rows)


def _causal_edge_pipeline(source, root, runtime):
    """Rebuild actual causal features, both teachers and signed consumer SHAP."""
    from src.stage4.data_features import HOLDOUT, Preprocessor, add_price_ratios
    from src.stage4.teachers import fit_teachers
    root.mkdir(parents=True, exist_ok=True)
    path = root/"synthetic-source.parquet"
    source.to_parquet(path, index=False)
    loaded = load_inputs(path, expected_sha256=sha256(path), until=HOLDOUT)
    features = add_price_ratios(loaded, min_observations=2, require_full_window=False)
    columns = ["close", "price_ratio_1w", "price_ratio_1m"]
    teachers = fit_teachers(features, columns, horizon="1d", teacher_start="2025-06-02",
        pretrain_start="2025-07-01", params={"min_rows": 8, "min_days": 5,
        "cb": {"iterations": 1, "depth": 2, "thread_count": 1},
        "lr": {"pretrain_steps": 5}}, runtime=runtime, output=root/"teacher")
    consumer = features.loc[features.observation_time.ge("2025-07-01")].sort_values(
        ["observation_time", "ticker"], kind="stable").reset_index(drop=True)
    phi, base = teachers.explain(consumer, "cb")
    np.testing.assert_allclose(base+phi.sum(axis=1), teachers.raw_predict(consumer, "cb"),
                               atol=1e-8, rtol=1e-8)
    augmented = teachers.augment(consumer, "lr")
    shap_columns = [name for name in augmented if name.startswith("shap_cb__")]
    transform = Preprocessor.fit(augmented.loc[augmented.observation_time.lt("2025-08-01")],
        columns+shap_columns, cutoff="2025-08-01", horizon="1d")
    transform.save(root/"preprocessor.json")
    X = transform.transform(augmented)
    trajectory = {"pretrain_start": "2025-07-01", "pretrain_end": "2025-08-01",
        "end": HOLDOUT.isoformat(), "split": "walkforward", "min_update_rows": 2,
        "feature_names": transform.feature_names, "raw_feature_names": columns,
        "teacher_path": str(root/"teacher"), "teacher_version": teachers.metadata["identity"],
        "preprocessor_path": str(root/"preprocessor.json")}
    params = {"family": "lr", "alpha": .001, "rho": .5, "gamma": 0., "lambda": .5,
        "pretrain_steps": 8, "update_steps": 3, "eta_start": .1, "eta_online": .05,
        "anchor_size": 8, "threads": 1, "seed": 42}
    return loaded, augmented, X, shap_columns, trajectory, params


def _causal_edge_run(prepared, params, root, runtime):
    _, frame, X, _, trajectory, _ = prepared
    return run_member(frame, X, horizon="1d", group="plain", arm="1d_lr", frequency=1,
        trajectory=trajectory, params=params, runtime=runtime, resources=None, output=root)


def _causal_edge_semantics(root, X, frame, cutoff):
    """Compare model/ledger meaning, never elapsed time or machine paths."""
    from src.stage4.models import load_model
    store = CheckpointStore(root/"checkpoints")
    positions = {value: index for index, value in enumerate(frame.row_id)}
    result = {}
    for event in sorted(store.events.iterdir()):
        if event.name.startswith("."):
            continue
        snapshot = store.load_event(event.name)
        state = snapshot["state"]
        if pd.Timestamp(state["covered_until"]) > cutoff:
            continue
        proof = store.load_proof(state["pretrain_proof"])
        used = set(proof["row_ids"])
        for reference in state["used_proofs"]:
            used.update(store.load_proof(reference)["row_ids"])
        pending = store.load_proof(state["pending_proof"])["row_ids"]
        model = store.load_models(snapshot, load_model)["member"]
        anchor = X[[positions[value] for value in proof["anchor_ids"]]]
        result[event.name] = {"training_hash": state["training_hash"],
            "used": sorted(used), "pending": sorted(pending), "version": state["version"],
            "next_due_count": state["next_due_count"], "anchor_p": model.predict_proba(anchor)}
    return result


def test_fixed_params_causal_prefix_before_future_changes(runtime, tmp_path):
    source = _causal_edge_source()
    baseline = _causal_edge_pipeline(source, tmp_path/"baseline-data", runtime)
    before = _causal_edge_run(baseline, baseline[-1], tmp_path/"baseline-run", runtime)
    for number, cutoff in enumerate(pd.to_datetime(["2025-09-01", "2025-10-01", "2025-11-01"])):
        changed = source.copy()
        changed.loc[changed.observation_time.ge(cutoff), "close"] *= 1.7
        altered = _causal_edge_pipeline(changed, tmp_path/f"changed-data-{number}", runtime)
        # Rebuilt labels whose realization is future may differ before cutoff.
        # Also perturb future labels explicitly, without touching released ones.
        future_labels = altered[1].target_known_at_1d.ge(cutoff)
        altered[1].loc[future_labels, "target_dir_1d"] = 1.-altered[1].loc[future_labels, "target_dir_1d"]
        after = _causal_edge_run(altered, baseline[-1], tmp_path/f"changed-run-{number}", runtime)
        mask = baseline[1].observation_time.lt(cutoff)
        assert mask.any() and (~mask).any()
        assert baseline[1].loc[mask, "row_id"].tolist() == altered[1].loc[mask, "row_id"].tolist()
        np.testing.assert_allclose(baseline[2][mask], altered[2][mask], atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(baseline[1].loc[mask, baseline[3]],
                                   altered[1].loc[mask, altered[3]], atol=1e-8, rtol=1e-8)
        columns = ["row_id", "p_up", "member_version", "prediction_hash"]
        pd.testing.assert_frame_equal(before.loc[before.observation_time.lt(cutoff), columns].reset_index(drop=True),
            after.loc[after.observation_time.lt(cutoff), columns].reset_index(drop=True), atol=1e-10, rtol=1e-10)
        first = _causal_edge_semantics(tmp_path/"baseline-run", baseline[2], baseline[1], cutoff)
        second = _causal_edge_semantics(tmp_path/f"changed-run-{number}", altered[2], altered[1], cutoff)
        assert first and first.keys() == second.keys()
        for event, state in first.items():
            for field in ("training_hash", "used", "pending", "version", "next_due_count"):
                assert state[field] == second[event][field]
            np.testing.assert_allclose(state["anchor_p"], second[event]["anchor_p"], atol=1e-10, rtol=1e-10)


def test_synthetic_holdout_isolated_from_member_hpo_oof_meta(runtime, tmp_path):
    from src.stage4.data_features import HOLDOUT
    from src.stage4.stacking import _auc, save_meta, load_meta
    source = _causal_edge_source()
    outputs = []
    for number, sentinel in enumerate((1.e8, -9.e8)):
        raw = source.copy()
        raw.loc[raw.observation_time.ge(HOLDOUT), "close"] = sentinel
        prepared = _causal_edge_pipeline(raw, tmp_path/f"data-{number}", runtime)
        loaded = prepared[0]
        assert loaded.observation_time.lt(HOLDOUT).all()
        assert loaded.attrs["test_rows_materialized"] == 0
        assert len(loaded) == int(raw.observation_time.lt(HOLDOUT).sum())
        # Each independent SQLite study really evaluates two different settings.
        # Trial-number dispatch guarantees both proposals are exercised even if
        # the sampler's categorical draw happens to repeat.
        tried = []
        def objective(trial):
            alpha = (.0001, .05)[trial.number]
            trial.set_user_attr("executed_alpha", alpha)
            predictions = _causal_edge_run(prepared, {**prepared[-1], "alpha": alpha},
                tmp_path/f"study-{number}"/f"trial-{trial.number}", runtime)
            eligible = predictions.eligible & predictions.target.isin([0, 1])
            score = _auc(predictions.loc[eligible, "target"], predictions.loc[eligible, "p_up"])
            tried.append((alpha, score))
            return score
        selection = run_search(objective, storage_path=tmp_path/f"study-{number}"/"search.sqlite",
                               study_name="synthetic-isolation", n_trials=2, seed=42)
        assert len(tried) == 2 and tried[0][0] != tried[1][0]
        best_alpha = max(enumerate(tried), key=lambda item: (item[1][1], -item[0]))[1][0]
        best_params = {**prepared[-1], "alpha": best_alpha}
        oof = _causal_edge_run(prepared, best_params, tmp_path/f"best-{number}", runtime)
        oof_path = tmp_path/f"dev-oof-{number}.parquet"
        oof.to_parquet(oof_path, index=False)
        joined = join_oof({"1w": pd.read_parquet(oof_path)})
        meta = fit_meta(joined, ["p_1w"], HOLDOUT, degree=2, C=2., rho=.5,
                        horizon="1d", min_rows=8, max_iter=100, runtime=runtime)
        meta_path = tmp_path/f"frozen-meta-{number}.json"
        save_meta(meta, meta_path)
        reloaded = load_meta(meta_path)
        np.testing.assert_array_equal(meta_predict(meta, joined), meta_predict(reloaded, joined))
        outputs.append((loaded, best_params, selection, pd.read_parquet(oof_path), serialize_meta(reloaded)))
    pd.testing.assert_frame_equal(outputs[0][0], outputs[1][0])
    assert outputs[0][1] == outputs[1][1]
    assert outputs[0][2].best_params == outputs[1][2].best_params
    assert outputs[0][2].best_value == outputs[1][2].best_value
    columns = ["row_id", "observation_time", "p_up", "member_version", "prediction_hash", "target", "target_known_at", "eligible"]
    pd.testing.assert_frame_equal(outputs[0][3][columns], outputs[1][3][columns], atol=1e-10, rtol=1e-10)
    assert outputs[0][4] == outputs[1][4]


@pytest.fixture
def runtime():
    from src.stage4.runtime import require_remote
    value = {"authorized": True}
    try:
        require_remote(value)
    except RuntimeError:
        pytest.skip("model fitting requires authorization")
    return value


@pytest.fixture
def fixture():
    rows = []
    for i, day in enumerate(pd.date_range("2024-01-01", "2024-05-04", freq="D")):
        if day.dayofweek >= 5:
            continue
        for j, ticker in enumerate(("SBER", "VTBR")):
            obs = day + pd.Timedelta(hours=10)
            rows.append({"row_id": f"{ticker}-{i}", "ticker": ticker, "begin": obs-pd.Timedelta(hours=1),
                         "observation_time": obs, "known_at": obs+pd.Timedelta(days=3),
                         "target": float((i+j) % 3 != 0), "entry_price": 100., "exit_price": 101.,
                         "x": np.sin(i*.3)+j*.2, "bank": float(j)})
    frame = pd.DataFrame(rows)
    trajectory = {"pretrain_start": "2024-01-01", "pretrain_end": "2024-01-15", "end": "2024-04-01",
                  "feature_names": ["x", "bank"], "raw_feature_names": ["x", "bank"],
                  "split": "walkforward", "min_update_rows": 2}
    params = {"alpha": .001, "rho": .5, "gamma": .02, "lambda": .5, "pretrain_steps": 20,
              "update_steps": 5, "pretrain_trees": 2, "update_trees": 1, "depth": 2,
              "threads": 1, "seed": 42, "anchor_size": 8, "eta_start": .1, "eta_online": .05}
    return frame, trajectory, params


def run(frame, trajectory, params, runtime, output, frequency=1, family="lr", horizon="1d"):
    from src.stage4.resources import FitBudget
    budget = FitBudget(cpu_threads=2, ram_gib=3.)
    with budget.native_limits(blas_threads=1):
        return run_member(frame, frame[["x", "bank"]], horizon=horizon, group="plain", arm=f"{horizon}_{family}_ts",
                          frequency=frequency, trajectory=trajectory, params={**params, "family": family},
                          runtime=runtime, resources=budget, output=output)


def test_effective_native_threads_respect_physical_cpu_without_changing_lr():
    from src.stage4.online import _effective_threads
    class Budget:
        cpu_threads = 2
    assert _effective_threads("cb", Budget()) == 2
    assert _effective_threads("lr", Budget()) == 1
    class Remote:
        cpu_threads = 32
    assert _effective_threads("cb", Remote()) == 4


def test_calendar_frequency_caps_and_batch_local_pairs():
    assert member_frequencies("1w", "pm") == (1, 2, 4, 8, 16)
    assert member_frequencies("1w", "plain")[-1] == 64
    frame = pd.DataFrame({"ticker": ["A", "B", "A", "A", "B"],
                          "observation_time": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-03", "2024-01-02", "2024-01-02"])})
    np.testing.assert_array_equal(_pairs(frame, [2, 3, 4]), [[1, 0]])


def test_weights_do_not_use_future_intraday_counts():
    frame = pd.DataFrame({"ticker": ["A", "A", "B", "A"], "begin": pd.to_datetime([
        "2024-01-01 10:00", "2024-01-01 11:00", "2024-01-01 10:00", "2024-01-01 15:00"])})
    np.testing.assert_allclose(_weights(frame, [0, 1, 2], "1d"), [.75, .75, 1.5])


def test_release_prepared_closes_owned_mmaps(tmp_path):
    path = tmp_path / "design.npy"
    mmap = np.memmap(path, mode="w+", dtype="float64", shape=(2, 2))
    mmap[:] = 1.
    prepared = {"member": (pd.DataFrame({"row_id": ["a", "b"]}), mmap, {}, pd.DataFrame())}
    _release_prepared(prepared)
    assert prepared == {}
    assert mmap._mmap.closed


def test_published_trial_cleanup_preserves_immutable_artifacts(tmp_path):
    output = tmp_path / "trial"
    store = CheckpointStore(output / "checkpoints")
    event = store.commit("trial-final", {
        "event_id": "trial-final", "covered_until": "2024-01-08",
        "ledger": {"used_count": 2, "pending_count": 1},
    }, predictions=[{"row_id": "a", "p_up": .3}, {"row_id": "b", "p_up": .7}])
    trial = output / ".trial-oof"
    trial.mkdir()
    (trial / "000000.parquet.partial").write_bytes(b"temporary")
    protected = {
        "study.sqlite": b"study",
        "trials.csv": b"trials",
        "predictions.parquet": b"predictions",
        "final_state.json": b"state",
        "teachers/teacher.json": b"teacher",
        "features/immutable.npy": b"immutable",
        "lineage/manifest.json": b"lineage",
        "current-trial/state.json": b"active",
        "checkpoints/events/trial-final/manifest.json":
            (event / "manifest.json").read_bytes(),
    }
    for relative, content in protected.items():
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    assert cleanup_published_trial(
        output,
        published_event=event,
        active_workers=0,
        resume_dependency=False,
    ) is True
    assert not trial.exists()
    for relative in protected:
        assert (output / relative).exists()


def test_published_trial_cleanup_skips_active_or_incomplete_trial(tmp_path):
    output = tmp_path / "trial"
    trial = output / ".trial-oof"
    trial.mkdir(parents=True)
    (trial / "000000.parquet").write_bytes(b"temporary")
    busy = type("Busy", (), {
        "snapshot": lambda self: {"active_jobs": 1, "leased_threads": 1, "leased_ram_gib": 1.},
    })()
    store = CheckpointStore(output / "checkpoints")
    published = store.commit("published", {"event_id": "published", "covered_until": "2024-01-08"})
    assert cleanup_published_trial(
        output,
        published_event=published,
        resources=busy,
        active_workers=0,
        resume_dependency=False,
    ) is False
    assert trial.exists()
    assert cleanup_published_trial(
        output,
        published_event=None,
        active_workers=0,
        resume_dependency=False,
    ) is False
    assert trial.exists()
    incomplete = output / "checkpoints" / "events" / "incomplete"
    incomplete.mkdir(parents=True)
    (incomplete / "state.json").write_text("{}", encoding="utf-8")
    assert cleanup_published_trial(
        output,
        published_event=incomplete,
        resources=busy,
        active_workers=0,
        resume_dependency=False,
    ) is False
    assert cleanup_published_trial(
        output,
        published_event=incomplete,
        active_workers=1,
        resume_dependency=False,
    ) is False
    assert cleanup_published_trial(
        output,
        published_event=incomplete,
        active_workers=1,
        resume_dependency=False,
    ) is False
    assert trial.exists()
    assert cleanup_published_trial(
        output,
        published_event=incomplete,
        active_workers=0,
        resume_dependency=True,
    ) is False
    assert trial.exists()
    assert cleanup_published_trial(
        output,
        published_event=incomplete,
        active_workers=0,
        resume_dependency=False,
    ) is False
    assert trial.exists()


def test_published_trial_cleanup_preserves_prediction_and_ledger_parity(tmp_path):
    output = tmp_path / "trial"
    store = CheckpointStore(output / "checkpoints")
    rows = [{"row_id": "a", "p_up": .300000001}, {"row_id": "b", "p_up": .699999999}]
    event = store.commit("trial-final", {
        "event_id": "trial-final", "covered_until": "2024-01-08",
        "ledger": {"used_count": 4, "pending_count": 3},
    }, predictions=rows)
    (output / ".trial-oof").mkdir()
    result = pd.DataFrame(rows)
    (output / "final_state.json").write_text(json.dumps({
        "checkpoint_path": str(event), "ledger": {"used_count": 4, "pending_count": 3},
    }), encoding="utf-8")
    assert cleanup_published_trial(
        output,
        published_event=event,
        active_workers=0,
        resume_dependency=False,
    ) is True
    loaded = store.read_prediction_rows()
    np.testing.assert_allclose(
        pd.DataFrame(loaded).set_index("row_id").p_up.sort_index(),
        result.set_index("row_id").p_up.sort_index(),
        atol=1e-8, rtol=0,
    )
    assert json.loads((output / "final_state.json").read_text())["ledger"] == {
        "used_count": 4, "pending_count": 3,
    }


def test_atomic_event_pointer_cut_and_integrity(tmp_path, monkeypatch):
    store = CheckpointStore(tmp_path)
    original = store._pointer
    def cut(_):
        raise OSError("power-cut")
    monkeypatch.setattr(store, "_pointer", cut)
    state = {"event_id": "e1", "covered_until": "2024-01-08"}
    with pytest.raises(OSError):
        store.commit("e1", state, predictions=[{"row_id": "a", "p_up": .3}])
    monkeypatch.setattr(store, "_pointer", original)
    assert store.load_latest()["event_id"] == "e1"
    store.commit("e1", state, predictions=[{"row_id": "a", "p_up": .3}])
    assert store.read_prediction_rows() == [{"row_id": "a", "p_up": .3}]
    with pytest.raises(ValueError, match="different state"):
        store.commit("e1", state, predictions=[{"row_id": "a", "p_up": .9}])
    (store.load_event("e1")["path"] / "predictions.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="integrity"):
        store.load_event("e1")


@pytest.mark.parametrize("family", ["lr", "cb"])
def test_distinct_pretrain_strict_labels_resume_future_prefix(runtime, fixture, tmp_path, monkeypatch, family):
    frame, trajectory, params = fixture
    # known_at exactly S must remain pending at pretrain.
    frame.loc[0, "known_at"] = pd.Timestamp(trajectory["pretrain_end"])
    baseline = run(frame, trajectory, params, runtime, tmp_path / "base", family=family)
    proof = CheckpointStore(tmp_path / "base" / "checkpoints").load_proof(
        {"path": baseline.pretrain_proof.iloc[0], "sha256": baseline.pretrain_proof_sha256.iloc[0]})
    assert frame.row_id.iloc[0] not in proof["row_ids"]
    original = CheckpointStore.commit
    count = 0
    def interrupt(self, *args, **kwargs):
        nonlocal count
        result = original(self, *args, **kwargs)
        count += 1
        if count == 3:
            raise RuntimeError("actual interrupted publication")
        return result
    monkeypatch.setattr(CheckpointStore, "commit", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        run(frame, trajectory, params, runtime, tmp_path / "resume", family=family)
    monkeypatch.setattr(CheckpointStore, "commit", original)
    resumed = run(frame, trajectory, params, runtime, tmp_path / "resume", family=family)
    columns = ["row_id", "p_up", "member_version", "snapshot_id"]
    pd.testing.assert_frame_equal(baseline[columns], resumed[columns], atol=1e-10, rtol=1e-10)
    changed = frame.copy()
    future = changed.observation_time.ge("2024-03-01")
    changed.loc[future, "x"] += 50
    changed.loc[future, "target"] = 1-changed.loc[future, "target"]
    other = run(changed, trajectory, params, runtime, tmp_path / "future", family=family)
    before = baseline.loc[pd.to_datetime(baseline.observation_time).lt("2024-03-01"), columns]
    after = other.loc[pd.to_datetime(other.observation_time).lt("2024-03-01"), columns]
    pd.testing.assert_frame_equal(before, after, atol=1e-10, rtol=1e-10)
    final = json.loads((tmp_path / "resume" / "final_state.json").read_text())
    assert final["ledger"]["used_count"] + final["ledger"]["pending_count"] == len(frame.loc[
        frame.observation_time.ge(trajectory["pretrain_start"]) & frame.observation_time.lt(trajectory["end"])])
    # Separate calls with different frequency settings really pretrain separately.
    from src.stage4 import models
    fits = []
    initial = models.fit_initial
    def record(*args, **kwargs):
        fitted = initial(*args, **kwargs)
        fits.append(fitted)
        return fitted
    monkeypatch.setattr(models, "fit_initial", record)
    run(frame, trajectory, params, runtime, tmp_path / "f1", frequency=1, family=family)
    run(frame, trajectory, {**params, "alpha": .02, "l2_leaf_reg": 20}, runtime, tmp_path / "f2", frequency=2, family=family)
    assert len(fits) == 2 and fits[0] is not fits[1]


def test_test_continuation_keeps_late_labels_schedule_and_no_pretrain(runtime, fixture, tmp_path, monkeypatch):
    frame, trajectory, params = fixture
    continuous = run(frame, {**trajectory, "end": "2024-05-01"}, params, runtime, tmp_path / "all")
    prefix = frame.loc[frame.observation_time.lt(trajectory["end"])].copy()
    hidden = prefix.known_at.ge(trajectory["end"])
    prefix.loc[hidden, "target"] = np.nan
    prefix.loc[hidden, "known_at"] = pd.NaT
    run(prefix, trajectory, params, runtime, tmp_path / "wf")
    from src.stage4 import models
    def forbidden(*args, **kwargs):
        raise AssertionError("test refit")
    monkeypatch.setattr(models, "fit_initial", forbidden)
    test = run(frame, {**trajectory, "end": "2024-05-01", "split": "test",
                       "resume_from": str(tmp_path / "wf" / "checkpoints")}, params, runtime, tmp_path / "test")
    expected = continuous.loc[pd.to_datetime(continuous.observation_time).ge("2024-04-01")]
    np.testing.assert_allclose(test.p_up, expected.p_up, atol=1e-10, rtol=1e-10)
    assert test.row_id.tolist() == expected.row_id.tolist()
    assert test.split.eq("test").all()


def test_test_continuation_keeps_frozen_trial_tree_store_immutable(runtime, fixture, tmp_path):
    frame, trajectory, params = fixture
    before = tmp_path / "source"
    after = tmp_path / "continuation"
    prefix = frame.loc[frame.observation_time.lt(trajectory["end"])].copy()
    run(prefix, {**trajectory, "persistence": "trial"}, params, runtime, before, family="cb")
    source = before / "checkpoints"
    hashes = {p.name: sha256(p) for p in (source / "native-trees").glob("*.cbm")}
    actual = run(frame, {**trajectory, "end": "2024-05-01", "split": "test",
                         "resume_from": str(source)}, params, runtime, after, family="cb")
    assert hashes and {p.name: sha256(p) for p in (source / "native-trees").glob("*.cbm")} == hashes
    state = json.loads((after / "final_state.json").read_text())
    assert Path(state["tree_store"]) == after / "checkpoints" / "native-trees"
    assert state["version"] > json.loads((before / "final_state.json").read_text())["version"]
    replayed = run(frame, {**trajectory, "end": "2024-05-01", "split": "test",
                           "resume_from": str(source)}, params, runtime, after, family="cb")
    np.testing.assert_array_equal(replayed.p_up, actual.p_up)


def test_failed_update_rolls_back_without_consuming_ids(runtime, fixture, tmp_path, monkeypatch):
    from src.stage4.models import LogisticModel
    frame, trajectory, params = fixture
    original = LogisticModel.update
    def broken(self, *args, **kwargs):
        original(self, *args, **kwargs)
        raise ArithmeticError("injected mutation before crash")
    monkeypatch.setattr(LogisticModel, "update", broken)
    with pytest.raises(ArithmeticError):
        run(frame, trajectory, params, runtime, tmp_path)
    store = CheckpointStore(tmp_path / "checkpoints")
    prior = store.load_latest()["state"]
    assert prior["version"] == 0
    monkeypatch.setattr(LogisticModel, "update", original)
    result = run(frame, trajectory, params, runtime, tmp_path)
    assert result.member_version.nunique() > 1


def test_trial_chunked_oof_matches_full_and_does_not_claim_historical_snapshot(runtime, fixture, tmp_path):
    frame, trajectory, params = fixture
    full = run(frame, trajectory, params, runtime, tmp_path/"full")
    trial = run(frame, {**trajectory, "persistence": "trial"}, params, runtime, tmp_path/"trial")
    np.testing.assert_array_equal(full.p_up, trial.p_up)
    assert full.prediction_hash.tolist() == trial.prediction_hash.tolist()
    assert trial.snapshot_id.isna().all() and trial.checkpoint_path.isna().all()
    assert list((tmp_path/"trial"/"checkpoints"/"events"/"trial-final"/"predictions").glob("*.parquet"))
    assert not (tmp_path/"trial"/".trial-oof").exists()
    pending = ~trial.eligible
    assert trial.loc[pending, ["target", "exit_price", "sample_weight"]].isna().all().all()
    assert trial.loc[~pending, "sample_weight"].gt(0).all()
    assert trial.score_cutoff.eq("2024-04-01T00:00:00").all()
    stored = pd.read_parquet(tmp_path/"trial"/"predictions.parquet")
    for field in ("begin", "observation_time", "known_at", "target_known_at"):
        assert stored[field].dtype == np.dtype("datetime64[ns]")
    filtered = pd.read_parquet(tmp_path/"trial"/"predictions.parquet",
                               filters=[("observation_time", ">=", pd.Timestamp("2024-03-01")),
                                        ("observation_time", "<", pd.Timestamp("2024-04-01"))])
    assert filtered.row_id.tolist() == trial.loc[trial.observation_time.ge("2024-03-01"), "row_id"].tolist()


def test_minimum_batch_and_single_class_retain_ids(runtime, fixture, tmp_path):
    frame, trajectory, params = fixture
    frame.loc[frame.observation_time.ge("2024-01-15") & frame.observation_time.lt("2024-02-01"), "target"] = 1.
    result = run(frame, {**trajectory, "min_update_rows": 30}, params, runtime, tmp_path)
    final = json.loads((tmp_path / "final_state.json").read_text())
    assert final["update_counts"]["skipped"] > 0
    assert final["update_counts"]["updated"] > 0
    assert result.p_up.between(0, 1).all()


def test_calendar_months_keep_origin_and_shift_to_observation(runtime, fixture, tmp_path):
    frame, trajectory, params = fixture
    trajectory = {**trajectory, "pretrain_end": "2024-01-31", "end": "2024-05-01"}
    result = run(frame, trajectory, params, runtime, tmp_path, horizon="1w")
    store = CheckpointStore(tmp_path/"checkpoints")
    events = [json.loads((path/"state.json").read_text()) for path in store.events.iterdir() if not path.name.startswith(".")]
    cutoffs = [state["event_time"] for state in events]
    assert "2024-02-29T10:00:00" in cutoffs
    # March31 is Sunday: execution Monday Apr1; next clock remains Apr30.
    assert "2024-04-01T10:00:00" in cutoffs
    assert "2024-04-30T10:00:00" in cutoffs
    assert result.row_id.is_unique


def test_converged_noop_consumes_batch_once(runtime, fixture, tmp_path):
    frame, trajectory, params = fixture
    frame["x"], frame["bank"] = 0., 0.
    # Each day contains opposite classes, so weighted prior is exactly .5.
    frame["target"] = (np.arange(len(frame)) % 2).astype(float)
    result = run(frame, trajectory, params, runtime, tmp_path)
    final = json.loads((tmp_path/"final_state.json").read_text())
    assert final["update_counts"]["converged_noop"] > 0
    assert final["version"] == 0
    assert result.p_up.eq(.5).all()
    ids = set()
    store = CheckpointStore(tmp_path/"checkpoints")
    for reference in final["used_proofs"]:
        consumed = store.load_proof(reference)["row_ids"]
        assert not ids.intersection(consumed)
        ids.update(consumed)


def test_polynomial_terms_and_immutable_join():
    design, powers = polynomial_design(np.array([[2., 3.]]), 3)
    np.testing.assert_array_equal(design, [[2, 3, 4, 6, 9, 8, 12, 18, 27]])
    assert len(powers) == 9
    base = pd.DataFrame({"row_id": ["a", "b"], "ticker": ["A", "B"], "horizon": "1d",
                         "observation_time": pd.to_datetime(["2024-01-01"]*2),
                         "target_known_at": pd.to_datetime(["2024-01-02"]*2), "target": [0, 1], "p_up": [.2, .8]})
    joined = join_oof({"1w": base, "2w": base.iloc[::-1]})
    np.testing.assert_array_equal(joined.p_1w, joined.p_2w)
    changed = base.copy()
    changed.loc[0, "target"] = 1
    with pytest.raises(ValueError, match="target"):
        join_oof({"1w": base, "2w": changed})
    with pytest.raises(ValueError, match="coverage"):
        join_oof({"1w": base, "2w": base.iloc[:1]})


def test_real_raw_static_ensemble_replay_and_common_background(runtime, fixture, tmp_path):
    from src.stage4.data_features import Preprocessor
    from src.stage4.teachers import fit_teachers
    frame, trajectory, params = fixture
    frame["target_dir_1d"], frame["target_known_at_1d"], frame["target_status_1d"] = frame.target, frame.known_at, "OK"
    pair = fit_teachers(frame, ["x", "bank"], horizon="1d", teacher_start="2024-01-01",
                        pretrain_start="2024-01-15", params={"min_rows": 8, "min_days": 3,
                        "cb": {"iterations": 1, "depth": 2, "thread_count": 1},
                        "lr": {"pretrain_steps": 5}}, runtime=runtime, output=tmp_path/"teacher")
    raw = frame.loc[frame.observation_time.ge("2024-01-15")].copy()
    augmented = pair.augment(raw, "lr")
    columns = ["x", "bank", *[name for name in augmented if name.startswith("shap_cb__")]]
    transform = Preprocessor.fit(augmented.loc[augmented.observation_time.lt("2024-01-29")],
                                 columns, cutoff="2024-01-29", horizon="1d")
    transform.save(tmp_path/"transform.json")
    trajectory = {**trajectory, "pretrain_start": "2024-01-15", "pretrain_end": "2024-01-29",
                  "end": "2024-04-01", "feature_names": transform.feature_names,
                  "teacher_path": str(tmp_path/"teacher"), "preprocessor_path": str(tmp_path/"transform.json"),
                  "teacher_version": pair.metadata["identity"]}
    members = {}
    for frequency in (1, 2):
        members[str(frequency)] = run_member(augmented, transform.transform(augmented), horizon="1d", group="plain",
            arm="1d_lr_ts", frequency=frequency, trajectory=trajectory, params={**params, "family": "lr"},
            runtime=runtime, resources=None, output=tmp_path/str(frequency))
    joined = join_oof(members)
    meta = fit_meta(joined, ["p_1", "p_2"], "2024-04-01", degree=2, C=10, rho=.5, min_rows=8, runtime=runtime)
    # Bind snapshots actually used for a shared final inference interval.
    selected = joined.iloc[[-1]]
    paths = {name: selected[f"checkpoint_path__{name}"].iloc[0] for name in members}
    bound = save_ensemble_state(tmp_path/"ensemble", member_snapshots=paths, meta=meta,
                                arm="1d_lr_ts", horizon="1d", group="plain")
    state = load_state(tmp_path/"ensemble", horizon="1d")
    raw_selected = raw.set_index("row_id").loc[selected.row_id].reset_index()
    np.testing.assert_allclose(state["predict_fn"](raw_selected), meta_predict(meta, selected), atol=1e-10, rtol=1e-10)
    assert state["snapshot_id"] == bound["snapshot_id"]
    assert state["background_row_ids"] == state["pretrain_row_ids"]
    assert set(state["background_row_ids"]).issubset(set(raw.row_id))
    # Meta is never modified by test/replay prediction.
    original = serialize_meta(meta)
    state["predict_fn"](raw_selected)
    assert serialize_meta(meta) == original
    manifest = tmp_path/"ensemble"/"meta.json"
    manifest.write_text(manifest.read_text().replace('"degree": 2', '"degree": 3'))
    with pytest.raises(ValueError, match="integrity"):
        load_state(tmp_path/"ensemble", horizon="1d")


def test_static_polynomial_meta_causal_folds_and_reload(runtime):
    days = pd.date_range("2020-01-01", periods=80, freq="D")
    p = .1+.8*(np.arange(80) % 7)/6
    data = pd.DataFrame({"row_id": [str(i) for i in range(80)], "ticker": "A", "begin": days,
                         "observation_time": days, "target_known_at": days+pd.Timedelta(days=2),
                         "target": (p > .5).astype(float), "p_1w": p, "p_2w": 1-p*.5})
    folds = [{"train_end": "2020-02-01", "validation_end": "2020-02-20"},
             {"train_end": "2020-02-20", "validation_end": "2020-03-15"}]
    cv = cross_validate_meta(data, ["p_1w", "p_2w"], folds, params={"degree": 2, "C": 10., "rho": .5},
                             runtime=runtime, horizon="1d", min_rows=8)
    assert cv["mean_auc"] == pytest.approx(np.mean(cv["fold_auc"]))
    state = fit_meta(data, ["p_1w", "p_2w"], "2020-03-15", degree=2, C=10., rho=.5, runtime=runtime, min_rows=8)
    before = meta_predict(state, data)
    reloaded = deserialize_meta(serialize_meta(state))
    np.testing.assert_array_equal(before, meta_predict(reloaded, data))
    changed = data.copy()
    future = changed.observation_time.ge("2020-03-15")
    changed.loc[future, ["target", "p_1w"]] = [0, .99]
    other = fit_meta(changed, ["p_1w", "p_2w"], "2020-03-15", degree=2, C=10., rho=.5, runtime=runtime, min_rows=8)
    assert other.version == state.version
    assert serialize_meta(reloaded) == serialize_meta(state)
    explicit = pd.Series(np.linspace(.5, 2., len(data)), index=data.index)
    weighted = fit_meta(data, ["p_1w", "p_2w"], "2020-03-15", degree=2, C=10., rho=.5,
                        sample_weight=explicit, runtime=runtime, min_rows=8)
    reordered = fit_meta(data, ["p_1w", "p_2w"], "2020-03-15", degree=2, C=10., rho=.5,
                         sample_weight=explicit.iloc[::-1], runtime=runtime, min_rows=8)
    np.testing.assert_array_equal(meta_predict(weighted, data), meta_predict(reordered, data))
    mature = data.observation_time.lt("2020-03-15") & data.target_known_at.lt("2020-03-15")
    assert weighted.diagnostics["alpha"] == pytest.approx(1/(10.*explicit.loc[mature].sum()))
    assert not np.array_equal(meta_predict(weighted, data), before)


def test_compact_replay_rows_preserve_consumer_order_and_raw_dtypes():
    from src.stage4.runner import _compact_replay_rows

    cutoff = pd.Timestamp("2025-11-28 15:00")
    consumer = pd.DataFrame({
        "row_id": ["r2", "r1", "r3"],
        "ticker": ["B", "A", "A"],
        "begin": pd.to_datetime(["2025-11-01", "2025-11-02", "2025-12-01"]),
        "observation_time": pd.to_datetime(["2025-11-01", "2025-11-02", "2025-12-01"]),
        "known_at": pd.to_datetime(["2025-11-02", "2025-11-03", "2025-12-02"]),
        "close": np.array([101., 100., 103.], dtype="float64"),
        "volume": np.array([2, 1, 3], dtype="int64"),
    })

    replay = _compact_replay_rows(consumer, ["close", "volume"])

    assert replay.row_id.tolist() == ["r2", "r1", "r3"]
    assert replay.observation_time.tolist() == consumer.observation_time.tolist()
    assert replay.known_at.tolist() == consumer.known_at.tolist()
    assert replay.close.dtype == consumer.close.dtype
    assert replay.volume.dtype == consumer.volume.dtype
    assert list(replay.columns) == [
        "row_id", "ticker", "begin", "observation_time", "known_at", "close", "volume"
    ]
    assert replay.observation_time.lt(cutoff).tolist() == [True, True, False]
