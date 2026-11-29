import json

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostClassifier
from pandas.testing import assert_frame_equal

from src.online import OnlineModel, sigmoid
from src.pretrain import pretrain


@pytest.fixture
def training_frame():
    n = 48
    return pd.DataFrame({
        "ticker": np.where(np.arange(n) % 2, "AAA", "BBB"),
        "begin": pd.date_range("2022-01-01", periods=n, freq="h"),
        "signal": np.linspace(-2, 2, n),
        "volume": np.arange(n, dtype=float) % 7,
        "target_dir_1d": (np.arange(n) % 3 == 0).astype(int),
    })


@pytest.fixture
def model_path(tmp_path, training_frame):
    return pretrain(training_frame, "1d", {"iterations": 7, "depth": 2}, tmp_path,
                    features=["volume", "signal"])


def update_frame(training_frame, days=4):
    frame = training_frame.copy(deep=True)
    frame["begin"] += pd.Timedelta(days=days)
    frame["target_dir_1d"] = 1 - frame["target_dir_1d"]
    return frame


def test_pretrain_saves_reloadable_schema_without_mutating_input(tmp_path, training_frame):
    frame = training_frame.copy(deep=True)
    frame.loc[0, "signal"] = np.inf
    frame.loc[1, "volume"] = np.nan
    before = frame.copy(deep=True)
    path = pretrain(frame, "1d", {"iterations": 7, "depth": 2}, tmp_path,
                    features=["volume", "signal"])
    assert path.name == "catboost_1d.cbm"
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["features"] == ["volume", "signal"]
    assert meta["format_version"] == 1
    assert meta["model_type"] == "CatBoostClassifier"
    assert meta["n_rows"] == 48
    fitted = CatBoostClassifier()
    fitted.load_model(str(path), format="cbm")
    clean = frame[["volume", "signal"]].replace([np.inf, -np.inf], np.nan)
    expected = fitted.predict_proba(clean)[:, 1]
    online = OnlineModel(path)
    actual = online.predict_proba(frame[["signal", "target_dir_1d", "volume"]])
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)
    assert np.isfinite(actual).all()
    assert_frame_equal(frame, before)
    saved = online.save(tmp_path / "reloaded.cbm")
    np.testing.assert_array_equal(OnlineModel(saved).predict_proba(frame), actual)


def test_predict_checks_selected_columns_only_and_handles_empty(model_path, training_frame):
    model = OnlineModel(model_path)
    expected = model.predict_proba(training_frame)
    frame = training_frame[["signal", "volume"]].copy()
    frame["unselected"] = "not a numeric feature"
    np.testing.assert_array_equal(model.predict_proba(frame), expected)
    with pytest.raises(ValueError, match="signal"):
        model.predict_proba(frame.drop(columns="signal"))
    assert model.predict_proba(pd.DataFrame()).shape == (0,)


def test_implicit_numeric_features_exclude_targets_and_service_fields(tmp_path, training_frame):
    frame = training_frame.copy()
    frame["target_price_1d"] = np.arange(len(frame), dtype=float) + 100
    frame["year"] = 2022
    path = pretrain(frame, "1d", {"iterations": 3, "depth": 2}, tmp_path)
    model = OnlineModel(path)
    assert model.features == ["signal", "volume"]
    assert np.isfinite(model.predict_proba(frame[["volume", "signal"]])).all()


def test_pretrain_reports_missing_selected_feature(tmp_path, training_frame):
    with pytest.raises(ValueError, match="missing_signal"):
        pretrain(training_frame, "1d", {"iterations": 2}, tmp_path,
                 features=["missing_signal"])


@pytest.mark.parametrize("features", [["target_dir_1d"], ["begin"], ["ticker"], []])
def test_explicit_feature_schema_rejects_leakage_and_empty(features, tmp_path, training_frame):
    with pytest.raises(ValueError):
        pretrain(training_frame, "1d", {"iterations": 2}, tmp_path, features=features)


@pytest.mark.parametrize("kind", ["empty", "one_class", "missing_labels", "nonfinite"])
def test_pretrain_rejects_degenerate_fit(kind, tmp_path, training_frame):
    frame = training_frame.copy()
    if kind == "empty":
        frame = frame.iloc[:0]
    elif kind == "one_class":
        frame["target_dir_1d"] = 1
    elif kind == "missing_labels":
        frame["target_dir_1d"] = np.nan
    else:
        frame[["signal", "volume"]] = np.inf
    with pytest.raises(ValueError):
        pretrain(frame, "1d", {"iterations": 2}, tmp_path,
                 features=["signal", "volume"])
    assert not list(tmp_path.glob("*.cbm"))


def test_append_adds_exact_trees_and_restores_pending_buffer(model_path, training_frame, tmp_path):
    model = OnlineModel(model_path, mode="append", n_trees=3, min_rows=20,
                        fit_every=pd.Timedelta(days=1), update_params={"depth": 2})
    frame = update_frame(training_frame)
    before = frame.copy(deep=True)
    model.update(frame.iloc[:10])
    saved = model.save(tmp_path / "pending.cbm")
    restored = OnlineModel(saved)
    assert restored.mode == "append"
    assert restored.n_trees == 3
    assert restored.min_rows == 20
    assert restored.last_fit == model.last_fit
    assert_frame_equal(restored.buffer, model.buffer)
    initial = model.booster.tree_count_
    for candidate in (model, restored):
        candidate.update(frame)
        assert candidate.booster.tree_count_ == initial + 3
        assert candidate.n_trees_added == 3
        assert candidate.n_updates == 1
        assert len(candidate.buffer) == len(frame)
        assert candidate.update_params["task_type"] == "CPU"
    np.testing.assert_array_equal(model.predict_proba(frame), restored.predict_proba(frame))
    assert_frame_equal(frame, before)
    saved = restored.save(tmp_path / "appended.cbm")
    reloaded = OnlineModel(saved)
    assert reloaded.n_updates == 1
    assert reloaded.n_trees_added == 3
    np.testing.assert_array_equal(reloaded.predict_proba(frame), model.predict_proba(frame))


def test_recalibration_reload_continues_equivalently(model_path, training_frame, tmp_path):
    model = OnlineModel(model_path, calib_l2=2.5, min_rows=10,
                        buffer_window=pd.Timedelta(days=10), fit_every=pd.Timedelta(days=2))
    first = update_frame(training_frame)
    model.update(first)
    assert model.n_updates == 1
    assert not np.allclose([model.a, model.b], [1, 0])
    restored = OnlineModel(model.save(tmp_path / "calibrated.cbm"))
    assert restored.calib_l2 == 2.5
    assert restored.buffer_window == pd.Timedelta(days=10)
    assert restored.fit_every == pd.Timedelta(days=2)
    assert restored.last_fit == model.last_fit
    np.testing.assert_array_equal(restored.predict_proba(first), model.predict_proba(first))
    next_batch = update_frame(training_frame, days=7)
    for candidate in (model, restored):
        candidate.update(next_batch)
        assert candidate.n_updates == 2
    np.testing.assert_array_equal(restored.predict_proba(next_batch), model.predict_proba(next_batch))
    np.testing.assert_array_equal([restored.a, restored.b], [model.a, model.b])


def test_update_deduplicates_and_preserves_window_fit_interval(model_path, training_frame):
    model = OnlineModel(model_path, min_rows=5, fit_every=pd.Timedelta(days=2),
                        buffer_window=pd.Timedelta(days=3))
    first = update_frame(training_frame, days=1).iloc[:10]
    model.update(first)
    model.update(first)
    assert len(model.buffer) == 10
    assert model.n_updates == 0
    second = update_frame(training_frame, days=5)
    model.update(second)
    assert len(model.buffer) == len(second)
    assert model.n_updates == 1
    assert model.buffer["begin"].min() == second["begin"].min()
    model.update(second)
    assert model.n_updates == 1


def test_single_class_update_does_not_fit(model_path, training_frame):
    model = OnlineModel(model_path, mode="append", min_rows=2,
                        fit_every=pd.Timedelta(days=1))
    frame = update_frame(training_frame)
    frame["target_dir_1d"] = 1
    initial = model.booster.tree_count_
    model.update(frame)
    assert model.n_updates == 0
    assert model.booster.tree_count_ == initial


@pytest.mark.parametrize("options", [
    {"mode": "refit"}, {"min_rows": 0}, {"n_trees": 0},
    {"buffer_window": pd.Timedelta(0)}, {"fit_every": pd.Timedelta(days=-1)},
    {"calib_l2": 0},
])
def test_invalid_online_settings_rejected(model_path, options):
    with pytest.raises(ValueError):
        OnlineModel(model_path, **options)


def test_balancing_assigns_equal_mass_to_each_ticker_day():
    frame = pd.DataFrame({
        "ticker": ["A", "A", "B", "A"],
        "begin": pd.to_datetime(["2024-01-01 10:00", "2024-01-01 11:00",
                                 "2024-01-01 10:00", "2024-01-02 10:00"]),
    })
    np.testing.assert_allclose(OnlineModel.weights(frame), [2 / 3, 2 / 3, 4 / 3, 4 / 3])


def test_sigmoid_is_stable_at_extreme_logits():
    with np.errstate(over="raise", invalid="raise"):
        actual = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    np.testing.assert_array_equal(actual, [0.0, 0.5, 1.0])
