"""No-fit protocol tests: a warm-up/drop/maturity regression changes literal IDs."""
import importlib.util
import numpy as np
import pandas as pd
import pytest


def study():
    assert importlib.util.find_spec('src.study') is not None, 'study protocol is not implemented'
    from src import study as module
    return module


def labeled():
    rows = []
    for ticker, dates in [('A', ['2023-01-02', '2023-01-03', '2023-01-04', '2023-01-05']),
                          ('B', ['2023-01-04', '2023-01-05'])]:
        for i, date in enumerate(dates):
            t = pd.Timestamp(date)
            rows.append(dict(ticker=ticker, begin=t, observation_time=t + pd.Timedelta(hours=1),
                             close=100., target_price_1d=101., target_dir_1d=i % 2,
                             target_status_1d='OK', target_known_at_1d=t + pd.Timedelta(days=1)))
    return pd.DataFrame(rows)


def test_same_cohort_for_missing_graph_history():
    m = study()
    cohort, excluded = m.lock_cohort(labeled(), '1d', '2023-01-01', '2025-01-01', graph_warmup=2, stat_warmup=0)
    assert list(zip(cohort.ticker, cohort.begin.dt.day)) == [('A', 4), ('A', 5)]
    assert excluded == {'partition_rows': 6, 'invalid_or_unmatured': 0, 'graph_warmup': 4, 'stat_warmup': 0, 'common_rows': 2}
    with pytest.raises(ValueError, match='cohort'):
        m.prediction_table(cohort, np.array([.7]), 'case')


def test_graph_warmup_does_not_borrow_train_context():
    m = study()
    frame = labeled()
    earlier = frame.iloc[:3].copy()
    earlier['begin'] -= pd.Timedelta(days=10)
    earlier['observation_time'] -= pd.Timedelta(days=10)
    earlier['target_known_at_1d'] -= pd.Timedelta(days=10)
    cohort, _ = m.lock_cohort(pd.concat([earlier, frame], ignore_index=True), '1d', '2023-01-01', '2025-01-01', graph_warmup=2, stat_warmup=0)
    assert list(cohort.begin.dt.day) == [4, 5]


def test_week_crosscut_labels_never_fit():
    m = study()
    f = labeled().rename(columns=lambda c: c.replace('_1d', '_1w'))
    f.loc[0, 'observation_time'] = pd.Timestamp('2022-12-29')
    f.loc[0, 'target_known_at_1w'] = pd.Timestamp('2023-01-09')
    f.loc[1, 'observation_time'] = pd.Timestamp('2022-12-28')
    f.loc[1, 'target_known_at_1w'] = pd.Timestamp('2023-01-01')
    got = m.mature_train(f, '1w', '2023-01-01')
    assert got.index.tolist() == [1]


def test_prediction_table_rejects_nonfinite_and_preserves_ids():
    m = study()
    cohort, _ = m.lock_cohort(labeled(), '1d', '2023-01-01', '2025-01-01', graph_warmup=2, stat_warmup=0)
    table = m.prediction_table(cohort, np.array([.2, .8]), 'real-case')
    assert table.row_id.tolist() == cohort.row_id.tolist()
    assert table.p_up.tolist() == [.2, .8]
    with pytest.raises(ValueError, match='probabilit'):
        m.prediction_table(cohort, np.array([np.nan, .8]), 'bad')


def test_replay_uses_one_prediction_artifact(tmp_path):
    m = study()
    from src.study_report import evaluate_predictions
    cohort, _ = m.lock_cohort(labeled(), '1d', '2023-01-01', '2025-01-01', graph_warmup=2, stat_warmup=0)
    # Mature labels on days4/5 are 0/1, so these independent probabilities are perfect-ranking.
    table = m.prediction_table(cohort, np.array([.2, .8]), 'no-model-files')
    path = tmp_path / 'predictions.csv'
    table.to_csv(path, index=False)
    result = evaluate_predictions(path, [{}])
    assert result['rows'] == 2
    assert result['metrics']['roc_auc'] == 1.
    assert result['metrics']['average_precision'] == 1.
    assert result['metrics']['brier'] == pytest.approx(.04)
    assert result['prediction_sha256'] == m.sha256(path)


def test_fit_guard_rejects_local_before_model_import():
    m = study()
    with pytest.raises(RuntimeError, match='remote'):
        m.require_remote({})
