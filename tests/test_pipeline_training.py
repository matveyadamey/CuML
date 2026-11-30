import json

import pandas as pd
import pytest

from src.pipeline import run


def test_experiment_persists_real_comparison_without_overwriting(tmp_path):
    rows = []
    for i, day in enumerate(pd.bdate_range('2022-11-01', '2023-02-01')):
        for hour in [10, 11, 12]:
            price = 100 + (i % 4) * 2 + hour * .01
            rows.append(dict(ticker='SBER', begin=day + pd.Timedelta(hours=hour),
                observation_time=day + pd.Timedelta(hours=hour + 1),
                open=price, high=price + 1, low=price - 1, close=price,
                volume=100 + i, return_1h=.001 * (i % 4 - 1)))
    source = tmp_path / 'input.parquet'
    pd.DataFrame(rows).to_parquet(source)
    config = dict(horizons=['1d'], start='2023-01-01', end='2023-01-20', split='val', mode='frozen',
                  feature_sets=['base', 'base+eda'], anomaly_methods=['keep'], train_window_months=None,
                  model_params={'iterations': 3, 'depth': 2, 'thread_count': 1}, trading_policy={})
    output = run(config, source, tmp_path / 'result', runs_dir=tmp_path / 'runs')
    rows = json.loads((output / 'comparison.json').read_text())
    assert {(r['model'], r['features']) for r in rows} == {('catboost', 'base'), ('catboost', 'base+eda'), ('baseline_up', 'constant'), ('baseline_prior', 'constant')}
    assert len({r['n_signals'] for r in rows}) == 1
    assert all(r['n_signals'] > 0 and 0 <= r['brier'] <= 1 for r in rows)
    assert (output / 'catboost_1d_base_keep' / 'final.cbm').is_file()
    assert json.loads((output / 'manifest.json').read_text())['training_performed'] is True
    with pytest.raises(FileExistsError):
        run(config, source, output, runs_dir=tmp_path / 'runs')
