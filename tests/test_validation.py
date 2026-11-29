from functools import partial

import numpy as np
import pandas as pd
import pytest

from src.labels import build_labels
from src.online import OnlineModel
from src.pretrain import pretrain
from src.scheduler import Scheduler
from src.validation import validate

pytestmark = pytest.mark.training


def candles():
    rows = []
    for ticker in ['AAA', 'BBB']:
        for i, day in enumerate(pd.bdate_range('2022-11-01', periods=80)):
            for hour in [9, 10, 11]:
                price = 100 + np.sin(i * .7) * 5 + (hour - 10) * .1
                rows.append({'ticker': ticker, 'begin': day + pd.Timedelta(hours=hour), 'close': price,
                             'signal': np.cos(i * .7), 'open': price, 'high': price + 1,
                             'low': price - 1, 'volume': 100 + i, 'return_1h': .001 * np.sin(i)})
    return pd.DataFrame(rows)


def test_closed_observation_boundaries_purge_and_native_final_reload(tmp_path):
    data = build_labels(candles())
    start, end = pd.Timestamp('2023-01-02 10:00'), pd.Timestamp('2023-01-06 11:00')

    def fit(frame, horizon, params):
        assert frame[f'target_known_at_{horizon}'].max() <= start
        return pretrain(frame, horizon, params, tmp_path / 'initial', features=['close', 'signal'])

    class CausalModel(OnlineModel):
        def predict_proba(self, frame):
            assert not any(column.startswith('target_') for column in frame)
            return super().predict_proba(frame)

    predictions, _ = validate(data, start, end, '1d',
        scheduler=Scheduler(retrain_every=None, update_every=None, pretrain_window=None),
        pretrain_fn=fit, model_cls=CausalModel,
        params={'iterations': 3, 'depth': 2, 'thread_count': 1}, final_model_path=tmp_path / 'final.cbm')
    expected = data.loc[data.observation_time.ge(start) & data.observation_time.lt(end)]
    assert set(zip(predictions.ticker, predictions.begin)) == set(zip(expected.ticker, expected.begin))
    assert predictions.observation_time.min() == start
    assert (predictions.loc[predictions.eligible, 'target_known_at'] <= end).all()
    assert (~predictions.eligible).any()
    loaded = OnlineModel(tmp_path / 'final.cbm')
    merged = predictions[['ticker', 'begin', 'p_up']].merge(expected, on=['ticker', 'begin'])
    np.testing.assert_allclose(loaded.predict_proba(merged), merged.p_up, rtol=0, atol=1e-14)
