import pandas as pd

from src.pipeline import _prepare


def source(tmp_path, extra=()):
    points = [('2022-12-26 18:00',100), ('2022-12-27 18:00',110), ('2022-12-28 18:00',90),
              ('2023-01-09 18:00',100), ('2023-01-10 22:00',90), ('2023-01-10 23:00',110),
              ('2023-01-12 18:00',100), *extra]
    rows = [dict(ticker='SBER', begin=pd.Timestamp(t), observation_time=pd.Timestamp(t)+pd.Timedelta(hours=1),
                 close=p, open=p, high=p+1, low=p-1, volume=100, return_1h=0.) for t,p in points]
    path=tmp_path/'input.parquet'
    pd.DataFrame(rows).to_parquet(path)
    return path


def config(start='2023-01-09',end='2023-01-11'):
    return dict(horizons=['1d'],start=start,end=end,split='val',mode='frozen',
                feature_sets=['base'],anomaly_methods=['keep'],train_window_months=None)


def test_quote_observed_exactly_at_end_is_retained_for_mature_outcome(tmp_path):
    frame,_,_ = _prepare(config(),source(tmp_path),with_eda=False,allow_test=False)
    row = frame.loc[frame.begin.eq(pd.Timestamp('2023-01-09 18:00'))].iloc[0]
    assert row.target_price_1d == 110
    assert row.target_dir_1d == 1


def test_reporting_subperiod_does_not_expand_frozen_training_split(tmp_path):
    extra=[('2023-06-01 18:00',100),('2023-06-02 18:00',110),('2023-06-05 18:00',90),
           ('2024-01-09 18:00',100),('2024-01-10 23:00',110),('2024-01-12 18:00',100)]
    _,_,manifest = _prepare(config('2024-01-09','2024-01-11'),source(tmp_path,extra),with_eda=False,allow_test=False)
    assert manifest['counts']['1d']['initial_train_rows'] == 2
