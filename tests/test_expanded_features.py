import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.data import feature_columns
from src.feature_bank import TENORS, MARKETS
from src.features import add_rl_features, add_stat_features, prepare_features
from src.pipeline import _prepare


def sample(n=180):
    rng = np.random.default_rng(9)
    t = np.arange(n)
    event = t//3
    time = pd.date_range("2022-12-28", periods=n, freq="h")
    rows = []
    for ticker in ("AAA","BBB"):
        r = rng.normal(0, .009, n)
        c = 100 * np.exp(r.cumsum())
        d = pd.DataFrame(dict(begin=time,ticker=ticker,return_1h=r,close=c,open=c,high=c+1,low=c-1,
                              volume=t+1.,value=(t+1)*c,natr_14=np.abs(r),rsi_14=100*r,
                              tod_volume_ratio=t+1.,peer_relative_lag_1h=r*.9,sber_pref_spread=r*.1,
                              bollinger_pct_b=r*2,observation_time=time + pd.Timedelta(hours=1)))
        for name in ("imoex","moexfn","peer_banks","rgbi","gold","cny"):
            d[name+"_return_1h"] = rng.normal(0,.01,n)
        for source in [*MARKETS,"zcyc"]:
            d[source+"_available_from"] = time[event*3]
        for j,col in enumerate(MARKETS.values()):
            d[col] = 50+j+np.cos(event+j)
        for years in TENORS:
            d[f"ofz_yield_{years}y"] = 6+years/10+np.sin(event+years)*.05
        rows.append(d)
    return pd.concat(rows,ignore_index=True)


def test_rl_simultaneous_transitions_permutation_neutral_and_missing():
    df = sample(10)
    df["return_1h"] = .001
    df.loc[df.index==1,"return_1h"] = .003
    df.loc[df.index==11,"return_1h"] = -.001
    df.loc[3,"return_1h"] = np.nan
    a = add_rl_features(df,cost_bps=0)
    b = add_rl_features(df.sample(frac=1, random_state=8),cost_bps=0)
    assert_frame_equal(a, b.sort_index())
    assert a.rl_policy.iloc[0] == 0
    assert a.rl_q_buy.iloc[1] == pytest.approx(.0001)
    assert a.rl_q_buy.iloc[11] == a.rl_q_buy.iloc[1]
    assert a.rl_visits.iloc[1] == 2
    assert add_rl_features(df).rl_policy.iloc[1] == 0
    with pytest.raises(ValueError):
        add_rl_features(df,cost_bps=-1)
    assert pd.isna(a.rl_value.iloc[3])
    assert a.rl_visits.iloc[4] == 6
    assert_frame_equal(a[a.begin < df.begin[5]],add_rl_features(df[df.begin < df.begin[5]],cost_bps=0))


def test_forecast_prefix_including_latest_candle_and_missing_values():
    d = sample(118).iloc[:118].copy()
    d.loc[82,"imoex_return_1h"] = np.nan
    d.loc[83,"return_1h"] = np.nan
    opts = dict(window=64,refit=40,diag_window=60,diag_every=20,season=5)
    a = add_stat_features(d, **opts)
    b = add_stat_features(d.iloc[:89], **opts)
    assert_frame_equal(b,a.iloc[:89],check_exact=False,atol=1e-10)
    assert pd.isna(a.sarimax_pred.iloc[82])
    assert np.isfinite(b[["arma_next","garch_vol_next","arima_next_logret","sarima_next_logret"]].iloc[-1]).all()
    assert b.arma_next.iloc[-1] == pytest.approx(a.arma_pred.iloc[89])
    changed = d.copy()
    changed.loc[89:,["return_1h","close","imoex_return_1h"]] = 9
    assert_frame_equal(b,add_stat_features(changed, **opts).iloc[:89],check_exact=False,atol=1e-10)


def test_constant_and_missing_forecasts_keep_schema():
    d = sample(42).iloc[:42].copy()
    d["return_1h"] = 0.
    d["close"] = 100.
    d["imoex_return_1h"] = np.nan
    a = add_stat_features(d,window=25,diag_window=22)
    assert a[["arma_pred","sarima_next_logret","adf_pvalue","hurst","beta_imoex"]].isna().all().all()


def test_curve_events_repetitions_and_taylor():
    d = sample()
    x, names = prepare_features(d,groups="ofz")
    assert len(names) == 375
    assert x.yc_y1_diff_1.iloc[:3].isna().all()
    assert x.yc_y1_diff_1.iloc[3] == pytest.approx(d.ofz_yield_1y.iloc[3]-d.ofz_yield_1y.iloc[0])
    assert x.yc_y1_diff_1.iloc[3] == x.yc_y1_diff_1.iloc[5]
    assert x.yc_y1_diff_1.iloc[3] == x.yc_y1_diff_1.iloc[183]
    np.testing.assert_allclose(x.yc_discount_10y_taylor4,x.yc_discount_10y_exact,atol=1e-5,rtol=1e-6)
    d.loc[0,"zcyc_available_from"] += pd.Timedelta(hours=2)
    with pytest.raises(ValueError,match="premature"):
        prepare_features(d,groups="ofz")


def test_expanded_causal_order_and_catalog():
    d = sample()
    d["target_dir_1d"] = 1
    src = d.sample(frac=1,random_state=42)
    info = {}
    x,names = prepare_features(src,groups="expanded",catalog=info)
    assert list(info)==names and len(names)==len(set(names))
    assert set(names).issubset(feature_columns(x))
    assert not np.isinf(x[names].to_numpy()).any()
    d["target_dir_1d"] = 0
    prefix, cols = prepare_features(d[d.begin < d.begin[144]],groups="expanded")
    assert names==cols
    assert_frame_equal(prefix[names],x.loc[x.begin < d.begin[144],names].reset_index(drop=True),
                       check_exact=False,rtol=1e-5,atol=1e-7)


def test_expanded_output_start_preserves_historical_lags_and_interactions():
    history = sample()
    cutoff = history.observation_time.iloc[120]
    full, full_names = prepare_features(history, groups="expanded")
    cropped, names = prepare_features(history, groups="expanded", output_start=cutoff)

    assert names == full_names
    assert_frame_equal(cropped, full.loc[full.observation_time.ge(cutoff)].reset_index(drop=True),
                       check_exact=True)
    first = cropped.iloc[0]
    assert first.observation_time == cutoff
    assert first.quote_close_lag_1h == np.float32(history.close.iloc[119])


def test_pipeline_combines_groups_without_leaking_into_base(tmp_path):
    d = sample(240)
    p = tmp_path/"data.parquet"
    d.to_parquet(p)
    cfg = dict(horizons=["1d"],start="2023-01-01",end="2023-01-05",split="val",mode="frozen",
               anomaly_methods=["keep"],feature_sets=["base+eda","base+rl+ofz"])
    _,_,manifest = _prepare(cfg,p,with_eda=True,allow_test=False)
    assert "rl_policy" in manifest["feature_groups"]["rl"]
    assert "yc_level" in manifest["feature_groups"]["ofz"]
    assert "yc_level" not in manifest["eda_features"] + manifest["base_features"]
    cfg["feature_sets"]=["base+typo"]
    with pytest.raises(ValueError,match="Unknown feature"):
        _prepare(cfg,p,with_eda=False,allow_test=False)


def test_one_candle_after_refit_has_forecast():
    d = sample(65).iloc[:65]
    result = add_stat_features(d, window=64)
    assert np.isfinite(result.iloc[-1][["arma_next", "sarimax_pred", "sarima_next_logret"]].to_numpy(float)).all()


def test_missing_macro_prefix_not_filled_from_later_events():
    d = sample(80)
    mask = d.begin < d.begin.iloc[12]
    d.loc[mask, ["zcyc_available_from", "gold_available_from"]] = pd.NaT
    d.loc[mask, ["gold_close", *[f"ofz_yield_{n}y" for n in TENORS]]] = np.nan
    x, keys = prepare_features(d, groups="ofz+macro")
    first, prev = prepare_features(d[mask], groups="ofz+macro")
    assert keys == prev
    assert first.filter(regex="^(yc_|mx_gold_)").isna().all().all()
    assert_frame_equal(x.loc[mask, keys].reset_index(drop=True),first[keys])
    d.loc[13,"ofz_yield_2y"] += .1
    with pytest.raises(ValueError,match="Conflicting"):
        prepare_features(d, groups="ofz")


def test_no_gap_transition_and_irregular_observation_rejected():
    d = sample(15).iloc[[0,2,3]].copy()
    d["return_1h"] = .001
    result = add_rl_features(d)
    assert result.rl_visits.tolist() == [0.,0.,1.]
    d.iloc[1,d.columns.get_loc("observation_time")] += pd.Timedelta(hours=1)
    with pytest.raises(ValueError,match="completed hourly"):
        prepare_features(d,groups="rl")


def test_quotes_use_exact_clock_lags_and_mask_missing_or_invalid_candles():
    d = sample(11)
    hole = d.begin.iloc[7]
    d = d[~(d.ticker.eq("AAA") & d.begin.eq(hole))].copy()
    d["ohlc_is_valid"] = True
    d.loc[(d.ticker == "AAA") & (d.begin == hole - pd.Timedelta(hours=2)), "ohlc_is_valid"] = False
    original = d.set_index(["ticker", "begin"])
    x, keys = prepare_features(d.sample(frac=1, random_state=12), groups="quotes")
    row = x.set_index(["ticker", "begin"]).loc["AAA", hole + pd.Timedelta(hours=1)]
    assert row.quote_missing_lag_1h == 1 and pd.isna(row.quote_close_lag_1h)
    assert row.quote_missing_lag_3h == 1 and pd.isna(row.quote_open_lag_3h)
    past = original.loc["AAA", hole - pd.Timedelta(hours=1)]
    assert row.quote_high_lag_2h == pytest.approx(past.high)
    assert row.quote_return_2h == pytest.approx(row.close / past.close - 1)
    assert "quote_return_1h" not in keys
    early, _ = prepare_features(d[d.begin <= hole], groups="quotes")
    assert_frame_equal(x.loc[x.begin <= hole, keys].reset_index(drop=True), early[keys])
