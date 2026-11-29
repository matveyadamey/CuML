import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .ensemble import DyadicEnsemble, PrequentialStacker
from .metrics import ProfitMetric, TradingPolicy
from .scheduler import Scheduler
from .validation import Horizon, Validation


def fit_member(context):
    """Fit an illustrative classifier using only the selected matured data window."""
    return LogisticRegression(max_iter=200, random_state=42).fit(context.X, context.y, sample_weight=context.weights)


def predict_member(model, context):
    """Return probability of class one from the illustrative classifier."""
    return model.predict_proba(context.X)[:, list(model.classes_).index(1)]


def fit_meta(X, y):
    """Fit a logistic meta-learner on matured historical member forecasts."""
    return LogisticRegression(max_iter=200, random_state=42).fit(X, y)


def predict_meta(model, X):
    """Return the meta-learner probability of positive movement."""
    return model.predict_proba(X)[:, list(model.classes_).index(1)]


def synthetic_data():
    """Generate deterministic artificial bars with alternating noisy returns."""
    rng = np.random.default_rng(42)
    rows = []
    for ticker in ('SYN_A', 'SYN_B'):
        price, previous = 100.0, 0.0
        for time in pd.date_range('2025-01-01', periods=24*100, freq='h', tz='UTC'):
            ret = 0.3*previous+rng.normal(0, 0.003)
            price *= 1+ret
            rows.append((time, ticker, price, ret))
            previous = ret
    return pd.DataFrame(rows, columns=['timestamp', 'ticker', 'price', 'lag_return'])


def main():
    """Run a two-ticker, ten-bar ensemble demonstration and export a checkpoint."""
    df = synthetic_data()
    split = pd.Timestamp('2025-03-01', tz='UTC')
    ensemble = DyadicEnsemble(fit_member, predict_member, max_weeks=8)
    stacker = PrequentialStacker(ensemble, fit_meta, predict_meta)
    runner = Validation(stacker.hooks(), ['lag_return'],
                        scheduler=Scheduler(train_window_months=3, update_interval='7d'),
                        metric=ProfitMetric(TradingPolicy(threshold=0.5, max_notional=10000)),
                        horizon=Horizon(bars=10), signal_every_bars=10,
                        include_forecast_history=True)
    runner.bootstrap(df[df.timestamp < split])
    runner.run(df[df.timestamp >= split])
    runner.export('demo_output')
    runner.save('demo_output/checkpoint.pkl')
    print(runner.report())
    print('Member windows:', sorted(runner.model.members))
    print('Meta fitted:', runner.model.meta_fitted_at)


if __name__ == '__main__':
    main()
