import importlib.util
import unittest

import numpy as np
import pandas as pd

from .scheduler import Scheduler
from .validation import ModelHooks, Validation


def sample_data():
    """Generate enough alternating observations to fit a small binary booster."""
    rng = np.random.default_rng(7)
    changes = rng.normal(0, 0.3, 64)
    return pd.DataFrame(dict(timestamp=pd.date_range('2025-01-01', periods=64, freq='h'),
                             ticker='SYN', price=100+np.cumsum(changes), feature=changes))


class BoostingIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('catboost'), 'Optional CatBoost dependency not installed')
    def test_catboost_continuation(self):
        from catboost import CatBoostClassifier

        def fit(X, y, w):
            """Fit a minimal CatBoost model."""
            model = CatBoostClassifier(iterations=3, depth=2, verbose=False,
                                       thread_count=1, allow_writing_files=False, random_seed=7)
            return model.fit(X, y, sample_weight=w)

        def update(model, X, y, w):
            """Append two trees to the prior model through init_model."""
            candidate = CatBoostClassifier(iterations=2, depth=2, verbose=False,
                                           thread_count=1, allow_writing_files=False, random_seed=7)
            return candidate.fit(X, y, sample_weight=w, init_model=model)

        def predict(model, X):
            """Return the positive-class probability."""
            return model.predict_proba(X)[:, 1]

        df = sample_data()
        runner = Validation(ModelHooks(fit, predict, update), ['feature'],
                            scheduler=Scheduler(update_interval='2h')).bootstrap(df.iloc[:60])
        runner.run(df.iloc[60:])
        self.assertEqual(runner.model.tree_count_, 7)
        self.assertEqual(runner.revision, 2)
        self.assertEqual(runner.report()['overall']['n_signals'], 3)

    @unittest.skipUnless(importlib.util.find_spec('lightgbm'), 'Optional LightGBM dependency not installed')
    def test_lightgbm_continuation(self):
        import lightgbm as lgb

        params = dict(objective='binary', verbosity=-1, num_threads=1,
                      min_data_in_leaf=2, num_leaves=4, seed=7)

        def fit(X, y, w):
            """Fit a minimal LightGBM booster."""
            return lgb.train(params, lgb.Dataset(X, label=y, weight=w), num_boost_round=3)

        def update(model, X, y, w):
            """Append two boosting rounds with the previous booster as initialization."""
            return lgb.train(params, lgb.Dataset(X, label=y, weight=w), num_boost_round=2, init_model=model)

        def predict(model, X):
            """Return probabilities from the binary booster."""
            return model.predict(X, num_threads=1)

        df = sample_data()
        runner = Validation(ModelHooks(fit, predict, update), ['feature'],
                            scheduler=Scheduler(update_interval='2h')).bootstrap(df.iloc[:60])
        runner.run(df.iloc[60:])
        self.assertEqual(runner.model.num_trees(), 7)
        self.assertEqual(runner.revision, 2)
        self.assertEqual(runner.report()['overall']['n_signals'], 3)


if __name__ == '__main__':
    unittest.main()
