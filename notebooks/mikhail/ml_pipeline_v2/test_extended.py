import ast
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from .ensemble import DyadicEnsemble, PrequentialStacker
from .metrics import ProfitMetric, TradingPolicy
from .scheduler import Action, Scheduler
from .validation import DataSchema, Horizon, ModelHooks, Validation, NO_CHANGE


def bars(prices, start='2025-01-01', freq='h', ticker='A'):
    """Build deterministic bars with a unique causal feature per observation."""
    return pd.DataFrame(dict(timestamp=pd.date_range(start, periods=len(prices), freq=freq),
                             ticker=ticker, price=prices, feature=np.arange(len(prices))))


def fit_constant(X, y, w):
    """Return a mutable test model for transactional-update checks."""
    return {'probability': 0.8}


def predict_constant(model, X):
    """Return the same probability for each input row."""
    return np.repeat(model['probability'], len(X))


class ExtendedTests(unittest.TestCase):
    def runner(self, **kwargs):
        """Construct an isolated runner with configurable extensions."""
        hooks = kwargs.pop('hooks', ModelHooks(fit_constant, predict_constant))
        return Validation(hooks, ['feature'], **kwargs)

    def test_horizon_multiple_pending(self):
        df = bars([100, 101, 99, 102, 98, 103, 97, 104, 96, 105])
        runner = self.runner(horizon=Horizon(bars=2)).bootstrap(df.iloc[:6])
        runner.run(df.iloc[6:])
        records = runner.metric.frame()
        self.assertEqual(len(records), 2)
        self.assertEqual(runner.report()['pending_forecasts'], 2)
        self.assertEqual(records.exit_price.tolist(), [96.0, 105.0])
        self.assertTrue(((records.exit_time-records.entry_time) == pd.Timedelta('2h')).all())

    def test_elapsed_expiration(self):
        df = bars([100, 101, 99, 102, 98, 103, 97])
        runner = self.runner(horizon=Horizon(bars=None, elapsed='1h', max_delay='0s')).bootstrap(df.iloc[:5])
        runner.inference(df.iloc[5:6])
        late = df.iloc[6:7].copy()
        late['timestamp'] += pd.Timedelta('1h')
        runner.inference(late)
        self.assertEqual(runner.report()['expired_forecasts'], 1)
        self.assertEqual(runner.report()['overall']['n_signals'], 0)

    def test_elapsed_first_available(self):
        df = bars([100, 101, 99, 102, 98, 103, 97])
        runner = self.runner(horizon=Horizon(bars=None, elapsed='1h')).bootstrap(df.iloc[:5])
        runner.inference(df.iloc[5:6])
        late = df.iloc[6:7].copy()
        late['timestamp'] += pd.Timedelta('1h')
        runner.inference(late)
        self.assertEqual(runner.metric.records[0]['exit_price'], 97)

    def test_failed_update_is_retryable(self):
        failing = [True]
        def update(model, X, y, w):
            """Mutate the candidate, then fail on demand."""
            model['probability'] = 0.7
            if failing[0]:
                raise RuntimeError('deliberate failure')
            return model
        df = bars([100, 101, 99, 102, 98])
        runner = self.runner(hooks=ModelHooks(fit_constant, predict_constant, update)).bootstrap(df.iloc[:3])
        runner.inference(df.iloc[3:4], adapt=False)
        last = runner.last_time
        with self.assertRaises(RuntimeError):
            runner.inference(df.iloc[4:])
        self.assertEqual(runner.last_time, last)
        self.assertEqual(runner.model['probability'], 0.8)
        self.assertEqual(runner.report()['overall']['n_signals'], 0)
        self.assertEqual(runner.revision, 0)
        failing[0] = False
        runner.inference(df.iloc[4:])
        self.assertEqual(runner.revision, 1)
        self.assertEqual(runner.report()['overall']['n_signals'], 1)
        self.assertEqual(runner.metric.records[0]['revision'], 0)

    def test_invalid_prediction_retry(self):
        fail = [True]
        def predict(model, X):
            """Emit an invalid probability until the test enables recovery."""
            return np.repeat(np.nan if fail[0] else 0.8, len(X))
        df = bars([100, 101, 99, 102])
        runner = self.runner(hooks=ModelHooks(fit_constant, predict)).bootstrap(df.iloc[:3])
        with self.assertRaises(ValueError):
            runner.inference(df.iloc[3:])
        self.assertEqual(runner.report()['pending_forecasts'], 0)
        fail[0] = False
        self.assertEqual(len(runner.inference(df.iloc[3:])), 1)

    def test_bootstrap_retry(self):
        runner = self.runner()
        with self.assertRaises(ValueError):
            runner.bootstrap(bars([100, 101, 102]))
        self.assertIsNone(runner.last_time)
        runner.bootstrap(bars([100, 101, 99]))
        self.assertEqual(runner.generation, 1)

    def test_checkpoint_equivalence(self):
        df = bars([100, 101, 99, 102, 98, 103, 97, 104, 96, 105])
        runner = self.runner(horizon=Horizon(bars=2), run_id='checkpoint').bootstrap(df.iloc[:6])
        runner.run(df.iloc[6:8])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'checkpoint.pkl'
            runner.save(path)
            restored = Validation.load(path)
            runner.run(df.iloc[8:])
            restored.run(df.iloc[8:])
            self.assertEqual(runner.report(), restored.report())
            pd.testing.assert_frame_equal(runner.metric.frame(), restored.metric.frame())

    def test_schema_timezone_and_category(self):
        df = bars([100, 101, 99, 102]).rename(columns={'timestamp':'time','ticker':'symbol','price':'close'})
        df['feature'] = 'category'
        runner = self.runner(schema=DataSchema('time', 'symbol', 'close', 'Europe/Moscow')).bootstrap(df.iloc[:3])
        pred = runner.inference(df.iloc[3:])
        self.assertEqual(pred.entry_time.iloc[0], pd.Timestamp('2025-01-01 00:00Z'))

    def test_custom_weights_and_regression_target(self):
        seen = []
        def target(entry, exit_row):
            """Use continuous realized return instead of direction."""
            return exit_row['price']/entry['price']-1
        def weight(history, now, action):
            """Return deterministic non-uniform weights."""
            return np.arange(1, len(history)+1)
        def fit(context):
            """Capture the time-aware training input."""
            seen.append(context)
            return 0.8
        def predict(model, context):
            """Return named fields including a secondary numerical forecast."""
            return {'p_up': np.repeat(model, len(context.X)), 'return_pred': np.repeat(0.02, len(context.X))}
        df = bars([100, 101, 99, 102])
        runner = self.runner(hooks=ModelHooks(fit, predict, contextual=True), target_fn=target,
                             weight_fn=weight, min_classes=None).bootstrap(df.iloc[:3])
        self.assertAlmostEqual(seen[0].y.iloc[0], 0.01)
        self.assertEqual(seen[0].weights.tolist(), [1,2])
        self.assertIn('return_pred', runner.inference(df.iloc[3:]).columns)

    def test_meta_history_only_matured(self):
        contexts = []
        def fit(ctx):
            """Save each training context for temporal assertions."""
            contexts.append(ctx)
            return 0.8
        def update(model, ctx):
            """Save online context including past settled predictions."""
            contexts.append(ctx)
            return model
        def predict(model, ctx):
            """Expose member outputs for subsequent stacking."""
            return {'p_up': np.repeat(model, len(ctx.X)), 'p_up_1w': np.repeat(model, len(ctx.X))}
        df = bars([100, 101, 99, 102, 98, 103])
        runner = self.runner(hooks=ModelHooks(fit, predict, update, contextual=True), include_forecast_history=True).bootstrap(df.iloc[:3])
        runner.run(df.iloc[3:])
        self.assertTrue(contexts[0].forecast_history.empty)
        self.assertEqual(len(contexts[-1].forecast_history), 2)
        self.assertTrue((contexts[-1].forecast_history.exit_time <= contexts[-1].now).all())
        self.assertTrue((contexts[-1].forecast_history.entry_time < contexts[-1].now).all())
        self.assertIn('p_up_1w', contexts[-1].forecast_history)

    def test_ensemble_selective_refresh(self):
        def fit(ctx):
            """Return a deterministic model tied to the member's sample size."""
            self.assertTrue((ctx.frame.label_time <= ctx.now).all())
            return len(ctx.frame)
        def predict(model, ctx):
            """Return valid member probabilities."""
            return np.repeat(0.8, len(ctx.X))
        df = bars([100+(i%2) for i in range(100)], freq='D')
        ensemble = DyadicEnsemble(fit, predict, max_weeks=8, refresh_fraction=1)
        runner = self.runner(hooks=ensemble.hooks(), scheduler=Scheduler(retrain_months=None, train_window_months=3, update_interval='1d')).bootstrap(df.iloc[:70])
        before = dict(runner.model)
        runner.run(df.iloc[70:77])
        self.assertEqual(ensemble.windows(), (1,2,4,8))
        self.assertGreater(runner.model[1].fitted_at, before[1].fitted_at)
        self.assertEqual(runner.model[8].fitted_at, before[8].fitted_at)
        self.assertIn('p_up_8w', runner.forecasts[-1])

    def test_frozen_validation(self):
        def update(model, X, y, w):
            """Return a changed probability to detect accidental adaptation."""
            return {'probability': 0.1}
        df = bars([100,101,99,102,98])
        runner = self.runner(hooks=ModelHooks(fit_constant, predict_constant, update)).bootstrap(df.iloc[:3])
        runner.run(df.iloc[3:], adapt=False)
        self.assertEqual(runner.revision, 0)
        self.assertEqual(runner.model['probability'], 0.8)

    def test_schedule_windows_and_disabled(self):
        scheduler = Scheduler(retrain_months=None, train_window_months=None, update_interval=None, update_window_months=1)
        t = pd.Timestamp('2025-01-01', tz='UTC')
        scheduler.commit(Action.PRETRAIN, t)
        self.assertEqual(scheduler.due(t+pd.Timedelta('100d')), Action.NONE)
        self.assertIsNone(scheduler.retention_cutoff(t))
        self.assertEqual(scheduler.window_months(Action.UPDATE), 1)
        fixed = Scheduler(retrain_interval='10d', update_interval=None)
        fixed.commit(Action.PRETRAIN,t)
        self.assertEqual(fixed.due(t+pd.Timedelta('10d')),Action.PRETRAIN)

    def test_notional_and_duplicate_settlement(self):
        policy = TradingPolicy(max_notional=100, max_shares=100, sizing='fixed', commission_bps=10)
        metric = ProfitMetric(policy)
        forecast = dict(forecast_id='x', p_up=0.8, entry_price=50, quantity=policy.position(0.8,50), generation=1, revision=0)
        metric.settle(forecast, 55, None)
        self.assertAlmostEqual(metric.summary()['profit_per_turnover'], (10-0.21)/210)
        with self.assertRaises(ValueError):
            metric.settle(forecast,55,None)
        self.assertEqual(len(metric.records),1)

    def test_policy_cost_frozen(self):
        metric = ProfitMetric(TradingPolicy(commission_bps=10, sizing='fixed', max_shares=1))
        position = metric.open({'p_up':0.8}, {'price':100})
        metric.policy = TradingPolicy(commission_bps=100)
        result = metric.settle(dict(position, entry_price=100, p_up=0.8),101,None)
        self.assertAlmostEqual(result['cost'],0.201)

    def test_boundary_forecast(self):
        df = bars([100,101,99,102])
        runner = self.runner().bootstrap(df.iloc[:3],predict_last=True)
        runner.inference(df.iloc[3:])
        self.assertEqual(runner.report()['overall']['n_signals'],1)

    def test_version_filter(self):
        metric = ProfitMetric()
        with self.assertRaises(ValueError):
            metric.frame(revision=0)

    def test_invalid_input(self):
        df = bars([100,101,99,102])
        runner = self.runner().bootstrap(df.iloc[:3])
        with self.assertRaises(ValueError):
            runner.inference(pd.concat([df.iloc[3:],df.iloc[3:]]))
        bad = df.iloc[3:].copy()
        bad['feature'] = np.nan
        with self.assertRaises(ValueError):
            runner.inference(bad)
        runner.inference(df.iloc[3:])

    def test_custom_metric_without_probability(self):
        class ReturnMetric(ProfitMetric):
            def open(self, prediction, row):
                """Convert a return forecast to a simple long signal."""
                return {'quantity': float(prediction['return_pred'] > 0)}
            def evaluate(self, forecast, exit_price, exit_time):
                """Translate the custom output only for the default profit accounting."""
                return super().evaluate(dict(forecast, p_up=1.0), exit_price, exit_time)
        def predict(model, X):
            """Return a custom forecast without a probability column."""
            return {'return_pred': np.repeat(0.02,len(X))}
        def validate(table):
            """Check the custom forecast contract."""
            if 'return_pred' not in table:
                raise ValueError('missing return forecast')
        df=bars([100,101,99,102,98])
        runner=self.runner(hooks=ModelHooks(fit_constant,predict),metric=ReturnMetric(),prediction_validator=validate).bootstrap(df.iloc[:3])
        runner.run(df.iloc[3:])
        self.assertEqual(runner.report()['overall']['cumulative_profit'],-4)

    def test_no_change_does_not_increment_revision(self):
        def update(model, X, y, w):
            """Explicitly signal that the active model is unchanged."""
            return NO_CHANGE
        df = bars([100, 101, 99, 102, 98])
        runner = self.runner(hooks=ModelHooks(fit_constant, predict_constant, update)).bootstrap(df.iloc[:3])
        runner.run(df.iloc[3:])
        self.assertEqual(runner.revision, 0)
        self.assertEqual(runner.events[-1]['action'], 'no_change')
        self.assertEqual(runner.scheduler.last_update, runner.last_time)

    def test_fixed_training_windows(self):
        scheduler = Scheduler(train_window_duration='14d', update_window_duration='3d')
        now = pd.Timestamp('2025-02-01', tz='UTC')
        self.assertEqual(scheduler.window_start(now, Action.PRETRAIN), now-pd.Timedelta('14d'))
        self.assertEqual(scheduler.window_start(now, Action.UPDATE), now-pd.Timedelta('3d'))
        self.assertEqual(scheduler.retention_cutoff(now), now-pd.Timedelta('14d'))
        self.assertIsNone(Scheduler(update_window_months='all').retention_cutoff(now))

    def test_scheduler_isolation(self):
        scheduler = Scheduler()
        df = bars([100, 101, 99])
        a = self.runner(scheduler=scheduler).bootstrap(df)
        b = self.runner(scheduler=scheduler).bootstrap(df)
        self.assertEqual(a.generation, b.generation)
        self.assertIsNone(scheduler.last_retrain)

    def test_ensemble_no_truncated_long_member(self):
        def fit(ctx):
            """Represent a base model with a scalar probability."""
            return 0.8
        def predict(model, ctx):
            """Emit a probability per row."""
            return np.repeat(model, len(ctx.X))
        ensemble = DyadicEnsemble(fit, predict, max_weeks=64)
        df = bars([100+(i%2) for i in range(70)], freq='D')
        runner = self.runner(hooks=ensemble.hooks()).bootstrap(df)
        self.assertEqual(sorted(runner.model), [1, 2, 4, 8])

    def test_prequential_stacking(self):
        meta_calls = []
        def fit(ctx):
            """Represent each base estimator with a scalar probability."""
            return 0.7
        def predict(model, ctx):
            """Emit one base probability for each row."""
            return np.repeat(model, len(ctx.X))
        def fit_meta(X, y):
            """Record training rows and return a different meta probability."""
            meta_calls.append((X.copy(), y.copy()))
            return 0.9
        def predict_meta(model, X):
            """Return the fitted meta probability."""
            return np.repeat(model, len(X))
        df = bars([100+(i%2) for i in range(100)], freq='D')
        stacker = PrequentialStacker(DyadicEnsemble(fit, predict, max_weeks=4),
                                     fit_meta, predict_meta, min_meta_samples=4, meta_interval='7d')
        runner = self.runner(hooks=stacker.hooks(), include_forecast_history=True,
                             scheduler=Scheduler(update_interval='1d')).bootstrap(df.iloc[:70])
        self.assertIsNone(runner.model.meta)
        first = runner.inference(df.iloc[70:71])
        self.assertAlmostEqual(first.p_up.iloc[0], 0.7)
        runner.run(df.iloc[71:74])
        self.assertEqual(len(meta_calls), 0)
        fifth = runner.inference(df.iloc[74:75])
        self.assertEqual(len(meta_calls), 1)
        self.assertEqual(len(meta_calls[0][0]), 4)
        self.assertAlmostEqual(fifth.p_up.iloc[0], 0.9)
        self.assertEqual(list(meta_calls[0][0].columns), ['p_up_1w', 'p_up_2w', 'p_up_4w'])

    def test_dynamic_ensemble_grows_with_history(self):
        def fit(ctx):
            """Represent a fitted estimator with a constant probability."""
            return 0.8
        def predict(model, ctx):
            """Return a constant probability for each observation."""
            return np.repeat(model, len(ctx.X))
        df = bars([100+(i%2) for i in range(40)], freq='D')
        ensemble = DyadicEnsemble(fit, predict, max_weeks=None)
        runner = self.runner(hooks=ensemble.hooks(), scheduler=Scheduler(
            retrain_months=None, train_window_months=None, update_interval='1d')).bootstrap(df.iloc[:12])
        self.assertEqual(sorted(runner.model), [1, 2])
        runner.run(df.iloc[12:])
        self.assertEqual(sorted(runner.model), [1, 2, 4])

    def test_expire_inactive_ticker(self):
        df = bars([100,101,99,102,98,103])
        runner = self.runner(horizon=Horizon(bars=None, elapsed='1h', max_delay='0s')).bootstrap(df.iloc[:3])
        runner.inference(df.iloc[3:4])
        other = df.iloc[5:].copy()
        other['ticker'] = 'B'
        runner.inference(other)
        self.assertEqual(runner.report()['expired_forecasts'], 1)
        self.assertEqual(runner.report()['pending_forecasts'], 1)
        self.assertEqual(runner.report()['overall']['n_signals'], 0)

    def test_custom_schedule_from_settled_loss(self):
        def schedule(ctx):
            """Trigger full refit after a realized loss, not a future return."""
            if not ctx.settled.empty and ctx.settled.profit.min() < 0:
                return Action.PRETRAIN
            return None
        df = bars([100,101,99,102,98,103])
        runner = self.runner(schedule_fn=schedule, scheduler=Scheduler(retrain_months=None,
                             update_interval=None)).bootstrap(df.iloc[:3])
        runner.run(df.iloc[3:])
        self.assertEqual(runner.generation, 2)
        self.assertEqual(runner.metric.records[0]['generation'], 1)

    def test_streaming_step_result(self):
        df = bars([100,101,99,102,98,103])
        runner = self.runner(store_forecasts=False).bootstrap(df.iloc[:3])
        steps = runner.iter_run(df.iloc[3:])
        first = next(steps)
        self.assertEqual(len(first.forecasts), 1)
        self.assertTrue(first.settled.empty)
        second = next(steps)
        self.assertEqual(len(second.settled), 1)
        self.assertEqual(len(second.rows), 1)
        self.assertEqual(runner.forecasts, [])
        self.assertEqual(runner.last_time, second.timestamp)

    def test_only_function_docstrings_no_comments(self):
        import io
        import tokenize
        for path in Path(__file__).parent.glob('*.py'):
            source = path.read_text()
            self.assertFalse(any(t.type == tokenize.COMMENT for t in tokenize.generate_tokens(io.StringIO(source).readline)),path)
            tree=ast.parse(source)
            self.assertIsNone(ast.get_docstring(tree),path)
            for node in ast.walk(tree):
                if isinstance(node,ast.ClassDef):
                    self.assertIsNone(ast.get_docstring(node),path)


if __name__ == '__main__':
    unittest.main()
