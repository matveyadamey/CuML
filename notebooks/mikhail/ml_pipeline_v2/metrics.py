from dataclasses import dataclass
import math

import pandas as pd

from .scheduler import positive_int, utc_time


@dataclass(frozen=True)
class TradingPolicy:
    threshold: float = 0.60
    max_shares: float = 100.0
    sizing: str = 'confidence'
    allow_short: bool = True
    commission_bps: float = 0.0
    max_notional: float | None = None
    slippage_bps: float = 0.0

    def __post_init__(self):
        """Validate sizing, threshold and round-trip cost settings."""
        if not 0.5 <= self.threshold <= 1 or not math.isfinite(self.max_shares) or self.max_shares <= 0:
            raise ValueError('Invalid threshold or max_shares')
        if self.sizing not in ('confidence', 'fixed'):
            raise ValueError('Unknown sizing')
        for value in (self.commission_bps, self.slippage_bps):
            if not math.isfinite(value) or value < 0:
                raise ValueError('Costs must be finite and non-negative')
        if self.max_notional is not None and (not math.isfinite(self.max_notional) or self.max_notional <= 0):
            raise ValueError('max_notional must be positive')

    def position(self, p_up, price=None):
        """Translate P(up) into a signed number of virtual shares."""
        p = float(p_up)
        if not math.isfinite(p) or not 0 <= p <= 1:
            raise ValueError('Expected P(up) in [0, 1]')
        if p == 0.5 or max(p, 1-p) + 1e-12 < self.threshold:
            return 0.0
        if p < 0.5 and not self.allow_short:
            return 0.0
        limit = self.max_shares
        if self.max_notional is not None:
            if price is None or not math.isfinite(price) or price <= 0:
                raise ValueError('A positive price is required for notional sizing')
            limit = min(limit, self.max_notional / price)
        signal = 2*p-1 if self.sizing == 'confidence' else (1 if p > 0.5 else -1)
        return limit * signal

    def open(self, prediction, row):
        """Create immutable-at-entry trade parameters from a prediction and market row."""
        return {'quantity': self.position(prediction['p_up'], row['price']),
                'cost_bps': self.commission_bps + self.slippage_bps}

    def cost(self, forecast, exit_price):
        """Estimate entry and exit costs using the rates fixed at entry."""
        rate = forecast.get('cost_bps', self.commission_bps + self.slippage_bps)
        return abs(forecast['quantity']) * (forecast['entry_price'] + exit_price) * rate / 10000


class ProfitMetric:
    def __init__(self, policy=None, min_trades=30):
        """Store independent virtual trade outcomes and expose cumulative summaries."""
        positive_int(min_trades, 'min_trades')
        self.policy = policy if policy is not None else TradingPolicy()
        self.min_trades = min_trades
        self.records = []
        self._settled_ids = set()

    def open(self, prediction, row):
        """Delegate sizing to the injected trading policy and validate its output."""
        position = dict(self.policy.open(prediction, row))
        if 'quantity' not in position or not math.isfinite(float(position['quantity'])):
            raise ValueError('Trading policy must return a finite quantity')
        position['quantity'] = float(position['quantity'])
        return position

    def evaluate(self, forecast, exit_price, exit_time):
        """Compute a settlement without changing metric state."""
        price, end = float(forecast['entry_price']), float(exit_price)
        if not all(math.isfinite(x) and x > 0 for x in (price, end)):
            raise ValueError('Prices must be finite and positive')
        p = float(forecast['p_up'])
        q = float(forecast['quantity'])
        if not math.isfinite(q) or not math.isfinite(p) or not 0 <= p <= 1:
            raise ValueError('Invalid position or probability')
        forecast = dict(forecast, entry_price=price, p_up=p, quantity=q)
        if exit_time is not None:
            exit_time = utc_time(exit_time)
        if 'entry_time' in forecast:
            forecast['entry_time'] = utc_time(forecast['entry_time'])
            if exit_time is not None and exit_time <= forecast['entry_time']:
                raise ValueError('Exit must follow entry')
        gross = q * (end-price)
        cost = float(self.policy.cost(dict(forecast, quantity=q, entry_price=price), end)) if q else 0.0
        if not math.isfinite(cost) or cost < 0 or not math.isfinite(gross-cost) or not math.isfinite(abs(q)*(price+end)):
            raise ValueError('Invalid trade cost or profit')
        return dict(forecast, exit_time=exit_time, exit_price=end, target=int(end > price),
                    gross_profit=gross, cost=cost, profit=gross-cost, traded=q != 0,
                    notional=abs(q)*price, turnover=abs(q)*(price+end),
                    realized_return=end/price-1)

    def record(self, rows):
        """Append a batch once; reject duplicate forecast IDs before mutation."""
        rows = [dict(row) for row in rows]
        ids = [row['forecast_id'] for row in rows if 'forecast_id' in row]
        if len(ids) != len(set(ids)) or self._settled_ids.intersection(ids):
            raise ValueError('Forecast has already been settled')
        self.records.extend(rows)
        self._settled_ids.update(ids)

    def settle(self, forecast, exit_price, exit_time):
        """Evaluate and record a single virtual trade outside the validation loop."""
        row = self.evaluate(forecast, exit_price, exit_time)
        self.record([row])
        return row

    def frame(self, generation=None, revision=None, since=None, until=None, ticker=None, time_basis='exit_time'):
        """Filter outcomes, then calculate cumulative profit and empirical mean in settlement order."""
        if time_basis not in ('entry_time', 'exit_time'):
            raise ValueError('Unknown time_basis')
        if revision is not None and generation is None:
            raise ValueError('revision requires generation')
        df = pd.DataFrame(self.records)
        if df.empty:
            return df
        for name, value in [('generation', generation), ('revision', revision), ('ticker', ticker)]:
            if value is not None:
                df = df.loc[df[name] == value]
        if since is not None or until is not None:
            times = pd.to_datetime(df[time_basis], utc=True)
            if since is not None:
                df = df.loc[times >= utc_time(since)]
            if until is not None:
                df = df.loc[times.loc[df.index] < utc_time(until)]
        df = df.sort_values('exit_time', kind='stable', na_position='last').reset_index(drop=True)
        df['cumulative_profit'] = df.profit.cumsum()
        df['n_trades'] = df.traded.cumsum()
        df['cem'] = df.cumulative_profit / df.n_trades.replace(0, float('nan'))
        df['mean_profit_per_signal'] = df.profit.expanding().mean()
        return df

    def summary(self, generation=None, revision=None, since=None, **filters):
        """Report realized trade performance and classification calibration separately."""
        df = self.frame(generation, revision, since, **filters)
        n = int(df.traded.sum()) if len(df) else 0
        total = float(df.profit.sum()) if len(df) else 0.0
        notional = float(df.notional.sum()) if len(df) else 0.0
        turnover = float(df.turnover.sum()) if len(df) else 0.0
        return dict(n_signals=len(df), n_trades=n, cumulative_profit=total,
                    cem=total/n if n else None, enough_trades=n >= self.min_trades,
                    mean_profit_per_signal=total/len(df) if len(df) else None,
                    profit_per_entry_notional=total/notional if notional else None,
                    profit_per_turnover=total/turnover if turnover else None,
                    win_rate=float((df.loc[df.traded, 'profit'] > 0).mean()) if n else None,
                    brier=float(((df.p_up-df.target)**2).mean()) if len(df) else None)

    def plot(self, generation=None, revision=None, since=None, **filters):
        """Return separate cumulative profit and empirical-mean figures."""
        import matplotlib.pyplot as plt
        df = self.frame(generation, revision, since, **filters)
        if df.empty:
            raise ValueError('No settled forecasts')
        fig1, ax1 = plt.subplots()
        ax1.plot(df.exit_time, df.cumulative_profit)
        ax1.axhline(0, linewidth=0.8)
        ax1.set(title='Cumulative paper profit', ylabel='Currency units', xlabel='Settlement time')
        fig1.autofmt_xdate()
        fig1.tight_layout()
        trades = df.loc[df.traded]
        fig2, ax2 = plt.subplots()
        ax2.plot(trades.n_trades, trades.cem)
        ax2.axhline(0, linewidth=0.8)
        ax2.axvline(self.min_trades, linestyle='--', linewidth=0.8)
        ax2.set(title='Empirical mean profit', ylabel='Currency units / trade', xlabel='Closed trades')
        fig2.tight_layout()
        return fig1, fig2
