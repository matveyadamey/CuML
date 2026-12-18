"""Weighted recurrence graphs for ticker-local windows (Stage 3 and ablations)."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from torch import nn

WINDOW = 128
DELAY = 2
QUANTILE = 0.2
NODES = WINDOW - DELAY

# Recurrence geometry is independent of the features propagated over the graph.
EDGE_FEATURES = (
    'return_1h', 'return_4h', 'return_1d', 'volatility_24h',
    'volume_ratio_20', 'rsi_14', 'imoex_return_1h', 'peer_banks_return_1h',
)
MARKET_FEATURES = EDGE_FEATURES + (
    'return_1w', 'return_from_day_open', 'opening_gap', 'bar_gap_hours',
    'volume', 'value', 'tod_volume_ratio', 'tod_vol_baseline_20d',
    'dist_sma_20', 'dist_sma_50', 'ma_trend_cross', 'bollinger_width',
    'bollinger_pct_b', 'atr_14', 'natr_14', 'adx_14',
    'peer_count_active', 'peer_banks_return_4h', 'peer_relative_lag_1h', 'sber_pref_spread',
    'bspb_pref_spread', 'moexfn_return_1h', 'return_vs_imoex_1h', 'imoex_is_missing',
    'ofz_yield_1y', 'ofz_yield_2y', 'ofz_yield_5y', 'ofz_yield_10y',
    'ofz_curve_slope_10y_1y', 'ofz_slope_change_1d', 'ofz_slope_change_5d', 'ofz_curve_butterfly_spread',
    'ofz_yield_1y_change_5d', 'key_rate_pct', 'liquidity_deficit_surplus_bln_rub', 'zcyc_age_hours',
    'key_rate_age_hours', 'liquidity_age_hours', 'rgbi_return_1h', 'rgbi_return_1d',
    'cny_return_1h', 'cny_return_1d', 'gold_return_1h', 'gold_return_1d',
    'rgbi_age_hours', 'cny_age_hours', 'gold_age_hours', 'minutes_since_first_bar_today',
    'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'hour', 'hours_since_prev_bar',
)
NODE_FEATURES = ('log_return_lag2', 'log_return', *MARKET_FEATURES)


@dataclass(frozen=True)
class Variant:
    expanded: bool = True
    multivariate: bool = True
    temporal: bool = False
    last_mean: bool = False
    hidden: int = 32
    dropout: float = 0.
    graph: bool = True


VARIANTS = {
    'original': Variant(expanded=False, multivariate=False),
    'features': Variant(multivariate=False),
    'multivariate': Variant(),
    'temporal': Variant(temporal=True),
    'last_mean': Variant(last_mean=True),
    'full': Variant(temporal=True, last_mean=True, hidden=64, dropout=.2),
    'mlp': Variant(graph=False, last_mean=True, hidden=64, dropout=.2),
}


def node_windows(values: torch.Tensor, ends: torch.Tensor, expanded: bool) -> torch.Tensor:
    """Column 0 is log return; all market coordinates refer to the later bar of the pair."""
    windows = values.unfold(0, WINDOW, 1).transpose(1, 2)
    starts = ends - (WINDOW - 1)
    if not expanded:
        windows = windows[:, :, :1]
    batch = windows.index_select(0, starts)
    return torch.cat((batch[:, :-DELAY, :1], batch[:, DELAY:]), dim=2)


def squared_distances(states: torch.Tensor) -> torch.Tensor:
    norms = states.square().sum(dim=2, keepdim=True)
    return torch.baddbmm(norms + norms.transpose(1, 2), states, states.transpose(1, 2), alpha=-2).clamp_min_(0)


@lru_cache(maxsize=8)
def _pair_indices(n, device):
    i, j = torch.triu_indices(n, n, offset=1, device=device)
    return i * n + j


def thresholds(distances: torch.Tensor) -> torch.Tensor:
    # Gather unordered pairs once per window, excluding the diagonal.
    pairs = _pair_indices(distances.size(1), distances.device)
    upper = distances.flatten(1).index_select(1, pairs)
    if upper.is_cuda:
        return torch.quantile(upper, QUANTILE, dim=1).view(-1, 1, 1)
    # NumPy partitions rather than sorting the entire row on CPU.
    q = np.quantile(upper.numpy(), QUANTILE, axis=1, overwrite_input=True)
    return torch.from_numpy(q.astype(np.float32)).view(-1, 1, 1)


def adjacency(distances: torch.Tensor, cutoff: torch.Tensor, temporal: bool) -> torch.Tensor:
    """Consume a batch of squared distances; A[i,j] sends j's message to i."""
    far = distances > cutoff
    weights = distances.div_(cutoff.clamp_min(1e-12)).neg_().exp_().masked_fill_(far, 0.)
    weights.diagonal(dim1=1, dim2=2).fill_(1.)
    if temporal:
        # Union with directed predecessor edges, without adding a reverse time edge.
        weights.diagonal(offset=-1, dim1=1, dim2=2).fill_(1.)
    incoming = weights.sum(2, keepdim=True).rsqrt_()
    outgoing = weights.sum(1, keepdim=True).rsqrt_() if temporal else incoming.transpose(1, 2)
    return weights.mul_(incoming).mul_(outgoing)


class RecurrenceGCN(nn.Module):
    def __init__(self, variant: Variant):
        super().__init__()
        self.variant = variant
        self.conv1 = nn.Linear(len(NODE_FEATURES) if variant.expanded else 2, variant.hidden)
        self.conv2 = nn.Linear(variant.hidden, 32)
        self.dropout = nn.Dropout(variant.dropout)
        self.head = nn.Linear(64 if variant.last_mean else 32, 1)

    def forward(self, nodes: torch.Tensor, edges: torch.Tensor | None) -> torch.Tensor:
        if self.variant.graph != (edges is not None):
            raise ValueError('adjacency must be present only for graph models')
        hidden = nodes if edges is None else torch.bmm(edges, nodes)
        hidden = self.dropout(torch.relu(self.conv1(hidden)))
        if edges is not None:
            hidden = torch.bmm(edges, hidden)
        hidden = torch.relu(self.conv2(hidden))
        pooled = hidden.mean(dim=1)
        if self.variant.last_mean:
            pooled = torch.cat((pooled, hidden[:, -1]), dim=1)
        return self.head(pooled).squeeze(-1)
