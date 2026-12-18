"""Shared chronological cohorts and CPU/CUDA training for the RP-GCN comparison."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier

from .data import trainable_mask, target_column
from .features import add_time_features
from .labels import build_labels
from .pretrain import DEFAULT_PARAMS, label_weights
from .rp_gcn import (DELAY, EDGE_FEATURES, MARKET_FEATURES, NODES, VARIANTS, WINDOW,
                     RecurrenceGCN, adjacency, node_windows, squared_distances, thresholds)

START = pd.Timestamp('2023-01-01')
END = pd.Timestamp('2025-01-01')
SEED = 42
BATCH = 64


def network_device(requested: str) -> torch.device:
    if requested == 'cpu':
        return torch.device('cpu')
    if torch.cuda.is_available():
        return torch.device('cuda', torch.cuda.current_device())
    if requested == 'cuda':
        raise RuntimeError(
            'CUDA недоступна. Проверьте драйвер NVIDIA и сборку PyTorch с CUDA '
            'или явно выберите --device cpu.'
        )
    return torch.device('cpu')


def load_selection(path: Path) -> pd.DataFrame:
    # Include indices in the market calendar, never as training examples. Do not read test bars.
    generated = {'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos'}
    columns = ['begin', 'observation_time', 'ticker', 'close', *(c for c in MARKET_FEATURES if c not in generated)]
    raw = pd.read_parquet(path, columns=columns, filters=[('observation_time', '<', END)])
    labeled = build_labels(raw, as_of=END)
    stocks = labeled.loc[~labeled.ticker.isin(['IMOEX', 'MOEXFN']) & labeled.observation_time.lt(END)]
    return add_time_features(stocks.reset_index(drop=True))


def cohort(frame, horizon):
    """Keep all historical bars as context; only mature endpoints carry a loss or score."""
    time = frame.observation_time
    train = time.lt(START)
    groups = frame.groupby(['ticker', train], sort=False)
    position = groups.cumcount()
    fit = train & position.ge(WINDOW - 1) & trainable_mask(frame, START, horizon)
    # Stage 3 validation warm-up: 256 within partition, 1000 bars and 64 days overall.
    bars = frame.groupby('ticker', sort=False).cumcount()
    days = frame.begin.dt.normalize().groupby(frame.ticker).rank(method='dense') - 1
    score = (~train & time.lt(END) & position.ge(256) & bars.ge(1000) & days.ge(64)
             & trainable_mask(frame, END, horizon))
    return np.flatnonzero(fit), np.flatnonzero(score)


def input_values(frame, fit):
    """Standardize from training observations only. Missing values map to the train mean."""
    price = frame.close.to_numpy(dtype=np.float64)
    if not (np.isfinite(price) & (price > 0)).all():
        raise ValueError('log returns require finite positive prices')
    returns = np.log(frame.close).groupby([frame.ticker, frame.observation_time.lt(START)], sort=False).diff().fillna(0)
    values = np.empty((len(frame), 1 + len(MARKET_FEATURES)), dtype=np.float32)
    values[:, 0] = returns
    values[:, 1:] = frame[list(MARKET_FEATURES)].to_numpy(dtype=np.float32, na_value=np.nan)
    values[~np.isfinite(values)] = np.nan
    reference = values[fit]
    mean = np.nanmean(reference, axis=0, dtype=np.float64)
    scale = np.nanstd(reference, axis=0, dtype=np.float64)
    if not np.isfinite(mean).all() or scale[0] == 0:
        raise ValueError('missing training feature or constant log returns')
    scale[scale == 0] = 1.
    values -= mean
    values /= scale
    np.nan_to_num(values, copy=False, nan=0.)
    return torch.from_numpy(values), {'mean': mean.tolist(), 'scale': scale.tolist()}


@dataclass
class Dataset:
    values: torch.Tensor
    train: torch.Tensor
    val: torch.Tensor
    targets: torch.Tensor
    weights: torch.Tensor
    predictions: pd.DataFrame
    scaler: dict
    # Distances are batch-local. Only the two per-window scalar quantiles are reusable.
    cutoffs: dict = field(default_factory=dict)

    def to(self, device: torch.device):
        """Share metadata, but keep a separate device-local cache of graph cutoffs."""
        if self.values.device == device:
            return self
        return Dataset(self.values.to(device), self.train.to(device), self.val.to(device),
                       self.targets.to(device), self.weights.to(device),
                       self.predictions, self.scaler)

    def batch(self, ends, variant, compute_cutoffs):
        nodes = node_windows(self.values, ends, variant.expanded)
        if not variant.graph:
            return nodes, None
        states = nodes[:, :, 2:2 + len(EDGE_FEATURES)] if variant.multivariate else nodes[:, :, :2]
        distances = squared_distances(states)
        cache = self.cutoffs[variant.multivariate]
        if compute_cutoffs:
            cache[ends] = thresholds(distances)
        return nodes, adjacency(distances, cache[ends], variant.temporal)


def dataset(frame, horizon, quick):
    train, val = cohort(frame, horizon)
    if quick:
        rng = np.random.default_rng(SEED)
        train, val = [np.sort(rng.choice(ids, min(len(ids), n), replace=False))
                      for ids, n in ((train, 2048), (val, 1024))]
    target = target_column(horizon)
    if any(frame[target].iloc[ids].nunique() != 2 for ids in (train, val)):
        raise ValueError(f'{horizon}: both classes required in train and validation')
    values, scaler = input_values(frame, train)
    truth = frame.iloc[val]
    predictions = truth[['ticker', 'begin', 'observation_time']].assign(
        target=truth[target].astype(int), target_known_at=truth[f'target_known_at_{horizon}'],
        entry_price=truth.close, exit_price=truth[f'target_price_{horizon}'], eligible=True,
    ).reset_index(drop=True)
    return Dataset(values, torch.from_numpy(train), torch.from_numpy(val),
                   torch.tensor(frame[target].iloc[train].to_numpy(), dtype=torch.float32),
                   torch.tensor(label_weights(frame.iloc[train], horizon), dtype=torch.float32),
                   predictions, scaler)


def cat_features(data, ends, full):
    # Both CatBoost arms see the same 128 returns. Full also sees last and mean market features.
    starts = ends - WINDOW + 1
    returns = data.values[:, 0].unfold(0, WINDOW, 1).index_select(0, starts)
    if not full:
        return returns.numpy()
    market = data.values[:, 1:]
    # Prefix differences cover exactly the same 126 market states as the graph.
    sums = market.cumsum(0, dtype=torch.float64)
    mean = (sums[ends] - sums[starts + DELAY - 1]) / NODES
    return torch.cat((returns, market[ends], mean.float()), dim=1).numpy()


def fit_catboost(data, full, params, output):
    model = CatBoostClassifier(**params)
    model.fit(cat_features(data, data.train, full), data.targets.numpy(), sample_weight=data.weights.numpy())
    model.save_model(str(output / 'model.cbm'))
    return model.predict_proba(cat_features(data, data.val, full), thread_count=params['thread_count'])[:, 1]


def cat_params(quick, threads):
    return {**DEFAULT_PARAMS, 'iterations': 80 if quick else 2000, 'thread_count': threads, 'random_seed': SEED}


def fit_network(data, name, epochs, output, progress):
    variant = VARIANTS[name]
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = data.values.device
    net = RecurrenceGCN(variant).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    new_geometry = variant.graph and variant.multivariate not in data.cutoffs
    if new_geometry:
        data.cutoffs[variant.multivariate] = data.values.new_empty((len(data.values), 1, 1))
    losses = []
    for epoch in range(epochs):
        total = torch.zeros((), device=device, dtype=torch.float64)
        order = torch.from_numpy(rng.permutation(len(data.train))).to(device)
        for ids in order.split(BATCH):
            nodes, edges = data.batch(data.train[ids], variant, new_geometry and epoch == 0)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                net(nodes, edges), data.targets[ids], weight=data.weights[ids])
            loss.backward()
            optimizer.step()
            total.add_(loss.detach(), alpha=len(ids))
        # Read one scalar per epoch, not one blocking CUDA transfer per batch.
        mean_loss = total.item() / len(data.train)
        if not np.isfinite(mean_loss):
            raise RuntimeError(f'nonfinite loss: {name} epoch {epoch + 1}')
        losses.append(mean_loss)
        progress(epoch + 1, losses[-1])
    net.eval()
    with torch.inference_mode():
        probabilities = torch.cat([net(*data.batch(ends, variant, new_geometry)).sigmoid()
                                   for ends in data.val.split(BATCH)])
    torch.save({'variant': name, 'state_dict': net.cpu().state_dict(), 'losses': losses}, output / 'model.pt')
    return probabilities.cpu().numpy()
