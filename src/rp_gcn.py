"""Actual two-layer recurrence-graph GCN and fixed-basis embedding+boost hybrid.

Dense adjacency exists only for a bounded minibatch, never an entire corpus.
Excluded prefix rows return NaN context markers, never invented probabilities.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from .data import target_column
from .labels import sha256
from .study import mature_train, object_hash, require_remote, save_json


def window_positions(frame, window):
    if int(window) < 3:
        raise ValueError('graph window must be >=3')
    indexed = frame.reset_index(drop=True).reset_index(names='_position')
    positions = []
    for _, group in indexed.groupby('ticker', sort=False):
        order = group.sort_values('begin', kind='stable')._position.to_numpy()
        for end in range(window - 1, len(order)):
            positions.append(order[end - window + 1:end + 1])
    return np.asarray(positions, dtype=np.int64).reshape(-1, int(window))


def recurrence_graph(values, *, delay=1, quantile=.2, adjacency='binary'):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all() or delay < 1 or delay >= values.shape[1] - 1:
        raise ValueError('invalid finite recurrence state/delay')
    if adjacency not in ('binary', 'weighted') or not 0 < quantile < 1:
        raise ValueError('invalid recurrence adjacency/quantile')
    nodes = np.stack([values[:, :-delay], values[:, delay:]], axis=-1)
    # Squared distances via Gram matrix avoid a BxNxNxD difference allocation.
    squared = np.sum(nodes ** 2, axis=-1)
    distances = np.maximum(squared[:, :, None] + squared[:, None, :] - 2 * np.matmul(nodes, nodes.transpose(0, 2, 1)), 0)
    n = nodes.shape[1]
    upper = np.triu_indices(n, 1)
    threshold = np.quantile(distances[:, upper[0], upper[1]], quantile, axis=1)
    mask = distances <= threshold[:, None, None]
    weights = mask.astype(np.float32)
    if adjacency == 'weighted':
        weights *= np.exp(-distances / np.maximum(threshold[:, None, None], 1e-12))
    weights[:, np.arange(n), np.arange(n)] = 1.
    degree = np.maximum(weights.sum(axis=-1), 1e-12)
    weights /= np.sqrt(degree[:, :, None] * degree[:, None, :])
    return nodes, weights.astype(np.float32, copy=False)


def network(embedding_dim):
    import torch
    class RecurrenceGCN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Linear(2, int(embedding_dim))
            self.conv2 = torch.nn.Linear(int(embedding_dim), int(embedding_dim))
            self.head = torch.nn.Linear(int(embedding_dim), 1)

        def forward(self, nodes, adjacency):
            hidden = torch.relu(self.conv1(torch.bmm(adjacency, nodes)))
            hidden = torch.relu(self.conv2(torch.bmm(adjacency, hidden)))
            embedding = hidden.mean(dim=1)
            return self.head(embedding).squeeze(-1), embedding
    return RecurrenceGCN()


def price_returns(frame):
    if '_s3_raw_close' not in frame:
        raise ValueError('graph requires preserved unscaled raw close')
    price = frame['_s3_raw_close'].astype(float)
    if not np.isfinite(price).all() or price.le(0).any():
        raise ValueError('graph raw prices must be finite and positive')
    ordered = frame.assign(_position=np.arange(len(frame))).sort_values(['ticker', 'begin'], kind='stable')
    returns = np.log(ordered['_s3_raw_close']).groupby(ordered.ticker, sort=False).diff().fillna(0)
    output = np.empty(len(frame), dtype=np.float32)
    output[ordered['_position'].to_numpy()] = returns.to_numpy(np.float32)
    return output


def window_endpoints(frame, window):
    indexed = frame.reset_index(drop=True).reset_index(names='_position')
    order, endpoints, offset = [], [], 0
    for _, group in indexed.groupby('ticker', sort=False):
        indices = group.sort_values('begin', kind='stable')._position.to_numpy()
        order.extend(indices)
        endpoints.extend(range(offset + window - 1, offset + len(indices)))
        offset += len(indices)
    return np.asarray(order, dtype=np.int64), np.asarray(endpoints, dtype=np.int64)


def batches(values, order, endpoints, params):
    size, window = int(params.get('batch_size', 64)), int(params.get('window', 128))
    if size < 1 or size > 1024:
        raise ValueError('graph batch_size outside safe bounded1..1024')
    offsets = np.arange(1 - window, 1)
    for start in range(0, len(endpoints), size):
        indices = order[endpoints[start:start + size, None] + offsets]
        nodes, adjacency = recurrence_graph(values[indices], delay=int(params.get('delay', 2)),
                                             quantile=float(params.get('quantile', .2)), adjacency=params.get('adjacency', 'binary'))
        yield indices[:, -1], nodes, adjacency


@dataclass
class GraphModel:
    params: dict
    mean: float
    scale: float
    net: object
    provenance: dict
    boost: object = None
    features: list[str] | None = None

    def embed(self, frame):
        import torch
        self.net.eval()
        order, endpoints = window_endpoints(frame, int(self.params.get('window', 128)))
        values = (price_returns(frame) - self.mean) / self.scale
        output = np.full((len(frame), int(self.params.get('embedding_dim', 32))), np.nan)
        device = next(self.net.parameters()).device
        with torch.no_grad():
            for end, nodes, adjacency in batches(values, order, endpoints, self.params):
                _, embedding = self.net(torch.from_numpy(nodes).to(device), torch.from_numpy(adjacency).to(device))
                output[end] = embedding.cpu().numpy()
        return output

    def predict_proba(self, frame):
        import torch
        order, endpoints = window_endpoints(frame, int(self.params.get('window', 128)))
        values = (price_returns(frame) - self.mean) / self.scale
        output = np.full(len(frame), np.nan)
        if self.boost is not None:
            embeddings = self.embed(frame)
            valid = np.isfinite(embeddings).all(axis=1)
            if valid.any():
                joined = frame.loc[valid, self.features].copy()
                for i in range(embeddings.shape[1]):
                    joined[f'gcn_embedding_{i}'] = embeddings[valid, i]
                output[valid] = self.boost.predict_proba(joined)[:, 1]
            return output
        self.net.eval()
        device = next(self.net.parameters()).device
        with torch.no_grad():
            for end, nodes, adjacency in batches(values, order, endpoints, self.params):
                logits, _ = self.net(torch.from_numpy(nodes).to(device), torch.from_numpy(adjacency).to(device))
                output[end] = expit(logits.cpu().numpy())
        return output

    def save(self, path):
        import torch
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        torch.save(self.net.state_dict(), path / 'encoder.pt')
        files = {'encoder.pt': sha256(path / 'encoder.pt')}
        if self.boost is not None:
            self.boost.save_model(str(path / 'boost.cbm'))
            files['boost.cbm'] = sha256(path / 'boost.cbm')
        payload = {'format_version': 1, 'params': {k: v for k, v in self.params.items() if k not in ('runtime', 'events_path')},
                   'mean': self.mean, 'scale': self.scale, 'provenance': self.provenance, 'features': self.features,
                   'files': files, 'encoder_sha256': files['encoder.pt']}
        save_json(path / 'graph.json', {**payload, 'manifest_sha256': object_hash(payload)})


def load_graph(path, *, device=None):
    import torch
    path = Path(path)
    value = json.loads((path / 'graph.json').read_text(encoding='utf-8'))
    digest = value.pop('manifest_sha256')
    if object_hash(value) != digest or value['format_version'] != 1:
        raise ValueError('graph manifest hash/version mismatch')
    for name, digest in value['files'].items():
        if Path(name).name != name or sha256(path / name) != digest:
            raise ValueError('graph native state hash/path mismatch')
    net = network(value['params'].get('embedding_dim', 32))
    net.load_state_dict(torch.load(path / 'encoder.pt', map_location='cpu', weights_only=True))
    target_device = device or value['params'].get('device', 'cpu')
    if target_device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('saved CUDA inference requested but unavailable; request device=cpu explicitly')
    net = net.to(target_device).eval()
    model = GraphModel(value['params'], value['mean'], value['scale'], net, value['provenance'], features=value['features'])
    if 'boost.cbm' in value['files']:
        from catboost import CatBoostClassifier
        model.boost = CatBoostClassifier()
        model.boost.load_model(str(path / 'boost.cbm'))
    return model


def fit_graph(train, features, horizon, params, output):
    require_remote(params.get('runtime', {}))
    import torch
    from .study_models import fit_event, training_weights
    window = int(params.get('window', 128))
    if window not in (64, 128, 256):
        raise ValueError('study graph window must be64/128/256')
    device = params.get('device', 'cpu')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('requested graph CUDA device is unavailable; no silent CPU fallback')
    torch.manual_seed(int(params.get('seed', 42)))
    torch.set_num_threads(int(params.get('threads', 4)))
    encoder_cutoff = pd.Timestamp(params.get('encoder_cutoff', params['cutoff'])) if params.get('hybrid') else pd.Timestamp(params['cutoff'])
    if encoder_cutoff >= pd.Timestamp(params['cutoff']) and params.get('hybrid'):
        raise ValueError('hybrid encoder cutoff must precede boost training cutoff')
    representation = mature_train(train, horizon, encoder_cutoff)
    order, endpoints = window_endpoints(representation, window)
    if not len(endpoints):
        raise ValueError('no mature train recurrence windows')
    ends = order[endpoints]
    labels = representation[target_column(horizon)].to_numpy(np.float32)
    if np.unique(labels[ends]).size < 2:
        raise ValueError('graph fit requires both mature classes')
    returns = price_returns(representation)
    mean, scale = float(returns.mean()), float(returns.std())
    if scale <= 0:
        raise ValueError('constant train return state')
    standardized_returns = (returns - mean) / scale
    net = network(params.get('embedding_dim', 32)).to(device)
    weights = training_weights(representation.iloc[ends], horizon, params).astype(np.float32)
    row_weights = np.zeros(len(representation), dtype=np.float32)
    row_weights[ends] = weights
    optimizer = torch.optim.Adam(net.parameters(), lr=float(params.get('learning_rate', 1e-3)), weight_decay=float(params.get('weight_decay', 1e-4)))
    losses = []
    def train_network():
        net.train()
        epochs = int(params.get('epochs', 30))
        if epochs < 1:
            raise ValueError('graph epochs must be positive')
        generator = np.random.default_rng(int(params.get('seed', 42)))
        for _ in range(epochs):
            loss_sum, count = 0., 0
            # Shuffle window indices only; windows themselves remain causal and ticker-local.
            shuffled = endpoints[generator.permutation(len(endpoints))]
            for end, nodes, adjacency in batches(standardized_returns, order, shuffled, params):
                optimizer.zero_grad()
                logits, _ = net(torch.from_numpy(nodes).to(device), torch.from_numpy(adjacency).to(device))
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.from_numpy(labels[end]).to(device), reduction='none')
                weighted = (loss * torch.from_numpy(row_weights[end]).to(device)).mean()
                if not bool(torch.isfinite(weighted)):
                    raise RuntimeError('nonfinite graph training loss')
                weighted.backward()
                optimizer.step()
                loss_sum += float(weighted.detach().cpu()) * len(end)
                count += len(end)
            losses.append(loss_sum / count)
    fit_event(params, 'rp-gcn-encoder', train_network)
    net.eval()  # Keep requested GPU for embedding/inference; reload uses same explicit device.
    encoder_identity = object_hash({k: v.detach().cpu().numpy().tolist() for k, v in net.state_dict().items()})
    provenance = {'encoder_cutoff': str(encoder_cutoff), 'encoder_identity': encoder_identity,
                  'representation_rows': len(representation), 'representation_windows': len(endpoints),
                  'embedding_schema': [f'gcn_embedding_{i}' for i in range(int(params.get('embedding_dim', 32)))],
                  'latent_basis': 'single encoder frozen before later boost segment', 'losses': losses,
                  'graph_context': 'ticker-local past window; caller provides exactly one partition'}
    model = GraphModel(params, mean, scale, net, provenance, features=list(features))
    if params.get('hybrid'):
        from catboost import CatBoostClassifier, Pool
        # New partition begins at encoder cutoff: never borrow representation-segment windows.
        boost_frame = train.loc[train.observation_time.ge(encoder_cutoff)].copy()
        embeddings = model.embed(boost_frame)
        valid = np.isfinite(embeddings).all(axis=1)
        boost_frame = boost_frame.loc[valid]
        if boost_frame.empty or boost_frame[target_column(horizon)].nunique() < 2:
            raise ValueError('no later mature hybrid boost windows')
        x = boost_frame[features].copy()
        for i, name in enumerate(provenance['embedding_schema']):
            x[name] = embeddings[valid, i]
        settings = {'iterations': 1000, 'depth': 6, 'learning_rate': .03, 'random_seed': params.get('seed', 42),
                    'thread_count': params.get('threads', 4), 'verbose': False, 'allow_writing_files': False,
                    **params.get('boost_params', {})}
        model.boost = fit_event(params, 'frozen-encoder-hybrid-boost', lambda: CatBoostClassifier(**settings).fit(
                               Pool(x, boost_frame[target_column(horizon)].to_numpy(int), weight=training_weights(boost_frame, horizon, params))))
        provenance.update(boost_first_observation=str(boost_frame.observation_time.min()), boost_rows=len(boost_frame),
                          oof_claim=False, contract='earlier-representation/later-boost; frozen same identity for subsequent temporal OOF')
    if output is not None:
        model.save(output)
    return model
