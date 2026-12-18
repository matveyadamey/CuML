import numpy as np
import pandas as pd
import pytest
import torch

from src.rp_experiment import (START, END, Dataset, cat_features, cohort, fit_network,
                               input_values, network_device)
from src.rp_gcn import (MARKET_FEATURES, NODES, VARIANTS, WINDOW, RecurrenceGCN,
                        adjacency, node_windows, squared_distances, thresholds)


def test_explicit_cuda_never_silently_runs_on_cpu():
    assert network_device('cpu').type == 'cpu'
    if torch.cuda.is_available():
        assert network_device('auto') == network_device('cuda')
    else:
        assert network_device('auto').type == 'cpu'
        with pytest.raises(RuntimeError, match='CUDA'):
            network_device('cuda')


@pytest.mark.parametrize('device', [
    'cpu', pytest.param('cuda', marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason='requires CUDA-enabled PyTorch and NVIDIA GPU')),
])
def test_training_and_cpu_reload_preserve_predictions_and_graphs(tmp_path, device):
    generator = torch.Generator().manual_seed(137)
    values = torch.randn(WINDOW + 75, len(MARKET_FEATURES) + 1, generator=generator)
    train = torch.arange(WINDOW - 1, WINDOW + 64)
    val = torch.arange(WINDOW + 64, len(values))
    cpu = Dataset(values, train, val, (train % 2).float(), torch.ones(len(train)),
                  pd.DataFrame(), {})
    data = cpu.to(network_device(device))
    for name in ('full', 'temporal', 'original', 'mlp'):
        case = tmp_path / name
        case.mkdir()
        losses = []
        predicted = fit_network(data, name, 2, case, lambda _, loss: losses.append(loss))
        checkpoint = torch.load(case / 'model.pt', weights_only=True)
        assert checkpoint['losses'] == losses and np.isfinite(losses).all()
        variant = VARIANTS[name]
        model = RecurrenceGCN(variant).eval()
        model.load_state_dict(checkpoint['state_dict'])
        nodes, edges = data.batch(data.val, variant, False)
        assert nodes.device.type == device
        if variant.graph:
            assert edges.device.type == device
            assert data.cutoffs[variant.multivariate].device.type == device
        with torch.inference_mode():
            replay = model(nodes.cpu(), edges.cpu() if edges is not None else None)
        np.testing.assert_allclose(replay.sigmoid().numpy(), predicted, atol=1e-5)


def test_stage3_weighted_graph_and_flat_window_are_batch_independent():
    x = torch.tensor([[[0., 1.], [0., 2.], [2., 3.], [0., 3.]], [[0., 0.]] * 4])
    d = squared_distances(x)
    graph = adjacency(d, thresholds(d), False)
    weight = np.exp(-1.)
    a = np.eye(4)
    a[0, 1] = a[1, 0] = a[1, 3] = a[3, 1] = weight
    degree = a.sum(axis=1)
    np.testing.assert_allclose(graph[0], a / np.sqrt(np.outer(degree, degree)), atol=1e-6)
    torch.testing.assert_close(graph[1], torch.full((4, 4), .25))


def test_directed_time_edges_send_only_previous_messages():
    # Only the two unit-distance pairs qualify for recurrence in either direction.
    d = squared_distances(torch.tensor([[[0.], [10.], [11.], [12.], [40.]]]))
    a = adjacency(d, thresholds(d), True)[0]
    assert a[1, 0] > 0 and a[0, 1] == 0
    assert a[4, 3] > 0 and a[3, 4] == 0
    assert a[1, 2] > 0 and a[2, 1] > 0


@pytest.mark.parametrize('horizon', ['1d', '1w'])
def test_maturity_purge_and_ticker_local_validation_windows(horizon):
    dates = pd.date_range('2022-01-01', periods=1100, freq='4h').append(
        pd.date_range(START, periods=300, freq='h'))
    f = pd.DataFrame({'ticker': np.repeat(['A', 'B'], len(dates)), 'begin': dates.append(dates)})
    f['observation_time'] = f.begin + pd.Timedelta(hours=1)
    f[f'target_dir_{horizon}'] = 1
    f[f'target_status_{horizon}'] = 'OK'
    known = f'target_known_at_{horizon}'
    f[known] = f.observation_time + pd.Timedelta(days=7)
    f.loc[1099, known] = START + pd.Timedelta(hours=1)
    f.loc[1399, known] = END + pd.Timedelta(hours=1)
    train, val = cohort(f, horizon)
    assert train[0] == 127 and 1099 not in train and 1400 not in train
    assert val[0] == 1356 and 1399 not in val and 2756 in val
    for ends in (train, val):
        starts = ends - WINDOW + 1
        np.testing.assert_array_equal(f.ticker.iloc[starts], f.ticker.iloc[ends])
        np.testing.assert_array_equal(f.observation_time.iloc[starts] < START,
                                      f.observation_time.iloc[ends] < START)


def test_features_do_not_change_return_edges_or_use_future_bars():
    rng = np.random.default_rng(42)
    n = WINDOW + 10
    f = pd.DataFrame(rng.normal(size=(n, len(MARKET_FEATURES))), columns=MARKET_FEATURES)
    f['close'] = np.arange(n) + 100.
    f['ticker'] = 'A'
    f['observation_time'] = pd.date_range('2022-12-31', periods=n, freq='h')
    fit = np.arange(24)
    f.loc[15, 'return_1h'] = np.nan
    values, stats = input_values(f, fit)
    f.loc[WINDOW:, ['close', 'volume']] = 1e9
    changed, other_stats = input_values(f, fit)
    assert stats == other_stats and values[15, 1] == 0
    ends = torch.tensor([WINDOW - 1])
    x = node_windows(values, ends, True)
    torch.testing.assert_close(x, node_windows(changed, ends, True))
    torch.testing.assert_close(x[:, :, :2], node_windows(values, ends, False))
    torch.testing.assert_close(x[0, -1, 1:], values[WINDOW - 1])
    torch.testing.assert_close(x[0, :, 0], values[:NODES, 0])


def test_catboost_and_graph_see_same_bars_and_independent_edge_geometry():
    values = torch.arange((WINDOW + 5) * 63, dtype=torch.float32).reshape(-1, 63) / 1000
    ends = torch.tensor([WINDOW + 2, WINDOW - 1])
    data = Dataset(values, ends, ends, torch.ones(2), torch.ones(2), pd.DataFrame(), {})
    data.cutoffs = {key: torch.empty((len(values), 1, 1)) for key in (True, False)}
    nodes, a = data.batch(ends, VARIANTS['multivariate'], True)
    full = cat_features(data, ends, True)
    np.testing.assert_allclose(full[:, :WINDOW], cat_features(data, ends, False))
    np.testing.assert_allclose(full[:, WINDOW:WINDOW+62], nodes[:, -1, 2:])
    np.testing.assert_allclose(full[:, WINDOW+62:], nodes[:, :, 2:].mean(1), rtol=1e-6)
    values[:, -1] *= 100
    _, b = data.batch(ends, VARIANTS['multivariate'], True)
    torch.testing.assert_close(a, b)
    values[10, 1] += 100
    _, c = data.batch(ends, VARIANTS['multivariate'], True)
    assert not torch.allclose(a, c)


def test_last_readout_retains_order_and_mlp_has_no_message_passing():
    x = torch.zeros(1, 3, 64)
    x[0, -1, 0] = 1.
    identity = torch.eye(3).unsqueeze(0)
    for name in ('multivariate', 'last_mean', 'mlp'):
        model = RecurrenceGCN(VARIANTS[name]).eval()
        edges = None if name == 'mlp' else identity
        with torch.no_grad():
            for layer in (model.conv1, model.conv2, model.head):
                layer.weight.fill_(.1)
                layer.bias.zero_()
            diff = model(x, edges) - model(x.flip(1), edges)
            if name == 'multivariate':
                assert diff.item() == 0
            else:
                assert diff.item() > 0
