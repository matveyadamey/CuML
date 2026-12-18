"""Derivatives, regularization and model state checks."""
import json
from pathlib import Path

import numpy as np
import pytest

from src.stage4.losses import coalesced_union, sigmoid, smooth_objective_grad, union_objective_grad
from src.stage4.models import fit_initial, load_model
from src.stage4.runtime import require_remote


def remote_runtime():
    runtime = {'authorized': True}
    try:
        require_remote(runtime)
    except RuntimeError:
        pytest.skip('model fitting requires authorization')
    return runtime


def fixture_arrays():
    x = np.array([[-2., 1.], [-1., -1.], [.5, 1.], [1., -1.], [2., .5], [3., -.5]])
    return x, np.array([0., 0., 1., 0., 1., 1.]), np.array([1., 2., 1., 3., 1., 2.])


def test_ts_stability_and_weighted_bce_gradient_matches_finite_differences():
    # Catches missing sigmoid chain rule, sum-vs-mean and double BCE weights.
    x, y, w = fixture_arrays()
    theta, b = np.array([.3, -.2]), .17
    pairs = np.array([[0, 1], [1, 2], [3, 4], [4, 5]])
    anchor = np.array([[.2, 1.], [1., -.4], [-2., .5]])
    old = np.array([.1, .7, .4])
    kwargs = dict(alpha=.08, rho=.4, gamma=.3, stability=2., anchor=anchor, p_old=old)
    loss, grad, gb, parts = smooth_objective_grad(theta, b, x, y, w, pairs, **kwargs)
    # Returned objective includes L1, while its gradient deliberately does not.
    step = 1e-6
    for k in range(2):
        delta = np.zeros(2); delta[k] = step
        plus = smooth_objective_grad(theta + delta, b, x, y, w, pairs, **kwargs)[0]
        minus = smooth_objective_grad(theta - delta, b, x, y, w, pairs, **kwargs)[0]
        numeric = (plus - minus) / (2 * step)
        assert numeric == pytest.approx(grad[k] + .08 * .4 * np.sign(theta[k]), abs=1e-7)
    plus = smooth_objective_grad(theta, b + step, x, y, w, pairs, **kwargs)[0]
    minus = smooth_objective_grad(theta, b - step, x, y, w, pairs, **kwargs)[0]
    assert (plus - minus) / (2 * step) == pytest.approx(gb, abs=1e-7)
    assert loss == pytest.approx(sum(parts.values()))
    scaled = smooth_objective_grad(theta, b, x, y, w * 11, pairs, **kwargs)
    np.testing.assert_allclose(scaled[1], grad, atol=1e-13)


def test_external_boost_union_gradient_adds_anchor_and_ts_contributions():
    # Duplicate anchor observations must add UPD, not a second BCE contribution.
    _, y, w = fixture_arrays()
    z = np.array([-.8, -.3, .1, .2, .5, .9, -.8, .2])
    pairs = np.array([[0, 1], [2, 3], [4, 5]])
    old = np.array([.8, .1])
    kwargs = dict(gamma=.2, stability=3., p_old=old)
    loss, grad, _ = union_objective_grad(z, y, w, pairs, len(y), **kwargs)
    for k in range(len(z)):
        delta = np.zeros(len(z)); delta[k] = 1e-6
        plus = union_objective_grad(z + delta, y, w, pairs, len(y), **kwargs)[0]
        minus = union_objective_grad(z - delta, y, w, pairs, len(y), **kwargs)[0]
        assert (plus - minus) / 2e-6 == pytest.approx(grad[k], abs=1e-7)
    assert np.isfinite(loss)
    np.testing.assert_allclose(sigmoid(np.array([-1000., 0., 1000.])), [0., .5, 1.])


@pytest.mark.parametrize('family', ['lr', 'cb'])
def test_actual_pretrain_update_clone_and_native_reload(family, tmp_path):
    runtime = remote_runtime()
    x, y, w = fixture_arrays()
    pairs = np.array([[0, 1], [2, 3], [4, 5]])
    params = {'alpha': .01, 'rho': .5, 'gamma': .05, 'lambda': 3., 'eta': .3,
              'pretrain_steps': 100, 'update_steps': 30, 'tol': 1e-10,
              'pretrain_trees': 5, 'update_trees': 3, 'depth': 2, 'l2_leaf_reg': 2,
              'seed': 42, 'threads': 1}
    model = fit_initial(family, x, y, w, pairs=pairs, params=params, runtime=runtime,
                        feature_names=['a', 'b'])
    before = model.logits(x).copy()
    clone = model.clone()
    result = clone.update(x, 1 - y, w, pairs=pairs, anchor=x[[0, 2, 5]], params=params, runtime=runtime)
    assert result['status'] == 'updated'
    assert result['loss_after'] < result['loss_before']
    assert result['anchor_rms_delta'] > 0
    np.testing.assert_array_equal(model.logits(x), before)
    clone.save(tmp_path / family)
    loaded = load_model(tmp_path / family)
    np.testing.assert_allclose(loaded.logits(x), clone.logits(x), atol=1e-12, rtol=0)
    np.testing.assert_allclose(loaded.predict_proba(x), sigmoid(clone.logits(x)), atol=1e-12)
    assert loaded.feature_names == ['a', 'b']


def test_union_coalesces_shared_row_id_and_adds_both_objective_roles():
    x = np.array([[1., 2.], [3., 4.]])
    anchor = np.array([[3., 4.], [5., 6.]])
    union, data, anchors = coalesced_union(x, anchor, ['a', 'b'], ['b', 'c'])
    np.testing.assert_array_equal(union, [[1., 2.], [3., 4.], [5., 6.]])
    np.testing.assert_array_equal(data, [0, 1])
    np.testing.assert_array_equal(anchors, [1, 2])
    z = np.array([-.2, .4, .7])
    options = dict(gamma=.3, stability=2., p_old=np.array([.1, .9]),
                   data_indices=data, anchor_indices=anchors)
    _, gradient, _ = union_objective_grad(z, [0., 1.], [1., 2.], [[0, 1]], 2, **options)
    for k in range(3):
        delta = np.zeros(3); delta[k] = 1e-6
        plus = union_objective_grad(z + delta, [0., 1.], [1., 2.], [[0, 1]], 2, **options)[0]
        minus = union_objective_grad(z - delta, [0., 1.], [1., 2.], [[0, 1]], 2, **options)[0]
        assert (plus - minus) / 2e-6 == pytest.approx(gradient[k], abs=1e-7)
    with pytest.raises(ValueError, match='different frozen predictors'):
        coalesced_union(x, anchor + 1, ['a', 'b'], ['b', 'c'])


@pytest.mark.parametrize('family', ['lr', 'cb'])
def test_penalties_change_real_multistep_updates_and_anchor_drift(family):
    runtime = remote_runtime()
    x, y, w = fixture_arrays()
    pairs = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]])
    base_params = {'alpha': .001, 'rho': .5, 'gamma': 0., 'lambda': .001, 'eta': .3,
                   'pretrain_steps': 100, 'update_steps': 30, 'tol': 0.,
                   'pretrain_trees': 5, 'update_trees': 10, 'depth': 2, 'threads': 1}
    base = fit_initial(family, x, y, w, pairs=pairs, params=base_params, runtime=runtime)
    low, high, smooth = base.clone(), base.clone(), base.clone()
    low_result = low.update(x, 1-y, w, pairs=pairs, anchor=x, params=base_params, runtime=runtime)
    high_result = high.update(x, 1-y, w, pairs=pairs, anchor=x,
                              params={**base_params, 'lambda': 1000.}, runtime=runtime)
    smooth.update(x, 1-y, w, pairs=pairs, anchor=x,
                  params={**base_params, 'gamma': 3.}, runtime=runtime)
    assert low_result['accepted_steps'] > 1
    assert high_result['anchor_rms_delta'] < low_result['anchor_rms_delta']
    assert not np.allclose(high.logits(x), low.logits(x), atol=1e-8)
    assert not np.allclose(smooth.logits(x), low.logits(x), atol=1e-8)


def test_guard_rejects_unasserted_fit_before_any_optimizer():
    x, y, w = fixture_arrays()
    with pytest.raises(RuntimeError, match='remote'):
        fit_initial('lr', x, y, w, pairs=np.empty((0, 2), dtype=int), params={}, runtime={})


@pytest.mark.parametrize('family', ['lr', 'cb'])
def test_v2_online_step_is_not_pretrain_step_and_individual_members_are_independent(family):
    runtime = remote_runtime()
    x, y, w = fixture_arrays()
    pairs = np.array([[0, 1], [1, 2], [3, 4], [4, 5]])
    parameters = {'alpha': .001, 'rho': .5, 'gamma': .01, 'lambda': 1.,
        'eta_start': .2, 'eta_online': .0001, 'pretrain_steps': 10, 'update_steps': 2,
        'pretrain_trees': 2, 'update_trees': 2, 'depth': 2, 'threads': 1, 'tol': 0.}
    first = fit_initial(family, x, y, w, pairs=pairs, params=parameters, runtime=runtime)
    second = fit_initial(family, x, y, w, pairs=pairs,
                         params={**parameters, 'alpha': .1, 'gamma': .2}, runtime=runtime)
    assert first.params != second.params
    before = first.logits(x).copy()
    result = second.update(x, 1-y, w, pairs=pairs, anchor=x,
                           params=parameters, runtime=runtime)
    assert all(step <= .0001 for step in result['step_sizes'])
    np.testing.assert_array_equal(first.logits(x), before)
    if family == 'cb':
        assert first.trees is not second.trees


def test_proximal_l1_shrinks_an_irrelevant_coefficient_to_exact_zero():
    runtime = remote_runtime()
    x = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    model = fit_initial('lr', x, np.array([0., 0., 1., 1.]), np.ones(4),
                        pairs=np.empty((0, 2), dtype=int),
                        params={'alpha': .1, 'rho': 1., 'pretrain_steps': 100, 'eta': 1., 'tol': 1e-10}, runtime=runtime)
    assert model.theta[1] == 0.
    assert model.theta[0] > 0


def test_reference_elastic_net_without_ts_or_upd():
    """R21: independent 1D KKT root checks L1/L2 scale and unpenalized bias."""
    runtime = remote_runtime()
    # Symmetric balanced data: P(y=1|x=+1)=.75, P(y=1|x=-1)=.25.
    # At bias=0, BCE derivative in theta is sigmoid(theta)-.75.
    x = np.array([[-1.]] * 4 + [[1.]] * 4)
    y = np.array([0., 0., 0., 1., 0., 1., 1., 1.])
    weights = np.array([1., 2., 3., 2., 2., 1., 2., 3.])
    # Each x group has equal weight8 and weighted positive shares .25/.75.
    alpha, rho = .12, .4
    low, high = 0., 4.
    for _ in range(100):
        midpoint = (low + high) / 2
        residual = 1. / (1. + np.exp(-midpoint)) - .75 + alpha * (
            rho + (1 - rho) * midpoint)
        if residual > 0:
            high = midpoint
        else:
            low = midpoint
    expected_theta = (low + high) / 2
    params = {'alpha': alpha, 'rho': rho, 'gamma': 0., 'lambda': 0.,
              'eta_start': 1., 'pretrain_steps': 3000, 'tol': 1e-14}
    pairs = np.empty((0, 2), dtype=np.int64)
    model = fit_initial('lr', x, y, weights, pairs=pairs, params=params, runtime=runtime)
    np.testing.assert_allclose(model.theta, [expected_theta], atol=2e-6, rtol=0)
    assert model.bias == pytest.approx(0., abs=2e-6)
    assert model.theta[0] > 0
    scaled = fit_initial('lr', x, y, weights * 19., pairs=pairs,
                         params=params, runtime=runtime)
    np.testing.assert_allclose(scaled.theta, model.theta, atol=1e-10, rtol=0)
    assert scaled.bias == pytest.approx(model.bias, abs=1e-10)
    # Duplicating observations must not change normalized BCE/Elastic Net scale.
    repeated = fit_initial('lr', np.tile(x, (2, 1)), np.tile(y, 2), np.tile(weights, 2),
                           pairs=pairs, params=params, runtime=runtime)
    np.testing.assert_allclose(repeated.theta, [expected_theta], atol=2e-6, rtol=0)
    assert repeated.bias == pytest.approx(0., abs=2e-6)


def test_external_leaf_l2_effect_and_margin():
    """R23: leaf regularization changes a real weak learner; raw sum is exact."""
    runtime = remote_runtime()
    x = np.arange(-8., 8.).reshape(-1, 1)
    y = (x[:, 0] > 0).astype(float)
    weights = np.ones(len(x))
    params = {'gamma': 0., 'lambda': 0., 'eta_start': .05,
              'pretrain_trees': 1, 'depth': 1, 'threads': 1, 'seed': 42, 'tol': 0.}
    pairs = np.empty((0, 2), dtype=np.int64)
    low = fit_initial('cb', x, y, weights, pairs=pairs,
                      params={**params, 'l2_leaf_reg': .01}, runtime=runtime)
    high = fit_initial('cb', x, y, weights, pairs=pairs,
                       params={**params, 'l2_leaf_reg': 100.}, runtime=runtime)
    assert len(low.trees) == len(high.trees) == 1
    low_leaf = np.asarray(low.trees[0].get_leaf_values(), dtype=float)
    high_leaf = np.asarray(high.trees[0].get_leaf_values(), dtype=float)
    assert np.linalg.norm(high_leaf) < np.linalg.norm(low_leaf)
    assert low.etas[0] == high.etas[0] == .05
    for model in (low, high):
        native = np.asarray(model.trees[0].predict(x, thread_count=1), dtype=float)
        explicit_margin = model.bias + model.etas[0] * native
        np.testing.assert_allclose(model.logits(x), explicit_margin, atol=1e-12, rtol=0)
        np.testing.assert_allclose(model.predict_proba(x),
                                   1. / (1. + np.exp(-explicit_margin)),
                                   atol=1e-12, rtol=0)
        assert model.last_diagnostics['loss_after'] < model.last_diagnostics['loss_before']
    assert np.linalg.norm(high.logits(x) - high.bias) < np.linalg.norm(low.logits(x) - low.bias)
