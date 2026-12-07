import numpy as np
import pytest

from qpipe.costs import (
    Prices,
    Stage1Model,
    breakeven_penalty,
    stage1_economics,
    stage2_unit_costs,
    train_usd_per_mtok,
)
from qpipe.judge import MockJudge, bootstrap_kappa, choose_threshold, cohen_kappa, position_bias
from qpipe.scaling import effective_gain, fit_loss_curve


def test_kappa_known_values():
    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert cohen_kappa([1, 1, 0, 0], [0, 0, 1, 1]) == -1.0
    assert abs(cohen_kappa([1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 1, 1, 0, 0])) < 1e-9


def test_threshold_prefers_precision_when_fp_is_expensive():
    scores = [0.9, 0.8, 0.7, 0.6, 0.4, 0.3]
    labels = [1, 1, 0, 0, 1, 0]
    t_cheap, _ = choose_threshold(scores, labels, fp_cost=1, fn_cost=1)
    t_strict, _ = choose_threshold(scores, labels, fp_cost=20, fn_cost=1)
    assert t_strict >= t_cheap


def test_bootstrap_kappa_brackets_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = np.where(rng.random(300) < 0.8, y, 1 - y)
    mean, lo, hi = bootstrap_kappa(y, p, n_boot=200)
    assert lo <= mean <= hi


def test_mock_judge_position_bias_is_measurable():
    judge = MockJudge(position_bias=0.9, noise=0.2)
    traces = [
        {"trace_id": str(i), "quality": 0.5, "cot": "some reasoning " * 20 + str(i), "answer": str(i)}
        for i in range(60)
    ]
    pairs = [(traces[i], traces[i + 1]) for i in range(0, 40, 2)]
    pb = position_bias(judge, pairs)
    assert pb["n"] == 20
    assert pb["consistency"] < 1.0


def test_scaling_fit_recovers_parameters():
    d = np.array([1e6, 2e6, 4e6, 8e6, 1.6e7])
    true = (2.0, 12.0, 0.30)
    y = true[0] + true[1] * d ** (-true[2])
    fit = fit_loss_curve(d, y)
    assert abs(fit.beta - 0.30) < 0.02
    assert abs(fit.E - 2.0) < 0.02
    g = effective_gain(y[-1] + 0.05, d[-1], fit)
    assert g["effective_token_gain"] < 1.0  # worse loss = fewer effective tokens
    g2 = effective_gain(y[-1] - 0.02, d[-1], fit)
    assert g2["effective_token_gain"] > 1.0


def test_cost_model_monotonicity():
    p = Prices()
    m = Stage1Model(measured_mb_s_core=4.0)
    e1 = stage1_economics(p, m, tb=1)
    e2 = stage1_economics(p, m, tb=1000)
    assert 0 < e1["usd_per_tb"] < e2["total_per_tb"]
    s2 = stage2_unit_costs(p)
    assert s2["judge"] > s2["heuristic"]
    assert train_usd_per_mtok(7e9, p) > train_usd_per_mtok(1e9, p)
    assert breakeven_penalty(0.02, 0.1) == pytest.approx(0.2)
