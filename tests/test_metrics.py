import numpy as np
import pytest

from test_task.metrics import compute_metrics, cross_entropy, mean_interval_score


def test_interval_score_hand_computed():
    # log space: y=0, interval [-1, 1] -> width 2, no penalty
    assert mean_interval_score([0.0], [-1.0], [1.0]) == pytest.approx(2.0)
    # y=2 above upper=1 by 1 -> width 2 + 20*1
    assert mean_interval_score([2.0], [-1.0], [1.0]) == pytest.approx(22.0)
    # y=-3 below lower=-1 by 2 -> width 2 + 20*2
    assert mean_interval_score([-3.0], [-1.0], [1.0]) == pytest.approx(42.0)


def test_compute_metrics_takes_logs():
    y = np.array([10.0, 100.0])
    m = compute_metrics(y, y * 2, y / np.e, y * np.e, [0, 1], [0.5, 0.5])
    assert m["coverage"] == 1.0
    assert m["width"] == pytest.approx(2.0)
    assert m["mis"] == pytest.approx(2.0)
    assert m["gmfe"] == pytest.approx(2.0)
    assert m["cross_entropy"] == pytest.approx(np.log(2))


def test_interval_score_minimised_at_true_quantiles():
    rng = np.random.default_rng(0)
    y = rng.normal(size=200_000)
    z = 1.6448536269514722
    best = mean_interval_score(y, -z, z)
    for s in (0.8, 0.9, 1.1, 1.2):
        assert mean_interval_score(y, -z * s, z * s) > best


def test_cross_entropy_clips_extremes():
    assert np.isfinite(cross_entropy([1, 0], [0.0, 1.0]))


def test_ce_optional():
    m = compute_metrics([1.0], [1.0], [0.5], [2.0])
    assert m["cross_entropy"] is None
