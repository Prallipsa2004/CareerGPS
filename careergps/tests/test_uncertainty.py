import numpy as np
import pytest

from careergps.engine.uncertainty import expected_shortfall, label_gap, prob_gap_real


def test_expected_shortfall_matches_monte_carlo():
    rng = np.random.default_rng(0)
    r, s, sigma = 0.6, 0.5, 0.15
    draws = rng.normal(r, sigma, 400_000)
    mc = np.maximum(0.0, draws - s).mean()
    assert expected_shortfall(np.array(r), np.array(s), np.array(sigma)) == pytest.approx(mc, abs=2e-3)


def test_zero_sigma_limit_is_plain_shortfall():
    assert float(expected_shortfall(np.array(0.7), np.array(0.4), np.array(1e-9))) == pytest.approx(0.3, abs=1e-6)
    assert float(expected_shortfall(np.array(0.2), np.array(0.4), np.array(1e-9))) == pytest.approx(0.0, abs=1e-6)


def test_probability_rises_with_gap_and_falls_with_noise():
    s, sigma = np.array(0.3), np.array(0.1)
    ps = [float(prob_gap_real(np.array(r), s, sigma)) for r in (0.3, 0.4, 0.5, 0.7)]
    assert ps == sorted(ps) and ps[0] == pytest.approx(0.5)
    assert prob_gap_real(np.array(0.5), s, np.array(0.5)) < prob_gap_real(np.array(0.5), s, np.array(0.05))


def test_labels():
    assert label_gap(0.95, "manual") == "confirmed"
    assert label_gap(0.70, "manual") == "likely"
    assert label_gap(0.30, "manual") == "uncertain"
    assert label_gap(0.99, "unassessed") == "unassessed"
