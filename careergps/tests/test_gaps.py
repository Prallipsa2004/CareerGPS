import numpy as np
import pytest

from careergps.engine import gaps
from careergps.engine.profile import Profile


def test_perfect_profile_scores_one_on_every_job(store):
    for j in range(store.n_jobs):
        assert gaps.match_one(store, Profile.from_job(store, j).level, j) == pytest.approx(1.0)


def test_empty_profile_scores_zero(store):
    zero = np.zeros(store.n_features, dtype=np.float32)
    assert gaps.match_all(store, zero) == pytest.approx(np.zeros(store.n_jobs))


def test_raising_any_skill_never_lowers_the_score(store):
    rng = np.random.default_rng(1)
    for _ in range(25):
        j = int(rng.integers(store.n_jobs))
        s = rng.uniform(0, 1, store.n_features).astype(np.float32)
        f = int(rng.integers(store.n_features))
        before = gaps.match_one(store, s, j)
        s2 = s.copy()
        s2[f] = min(1.0, s2[f] + 0.2)
        assert gaps.match_one(store, s2, j) >= before - 1e-9


def test_match_all_agrees_with_match_one(store, blank):
    all_ = gaps.match_all(store, blank.level)
    assert all_[7] == pytest.approx(gaps.match_one(store, blank.level, 7))


def test_analyze_structure_and_rules(store):
    p = Profile.blank(store)
    a = gaps.analyze(store, p, 3)
    assert 0.0 <= a["match_low"] <= a["match"] <= a["match_high"] <= 1.0
    assert all(g["trainable"] for g in a["gaps"]) and not any(f["trainable"] for f in a["fit_factors"])
    assert all(g["label"] == "unassessed" for g in a["gaps"])
    exp = [g["expected_gap"] for g in a["gaps"]]
    assert exp == sorted(exp, reverse=True)
    assert a["assessed_share"] == 0.0


def test_analyze_is_deterministic(store):
    p = Profile.from_entries(store, {"essential:Feature 0": (0.5, "manual")})
    assert gaps.analyze(store, p, 4) == gaps.analyze(store, p, 4)


def test_perfect_profile_has_no_gaps_and_interval_reaches_one(store):
    j = 5
    a = gaps.analyze(store, Profile.from_job(store, j), j)
    assert a["match"] == pytest.approx(1.0) and a["match_high"] == pytest.approx(1.0)
    assert a["gaps"] == [] and a["fit_factors"] == []


def test_profile_rejects_bad_input(store):
    with pytest.raises(ValueError):
        Profile.from_entries(store, {"nope:x": (0.5, "manual")})
    with pytest.raises(ValueError):
        Profile.from_entries(store, {"essential:Feature 0": (1.5, "manual")})
    with pytest.raises(ValueError):
        Profile.from_entries(store, {"essential:Feature 0": (0.5, "unassessed")})
