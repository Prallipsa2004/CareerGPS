import numpy as np
import pytest

from careergps.engine import baselines, roi
from careergps.engine.profile import Profile


def test_readiness_never_decreases_and_costs_positive(store, blank):
    out = roi.plan(store, blank, 2, steps=12)
    assert out["steps"], "a blank profile must produce a plan"
    m = [c["match"] for c in out["curve"]]
    assert all(b >= a - 1e-9 for a, b in zip(m, m[1:]))
    assert all(s["effort"] > 0 for s in out["steps"])
    efforts = [c["effort"] for c in out["curve"]]
    assert efforts == sorted(efforts)


def test_abilities_never_chosen(store, blank):
    out = roi.plan(store, blank, 2, steps=25)
    assert all(s["kind"] != "ability" for s in out["steps"])


def test_perfect_profile_needs_no_steps_for_the_target(store):
    j = 6
    out = roi.plan(store, Profile.from_job(store, j), j, breadth=0.0)
    assert out["steps"] == [] and out["match_after"] == pytest.approx(1.0)


def test_perfect_profile_with_breadth_only_adds_steps_for_nearby_jobs(store):
    j = 6
    out = roi.plan(store, Profile.from_job(store, j), j, breadth=0.35)
    assert out["match_before"] == pytest.approx(1.0) and out["match_after"] == pytest.approx(1.0)
    assert all(s["gain_target"] == pytest.approx(0.0, abs=1e-9) for s in out["steps"])


def test_breadth_zero_means_target_only(store, blank):
    out = roi.plan(store, blank, 2, breadth=0.0)
    assert [p["code"] for p in out["portfolio"]] == [store.codes[2]]
    out2 = roi.plan(store, blank, 2, breadth=0.35)
    assert len(out2["portfolio"]) > 1 and sum(p["weight"] for p in out2["portfolio"]) == pytest.approx(1.0)


def test_each_step_cost_matches_unit_cost(store, blank):
    out = roi.plan(store, blank, 2, steps=5)
    for s in out["steps"]:
        i = store.feat_idx[s["key"]]
        assert s["effort"] == pytest.approx(store.unit_cost[i] * (s["to_level"] - s["from_level"]), rel=1e-4)


def test_plan_beats_largest_gap_first_at_equal_effort(store):
    rng = np.random.default_rng(3)
    wins = total = 0
    worst = 0.0
    for _ in range(40):
        j = int(rng.integers(store.n_jobs))
        p = Profile.from_entries(store, {store.feat_keys[i]: (float(rng.uniform(0, 0.5)), "manual")
                                         for i in rng.choice(store.n_level, 8, replace=False)})
        plan = roi.plan(store, p, j, breadth=0.0, steps=30)
        s, sig, spent = baselines.plan_levels(store, p, plan, 20.0)
        if spent <= 0:
            continue
        ns, nsig = baselines.naive_levels(store, p, j, spent)
        ours, naive = baselines.expected_match(store, s, sig, j), baselines.expected_match(store, ns, nsig, j)
        total += 1
        wins += ours > naive + 1e-9
        worst = min(worst, ours - naive)
    assert total >= 30 and wins / total >= 0.85 and worst > -0.01


def test_zero_noise_roi_is_never_worse_than_naive(store):
    import copy
    quiet = copy.copy(store)
    quiet.SE = np.full_like(store.SE, 1e-4)
    rng = np.random.default_rng(11)
    for _ in range(25):
        j = int(rng.integers(store.n_jobs))
        p = Profile.from_entries(quiet, {quiet.feat_keys[i]: (float(rng.uniform(0, 0.5)), "manual")
                                         for i in rng.choice(quiet.n_level, 8, replace=False)})
        p.sigma[:] = 1e-4
        plan = roi.plan(quiet, p, j, breadth=0.0, steps=30)
        s, sig, spent = baselines.plan_levels(quiet, p, plan, 20.0)
        if spent <= 0:
            continue
        ns, nsig = baselines.naive_levels(quiet, p, j, spent)
        assert baselines.expected_match(quiet, s, sig, j) >= baselines.expected_match(quiet, ns, nsig, j) - 1e-6
