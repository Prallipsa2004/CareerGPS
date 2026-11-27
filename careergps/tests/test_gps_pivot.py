import numpy as np
import pytest

from careergps.engine import gps, pivot
from careergps.engine.constraints import Constraints, allowed_mask
from careergps.engine.profile import Profile


def _codes(route):
    return [h["code"] for h in route["hops"]]


def test_route_ends_at_target_and_never_costs_more_than_direct(store):
    rng = np.random.default_rng(5)
    for _ in range(15):
        a, b = (int(x) for x in rng.choice(store.n_jobs, 2, replace=False))
        out = gps.route(store, Profile.from_job(store, a), b)
        assert out["best"]["hops"][-1]["code"] == store.codes[b]
        assert out["best"]["total_cost"] <= out["direct_cost"] + 1e-6
        assert out["saving_vs_direct"] >= -1e-9


def test_hop_costs_add_up_to_total(store, blank):
    out = gps.route(store, blank, 4)
    assert sum(h["cost"] for h in out["best"]["hops"]) == pytest.approx(out["best"]["total_cost"], rel=1e-5)


def test_excluded_jobs_never_appear(store, blank):
    first = gps.route(store, blank, 4)
    banned = {c for c in _codes(first["best"])[:-1]}
    allowed = allowed_mask(store, Constraints(exclude=banned))
    again = gps.route(store, blank, 4, allowed)
    for r in [again["best"], *again["alternatives"]]:
        assert not (set(_codes(r)[:-1]) & banned)


def test_alternatives_are_distinct_and_not_cheaper(store, blank):
    out = gps.route(store, blank, 4, alternatives=3)
    best = out["best"]["total_cost"]
    seen = {tuple(_codes(out["best"]))}
    for a in out["alternatives"]:
        assert a["total_cost"] >= best - 1e-6
        assert tuple(_codes(a)) not in seen
        seen.add(tuple(_codes(a)))


def test_constraints_filter_ability_heavy_jobs(store):
    phys = [i for i in range(store.n_features) if store.feat_kind[i] == "ability" and store.feat_group[i] == "physical"]
    mask = allowed_mask(store, Constraints(limits={"physical": 0.2}))
    for j in np.where(~mask)[0]:
        assert ((store.W[j, phys] >= 0.5) & (store.R[j, phys] > 0.2)).any()
    for j in np.where(mask)[0]:
        assert not ((store.W[j, phys] >= 0.5) & (store.R[j, phys] > 0.2)).any()


def test_constraints_validate():
    with pytest.raises(ValueError):
        Constraints(limits={"weird": 0.5}).validate()
    with pytest.raises(ValueError):
        Constraints(limits={"physical": 1.5}).validate()


def test_pivot_excludes_current_and_ranks_by_fit(store):
    cur = 3
    out = pivot.pivot(store, Profile.from_job(store, cur), current=cur, limit=10)
    assert store.codes[cur] not in [r["code"] for r in out["results"]]
    fits = [r["fit"] for r in out["results"]]
    assert fits == sorted(fits, reverse=True) and all(0 <= f <= 1 for f in fits)


def test_pivot_respects_limits(store):
    mask = allowed_mask(store, Constraints(limits={"physical": 0.2}))
    out = pivot.pivot(store, Profile.from_job(store, 3), mask, current=3, limit=50)
    ok = {store.codes[i] for i in np.where(mask)[0]}
    assert {r["code"] for r in out["results"]} <= ok


def test_alignment_prefers_jobs_that_lean_on_your_strengths(store):
    j = 3
    p = Profile.from_job(store, j)
    a = pivot.alignment_all(store, p.level, p.assessed_mask())
    assert a[j] == pytest.approx(1.0, abs=1e-3) or a[j] == a.max()
    assert a.min() >= 0 and a.max() <= 1.0 + 1e-6


def test_fit_is_zero_when_alignment_is_zero():
    m = np.array([0.9, 0.9])
    a = np.array([0.0, 0.8])
    f = pivot.fit_score(m, a)
    assert f[0] == 0 and 0 < f[1] < 0.9
