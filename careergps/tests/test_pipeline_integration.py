from pathlib import Path

import numpy as np
import pytest

from careergps.engine import gaps, gps, roi
from careergps.engine.profile import Profile

pytestmark = pytest.mark.integration
REAL = Path(__file__).resolve().parents[1] / "artifacts"


def test_matrices_are_clean(real_store):
    s = real_store
    assert s.n_jobs == 910 and s.R.shape == s.W.shape == s.SE.shape == (910, s.n_features)
    for m in (s.R, s.W, s.SE):
        assert np.isfinite(m).all()
    assert s.R.min() >= 0 and s.R.max() <= 1 and s.W.min() >= 0 and s.W.max() <= 1 and s.SE.min() > 0


def test_tool_block_is_capped(real_store):
    s = real_store
    tool = np.array([k == "tool" for k in s.feat_kind])
    mass = s.R * s.W
    share = mass[:, tool].sum(1) / np.maximum(mass.sum(1), 1e-9)
    assert share.max() <= 0.2 + 1e-4


def test_meta_traceability(real_store):
    m = real_store.meta
    assert len(m["data_sha256"]) == 64 and m["counts"]["level_features"] == 120
    assert m["occupations_without_level_data"] == m["occupations_in_source"] - 910


def test_real_perfect_profile_and_known_jobs(real_store):
    s = real_store
    ds = s.job("15-2051.00")
    assert s.titles[ds] == "Data Scientists"
    assert gaps.match_one(s, Profile.from_job(s, ds).level, ds) == pytest.approx(1.0)
    nurse = Profile.from_job(s, s.job("29-1141.00"))
    r = roi.plan(s, nurse, ds)
    assert r["match_after"] > r["match_before"]
    g = gps.route(s, nurse, ds)
    assert g["best"]["total_cost"] <= g["direct_cost"] + 1e-6


def test_role_model_finds_known_titles():
    if not (REAL / "role_model.joblib").exists():
        pytest.skip("role model not built")
    from careergps.nlp.roles import RoleModel
    rm = RoleModel.load(REAL / "role_model.joblib")
    assert rm.top_k("data scientist", 1)[0][0] == "15-2051.00"
    assert rm.top_k("registered nurse", 3)[0][0] == "29-1141.00"
    assert "15-2051.00" in [c for c, _ in rm.top_k("data scientst", 3)]
