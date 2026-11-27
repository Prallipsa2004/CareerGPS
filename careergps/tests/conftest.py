from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from careergps.api.main import create_app
from careergps.config import Settings
from careergps.engine.profile import Profile
from careergps.store import Store
from tests.synth import make_synthetic_artifacts

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "artifacts"


@pytest.fixture(scope="session")
def synth_dir(tmp_path_factory) -> Path:
    return make_synthetic_artifacts(tmp_path_factory.mktemp("synth"))


@pytest.fixture(scope="session")
def store(synth_dir) -> Store:
    return Store.load(synth_dir)


@pytest.fixture()
def client(synth_dir):
    app = create_app(Settings(artifact_dir=str(synth_dir), data_dir=str(ROOT / "data"),
                              frontend_dir=str(ROOT / "nope"), rate_limit_per_min=0))
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def blank(store) -> Profile:
    return Profile.blank(store)


@pytest.fixture(scope="session")
def real_store():
    if not (REAL / "model.npz").exists():
        pytest.skip("real artifacts not built (run python -m careergps.pipeline.build)")
    return Store.load(REAL)
