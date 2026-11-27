import logging
from pathlib import Path

from fastapi.testclient import TestClient

from careergps.api.main import create_app
from careergps.config import Settings

ROOT = Path(__file__).resolve().parents[1]
RESUME = "Final-year student. Intern building services in Python with Git and Docker, wrote SQL queries daily."


def body(client, target="00-0004.00", entries=None, **extra):
    return {"profile": {"entries": entries or {}}, "target": target, **extra}


def test_health_meta_features_map(client):
    assert client.get("/api/health").json() == {"status": "ok"}
    m = client.get("/api/meta").json()
    assert m["counts"]["jobs"] == 40 and "O*NET" in m["attribution"] and m["data_sha256"]
    f = client.get("/api/features").json()
    assert len(f["features"]) == m["counts"]["features"] and "ability" in f["kinds"]
    assert len(client.get("/api/map").json()["jobs"]) == 40


def test_security_headers_and_request_id(client):
    r = client.get("/api/health")
    assert r.headers["x-content-type-options"] == "nosniff" and r.headers["x-frame-options"] == "DENY"
    assert len(r.headers["x-request-id"]) == 12 and r.headers["cache-control"] == "no-store"


def test_role_search_and_detail(client):
    r = client.get("/api/roles/search", params={"q": "job 7 worker", "limit": 3}).json()["results"]
    assert r[0]["code"] == "00-0007.00" and len(r) == 3
    d = client.get("/api/roles/00-0007.00").json()
    assert d["title"] and d["requirements"]
    assert client.get("/api/roles/99-9999.99").status_code == 404
    assert client.get("/api/roles/search", params={"q": "x"}).status_code == 422


def test_analyze_plan_route_pivot_happy_path(client):
    a = client.post("/api/analyze", json=body(client)).json()
    assert 0 <= a["match"] <= 1 and "gaps" in a and "by_kind" in a
    p = client.post("/api/plan", json=body(client, steps=5)).json()
    assert len(p["steps"]) <= 5 and all("resources" in s and "search" in s for s in p["steps"])
    r = client.post("/api/route", json=body(client)).json()
    assert r["best"]["hops"][-1]["code"] == "00-0004.00" and r["best"]["total_cost"] <= r["direct_cost"] + 1e-6
    pv = client.post("/api/pivot", json={"profile": {"entries": {}}, "current": "00-0003.00", "limit": 5}).json()
    assert 0 < len(pv["results"]) <= 5 and "00-0003.00" not in [x["code"] for x in pv["results"]]


def test_pivot_starts_from_current_job_when_profile_empty(client):
    pv = client.post("/api/pivot", json={"profile": {"entries": {}}, "current": "00-0003.00"}).json()
    assert pv["from"]["code"] == "00-0003.00" and max(x["match"] for x in pv["results"]) > 0.5


def test_validation_errors_have_codes(client):
    r = client.post("/api/analyze", json=body(client, target="99-9999.99"))
    assert r.status_code == 404 and r.json()["code"] == "unknown_occupation"
    r = client.post("/api/analyze", json=body(client, entries={"nope:x": {"level": 0.5}}))
    assert r.status_code == 422 and r.json()["code"] == "invalid_profile"
    r = client.post("/api/analyze", json=body(client, entries={"essential:Feature 0": {"level": 2}}))
    assert r.status_code == 422 and r.json()["code"] == "validation_error"
    r = client.post("/api/plan", json=body(client, constraints={"limits": {"bogus": 0.2}}))
    assert r.status_code == 422 and r.json()["code"] == "validation_error"
    r = client.post("/api/plan", json=body(client, steps=999))
    assert r.status_code == 422


def test_target_is_never_filtered_out_by_constraints(client):
    r = client.post("/api/route", json=body(client, constraints={"exclude": ["00-0004.00"]}))
    assert r.status_code == 200 and r.json()["best"]["hops"][-1]["code"] == "00-0004.00"


def test_resume_text_and_file_endpoints(client):
    r = client.post("/api/profile/from-resume", json={"text": RESUME}).json()
    assert r["entries"]["tool:Python"]["source"] == "resume-tool" and r["alpha"] == 0.55
    assert client.post("/api/profile/from-resume", json={"text": "short"}).status_code == 422
    ok = client.post("/api/profile/from-resume-file", files={"file": ("cv.txt", RESUME.encode(), "text/plain")})
    assert ok.status_code == 200 and "entries" in ok.json()
    bad = client.post("/api/profile/from-resume-file", files={"file": ("cv.exe", b"x" * 50, "application/octet-stream")})
    assert bad.status_code == 415 and bad.json()["code"] == "unsupported_type"
    pdf = client.post("/api/profile/from-resume-file", files={"file": ("cv.pdf", b"%PDF-1.4 not really", "application/pdf")})
    assert pdf.status_code == 422 and pdf.json()["code"] in ("bad_pdf", "no_text")
    empty = client.post("/api/profile/from-resume-file", files={"file": ("cv.txt", b"   ", "text/plain")})
    assert empty.status_code == 422 and empty.json()["code"] == "no_text"


def test_upload_size_limit(synth_dir):
    app = create_app(Settings(artifact_dir=str(synth_dir), data_dir=str(ROOT / "data"), frontend_dir="none",
                              rate_limit_per_min=0, max_upload_bytes=1000))
    with TestClient(app) as c:
        r = c.post("/api/profile/from-resume-file", files={"file": ("cv.txt", b"a " * 2000, "text/plain")})
        assert r.status_code == 413 and r.json()["code"] == "too_large"


def test_body_size_limit(synth_dir):
    app = create_app(Settings(artifact_dir=str(synth_dir), data_dir=str(ROOT / "data"), frontend_dir="none",
                              rate_limit_per_min=0, max_body_bytes=500))
    with TestClient(app) as c:
        r = c.post("/api/profile/from-resume", json={"text": "word " * 400})
        assert r.status_code == 413 and r.json()["code"] == "too_large"


def test_rate_limit(synth_dir):
    app = create_app(Settings(artifact_dir=str(synth_dir), data_dir=str(ROOT / "data"), frontend_dir="none",
                              rate_limit_per_min=3))
    with TestClient(app) as c:
        codes = [c.get("/api/meta").status_code for _ in range(5)]
        assert codes[:3] == [200, 200, 200] and codes[3:] == [429, 429]
        assert c.get("/api/meta").headers["retry-after"]
        assert c.get("/api/health").status_code == 200


def test_quiz_endpoints(client):
    q = client.get("/api/quiz").json()
    assert len(q["areas"]) == 8 and not any("answer" in x for a in q["areas"] for x in a["questions"])
    r = client.post("/api/quiz/score", json={"answers": {"km1": 1, "km2": 2, "km3": 3}}).json()
    assert r["entries"]["knowledge:Mathematics"] == {"level": 1.0, "source": "quiz"}
    assert client.post("/api/quiz/score", json={"answers": {"zzz": 1}}).status_code == 422


def test_resume_text_is_never_logged(client, caplog):
    marker = "ZXQ-SECRET-MARKER-9917"
    with caplog.at_level(logging.DEBUG):
        client.post("/api/profile/from-resume", json={"text": f"{RESUME} {marker}"})
    assert marker not in caplog.text
