import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from careergps.api.main import create_app
from careergps.config import Settings
from careergps.engine import gaps, gps, roi
from careergps.engine.profile import Profile
from careergps.nlp.roles import RoleModel
from careergps.recommend.recommender import Recommender

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
RAW = ROOT / "data" / "raw"

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def store(real_store):
    return real_store


@pytest.fixture(scope="module")
def client():
    if not (ART / "model.npz").exists():
        pytest.skip("artifacts not built")
    app = create_app(
        Settings(artifact_dir=str(ART), data_dir=str(ROOT / "data"), frontend_dir=str(ROOT / "nope"), rate_limit_per_min=0)
    )
    with TestClient(app) as c:
        yield c


def test_arrays_are_finite_and_in_range(store):
    for a in (store.R, store.W, store.SE):
        assert np.isfinite(a).all()
    assert store.R.min() >= 0 and store.R.max() <= 1
    assert store.W.min() >= 0 and store.W.max() <= 1
    assert store.SE.min() > 0


def test_every_job_has_real_content(store):
    assert store.n_jobs == 910
    assert len(set(store.codes)) == store.n_jobs
    for i, code in enumerate(store.codes):
        assert re.fullmatch(r"\d\d-\d{4}\.\d\d", code), code
        assert store.titles[i].strip(), code
        assert len(store.descriptions[i].strip()) > 20, code
        level_mass = float((store.R[i, : store.n_level] * store.W[i, : store.n_level]).sum())
        assert level_mass > 0, code
        assert (store.R[i, : store.n_level] > 0).sum() >= 20, code
        kinds = {store.feat_kind[f] for f in np.where(store.R[i] > 0)[0]}
        assert {"essential", "knowledge", "ability"} <= kinds, (code, kinds)


@pytest.mark.skipif(not RAW.exists(), reason="raw O*NET files not present")
def test_every_source_occupation_with_level_data_is_present(store):
    occ = pd.read_excel(RAW / "Occupation Data.xlsx")
    code_col = occ.columns[0]
    all_codes = set(occ[code_col])
    with_levels = set()
    for name in ("Essential Skills", "Transferable Skills", "Knowledge", "Abilities"):
        df = pd.read_excel(RAW / f"{name}.xlsx")
        with_levels |= set(df[df.columns[0]])
    missing = (with_levels & all_codes) - set(store.codes)
    assert not missing, sorted(missing)[:10]
    assert set(store.codes) <= all_codes
    assert len(all_codes) - len(store.codes) == store.meta["occupations_without_level_data"]


def test_features_are_consistent(store):
    assert store.n_features == 451
    assert len(set(store.feat_keys)) == store.n_features
    counts = {k: store.feat_kind.count(k) for k in set(store.feat_kind)}
    assert counts == {"essential": 10, "transfer": 25, "knowledge": 33, "ability": 52, "tool": 331}
    assert {store.feat_group[i] for i in range(store.n_features) if store.feat_kind[i] == "ability"} == {
        "cognitive", "psychomotor", "physical", "sensory",
    }
    for i, key in enumerate(store.feat_keys):
        assert key.startswith(store.feat_kind[i] + ":")
        assert store.feat_name[i].strip()
    for f in range(store.n_features):
        assert store.R[:, f].max() > 0, store.feat_keys[f]


def test_every_job_profile_scores_one_against_itself_and_analyzes(store):
    for j in range(store.n_jobs):
        p = Profile.from_job(store, j)
        assert gaps.match_one(store, p.level, j) == pytest.approx(1.0, abs=1e-6), store.codes[j]
        a = gaps.analyze(store, p, j, draws=40)
        assert 0 <= a["match_low"] <= a["match"] <= a["match_high"] <= 1.0 + 1e-9, store.codes[j]
        assert {"essential", "transfer", "knowledge", "ability"} <= set(a["by_kind"])


def test_blank_profile_analysis_and_plan_work_for_every_job(store):
    blank = Profile.blank(store)
    for j in range(store.n_jobs):
        a = gaps.analyze(store, blank, j, draws=30)
        assert a["match"] < 0.6
        assert a["assessed_share"] == 0
        assert a["gaps"], store.codes[j]
        assert all(g["expected_gap"] >= 0 and 0 <= g["p_gap"] <= 1 for g in a["gaps"])
        plan = roi.plan(store, blank, j, steps=6)
        assert plan["steps"], store.codes[j]
        assert plan["match_after"] > plan["match_before"], store.codes[j]
        assert all(s["kind"] != "ability" for s in plan["steps"])


def test_plan_reaches_ready_for_a_near_ready_profile(store):
    for j in range(0, store.n_jobs, 7):
        p = Profile.from_job(store, j)
        p.level = (p.level * 0.85).astype(np.float32)
        plan = roi.plan(store, p, j, breadth=0.0, steps=25)
        assert plan["match_after"] >= plan["match_before"]


def test_role_search_finds_every_official_title(store):
    model = RoleModel.load(ART / "role_model.joblib") if (ART / "role_model.joblib").exists() else None
    if model is None:
        pytest.skip("role model not saved")
    top1 = top5 = 0
    miss = []
    for code, title in zip(store.codes, store.titles):
        hits = [c for c, _ in model.top_k(title, 5)]
        top1 += hits[0] == code
        top5 += code in hits
        if code not in hits:
            miss.append(title)
    assert top5 / store.n_jobs >= 0.97, miss[:10]
    assert top1 / store.n_jobs >= 0.90


def test_role_detail_endpoint_for_every_job(client, store):
    for code in store.codes:
        r = client.get(f"/api/roles/{code}")
        assert r.status_code == 200, code
        body = r.json()
        assert body["code"] == code and body["requirements"], code


def test_unknown_codes_are_rejected_everywhere(client):
    assert client.get("/api/roles/99-9999.99").status_code == 404
    assert client.post("/api/profile/from-job", json={"code": "99-9999.99"}).status_code in (404, 422)
    body = {"profile": {"entries": {}}, "target": "99-9999.99"}
    for ep in ("analyze", "plan", "route"):
        assert client.post(f"/api/{ep}", json=body).status_code in (404, 422), ep


def test_bad_inputs_get_clean_errors(client):
    r = client.post("/api/analyze", json={"profile": {"entries": {"nope:Skill": {"level": 0.5}}}, "target": "15-2051.00"})
    assert r.status_code in (400, 422) and "detail" in r.json() and "code" in r.json()
    r = client.post("/api/analyze", json={"profile": {"entries": {"knowledge:Mathematics": {"level": 3}}}, "target": "15-2051.00"})
    assert r.status_code == 422
    r = client.post("/api/analyze", json={"profile": {"entries": {}}, "target": "15-2051.00", "constraints": {"limits": {"bogus": 0.5}}})
    assert r.status_code in (400, 422)
    assert client.post("/api/profile/from-resume", json={"text": "short"}).status_code == 422
    assert client.get("/api/roles/search?q=a").status_code == 422
    assert client.post("/api/plan", json={"profile": {"entries": {}}, "target": "15-2051.00", "steps": 99}).status_code == 422


def test_headers_and_request_id(client):
    r = client.get("/api/health")
    assert r.headers.get("x-content-type-options") == "nosniff"
    assert r.headers.get("x-request-id")


def test_rate_limit_and_body_limit(store):
    app = create_app(
        Settings(artifact_dir=str(ART), data_dir=str(ROOT / "data"), frontend_dir=str(ROOT / "nope"),
                 rate_limit_per_min=5, max_body_bytes=2000)
    )
    with TestClient(app) as c:
        codes = [c.get("/api/meta").status_code for _ in range(8)]
        assert 429 in codes
    app = create_app(
        Settings(artifact_dir=str(ART), data_dir=str(ROOT / "data"), frontend_dir=str(ROOT / "nope"),
                 rate_limit_per_min=0, max_body_bytes=2000)
    )
    with TestClient(app) as c:
        r = c.post("/api/profile/from-resume", json={"text": "x" * 5000})
        assert r.status_code == 413


def test_quiz_every_question_scores_and_maps_to_a_real_feature(client, store):
    bank = json.loads((ROOT / "data" / "quiz.json").read_text())["areas"]
    assert len(bank) == 8
    public = client.get("/api/quiz").json()["areas"]
    assert all("answer" not in q for a in public for q in a["questions"])
    right, wrong = {}, {}
    for a in bank:
        assert a["feature"] in store.feat_idx, a["feature"]
        assert len(a["questions"]) == 3
        for q in a["questions"]:
            assert 0 <= q["answer"] < len(q["options"])
            right[q["id"]] = q["answer"]
            wrong[q["id"]] = (q["answer"] + 1) % len(q["options"])
    top = client.post("/api/quiz/score", json={"answers": right}).json()
    low = client.post("/api/quiz/score", json={"answers": wrong}).json()
    assert all(e["level"] > 0.8 for e in top["entries"].values()), top
    assert all(e["level"] == 0 for e in low["entries"].values()), low
    assert all(e["source"] == "quiz" for e in top["entries"].values())
    assert client.post("/api/quiz/score", json={"answers": {"zzz": 1}}).status_code in (200, 400, 422)


def test_resume_text_inference_for_many_roles(client):
    cases = {
        "Registered nurse with 6 years on a surgical ward, administered medications and monitored vitals.": "29",
        "Software engineer building Python and Java backend services, REST APIs and unit tests on AWS.": "15",
        "Electrician installing wiring, reading blueprints and following the national electrical code.": "47",
        "Accountant preparing financial statements, audits and tax returns in QuickBooks and Excel.": "13",
        "High school teacher designing lesson plans, grading assessments and tutoring students.": "25",
    }
    for text, family in cases.items():
        r = client.post("/api/profile/from-resume", json={"text": text})
        assert r.status_code == 200
        body = r.json()
        assert body["entries"], text
        assert body["top_roles"][0]["code"].startswith(family), (text, body["top_roles"][:2])
        assert all(0 <= e["level"] <= 1 for e in body["entries"].values())


def test_resume_file_upload_txt_and_pdf(client):
    txt = b"Registered nurse with 6 years on a surgical ward administering medications, monitoring vitals, patient education."
    r = client.post("/api/profile/from-resume-file", files={"file": ("cv.txt", io.BytesIO(txt), "text/plain")})
    assert r.status_code == 200 and r.json()["top_roles"][0]["code"].startswith("29")
    reportlab = pytest.importorskip("reportlab.pdfgen.canvas")
    buf = io.BytesIO()
    c = reportlab.Canvas(buf)
    c.drawString(72, 750, "Electrician installing wiring and reading blueprints following the national electrical code.")
    c.save()
    r = client.post("/api/profile/from-resume-file", files={"file": ("cv.pdf", io.BytesIO(buf.getvalue()), "application/pdf")})
    assert r.status_code == 200 and r.json()["top_roles"][0]["code"].startswith("47")
    r = client.post("/api/profile/from-resume-file", files={"file": ("cv.exe", io.BytesIO(b"MZ"), "application/octet-stream")})
    assert r.status_code in (400, 415, 422)
    r = client.post("/api/profile/from-resume-file", files={"file": ("cv.pdf", io.BytesIO(b"not a pdf"), "application/pdf")})
    assert r.status_code in (400, 422)


def test_from_job_analyze_plan_route_pivot_for_sampled_jobs(client, store):
    rng = np.random.default_rng(5)
    for j in rng.choice(store.n_jobs, 40, replace=False):
        code = store.codes[int(j)]
        prof = client.post("/api/profile/from-job", json={"code": code}).json()
        assert len(prof["entries"]) == store.n_features
        target = store.codes[int(rng.integers(store.n_jobs))]
        body = {"profile": prof, "target": target}
        a = client.post("/api/analyze", json=body)
        p = client.post("/api/plan", json=body)
        r = client.post("/api/route", json=body)
        v = client.post("/api/pivot", json={"profile": prof, "current": code})
        assert (a.status_code, p.status_code, r.status_code, v.status_code) == (200, 200, 200, 200), (code, target)
        route = r.json()
        assert route["best"]["total_cost"] <= route["direct_cost"] + 1e-6
        assert route["best"]["hops"][-1]["code"] == target
        results = v.json()["results"]
        assert results and all(x["code"] != code for x in results)
        assert [x["fit"] for x in results] == sorted((x["fit"] for x in results), reverse=True)


def test_pivot_without_current_job_and_with_limits(client, store):
    prof = client.post("/api/profile/from-job", json={"code": "29-1141.00"}).json()
    free = client.post("/api/pivot", json={"profile": prof, "limit": 50}).json()
    capped = client.post(
        "/api/pivot",
        json={"profile": prof, "limit": 50, "constraints": {"limits": {"physical": 0.1, "sensory": 0.1}}},
    ).json()
    assert free["results"] and capped["results"]
    assert capped["allowed_jobs"] < free["allowed_jobs"]
    explicit = client.post(
        "/api/analyze",
        json={"profile": prof, "target": "47-2111.00", "constraints": {"limits": {"physical": 0.0}}},
    )
    assert explicit.status_code == 200


def test_every_feature_has_learning_links(store):
    syn = json.loads((ROOT / "data" / "synonyms.json").read_text())
    rec = Recommender(ROOT / "data" / "resources.json", syn)
    trainable = [i for i in range(store.n_features) if store.trainable[i]]
    no_catalogue = 0
    uncovered = []
    for i in trainable:
        out = rec.for_feature(store.feat_keys[i], store.feat_name[i])
        assert out["search"], store.feat_keys[i]
        for s in out["search"]:
            assert s["url"].startswith("https://") and " " not in s["url"]
        if not out["resources"]:
            no_catalogue += 1
            if store.feat_kind[i] != "tool":
                uncovered.append(store.feat_name[i])
    assert not uncovered, uncovered
    assert no_catalogue / len(trainable) < 0.75


def test_catalogue_entries_are_well_formed():
    items = json.loads((ROOT / "data" / "resources.json").read_text())["items"]
    seen = set()
    for it in items:
        assert it["type"] in {"course", "certification", "project", "book", "tutorial", "practice"}, it
        assert it["title"].strip() and it["provider"].strip() and it["tags"], it
        assert it["level"] in {"beginner", "intermediate", "advanced"}, it
        assert not it["url"] or it["url"].startswith("https://"), it
        assert it["title"] not in seen
        seen.add(it["title"])


def test_route_from_every_job_to_a_fixed_target_never_beats_itself(store):
    target = store.code_idx["15-2051.00"]
    for j in range(0, store.n_jobs, 9):
        out = gps.route(store, Profile.from_job(store, j), target)
        assert out["best"]["total_cost"] <= out["direct_cost"] + 1e-6
        assert out["best"]["hops"][-1]["code"] == store.codes[target]


def test_map_covers_every_job(client, store):
    jobs = client.get("/api/map").json()["jobs"]
    assert [j["code"] for j in jobs] == store.codes
    xs = np.array([[j["x"], j["y"]] for j in jobs])
    assert np.isfinite(xs).all() and xs.std(axis=0).min() > 0.1


def test_meta_and_features_endpoints(client):
    meta = client.get("/api/meta").json()
    assert meta["counts"]["jobs"] == 910 and meta["counts"]["features"] == 451
    assert "CC BY 4.0" in meta["attribution"]
    feats = client.get("/api/features").json()
    assert len(feats["features"]) == 451


PIVOT_CASES = [
    (
        "B.Tech Computer Science student. C, C++, Python, Linux, operating systems, kernel development, assembly, Git, "
        "data structures and algorithms. Wrote a toy operating system kernel in C with a bootloader and memory manager.",
        {"15", "17"},
    ),
    ("Registered nurse with 6 years on a surgical ward. Administered medications, monitored patient vitals, educated patients.", {"29", "31"}),
    ("Accountant with 5 years in audit and tax. Prepared financial statements, reconciled accounts, QuickBooks and Excel.", {"13", "11"}),
    ("Automotive technician: diagnosed engine faults with scan tools, brake and transmission repair.", {"49", "51", "47"}),
    ("High school mathematics teacher for 8 years. Lesson plans, grading, tutoring, parent communication.", {"25", "21"}),
    ("Data analyst skilled in SQL, Python, Tableau, Excel and statistics. Built dashboards and ran A/B tests.", {"15", "13", "19"}),
    ("Digital marketing executive. Google Ads, SEO, content calendars, Google Analytics, Mailchimp, copywriting.", {"11", "13", "41", "27"}),
]
NEVER_FOR_PROFESSIONALS = ("Shampooers", "Dishwashers", "Ushers", "Childcare Workers", "Fast Food", "Manicurists")


@pytest.mark.parametrize("text,families", PIVOT_CASES)
def test_pivot_from_a_resume_suggests_sensible_jobs(client, text, families):
    prof = client.post("/api/profile/from-resume", json={"text": text}).json()
    results = client.post("/api/pivot", json={"profile": prof, "limit": 8}).json()["results"]
    in_family = [r for r in results if r["code"][:2] in families]
    assert len(in_family) >= 6, [(r["title"], r["code"]) for r in results]
    for r in results:
        assert not r["title"].startswith(NEVER_FOR_PROFESSIONALS), r["title"]
