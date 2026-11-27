"""FastAPI application: stateless, read-only artifacts loaded once, nothing written per request.

Privacy: request bodies (resumes) are never logged and never stored. Logs hold method, path, status, latency
and a request id only.
"""
from __future__ import annotations

import io
import json
import logging
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from careergps import __version__
from careergps.api.schemas import (
    AnalyzeIn,
    FromJobIn,
    PivotIn,
    PlanIn,
    ProfileIn,
    QuizScoreIn,
    ResumeIn,
    RouteIn,
)
from careergps.assess.quiz import Quiz
from careergps.config import Settings
from careergps.constants import KINDS, LICENSE_NOTICE
from careergps.engine import gaps, gps, pivot, roi
from careergps.engine.constraints import Constraints, allowed_mask
from careergps.engine.profile import Profile
from careergps.nlp.resume import ResumeInferer
from careergps.nlp.roles import RoleModel
from careergps.recommend.recommender import Recommender
from careergps.store import Store

log = logging.getLogger("careergps.api")


class ApiError(Exception):
    def __init__(self, status: int, code: str, detail: str):
        self.status, self.code, self.detail = status, code, detail


@dataclass
class Context:
    store: Store
    roles: RoleModel
    resume: ResumeInferer
    recommender: Recommender
    quiz: Quiz


def load_context(s: Settings) -> Context:
    art, data = Path(s.artifact_dir), Path(s.data_dir)
    store = Store.load(art)
    texts = json.loads((art / "texts.json").read_text())
    synonyms = json.loads((data / "synonyms.json").read_text())
    model_path = art / "role_model.joblib"
    try:
        roles = RoleModel.load(model_path)
    except Exception as e:  # missing file or library version change: retrain from the title lists
        log.warning("role model not loadable (%s); retraining from texts.json", type(e).__name__)
        roles = RoleModel.train(texts)
    return Context(
        store=store,
        roles=roles,
        resume=ResumeInferer(store, texts, synonyms),
        recommender=Recommender(data / "resources.json", synonyms),
        quiz=Quiz(data / "quiz.json"),
    )


class RateLimiter:
    """Sliding-window limiter, in memory, per client key."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.hits: dict[str, deque] = defaultdict(deque)

    def check(self, key: str, now: float | None = None) -> float | None:
        """Return None if allowed, else seconds until the next slot."""
        if self.per_minute <= 0:
            return None
        now = time.monotonic() if now is None else now
        q = self.hits[key]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= self.per_minute:
            return max(0.0, 60 - (now - q[0]))
        q.append(now)
        if len(self.hits) > 10_000:
            for k in [k for k, v in self.hits.items() if not v or now - v[-1] > 60]:
                self.hits.pop(k, None)
        return None


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings()
    limiter = RateLimiter(cfg.rate_limit_per_min)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.ctx = load_context(cfg)
        log.info("loaded %d jobs, %d features", app.state.ctx.store.n_jobs, app.state.ctx.store.n_features)
        yield

    app = FastAPI(title="CareerGPS API", version=__version__, lifespan=lifespan,
                  description="Skill gaps with uncertainty, Skill ROI, Career GPS and Pivot mode on O*NET data.")

    if cfg.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=cfg.cors_origins, allow_methods=["GET", "POST"],
                           allow_headers=["Content-Type"])

    @app.middleware("http")
    async def guard(request: Request, call_next):
        rid = uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        path = request.url.path
        if path.startswith("/api") and path != "/api/health":
            fwd = request.headers.get("x-forwarded-for", "")
            ip = fwd.split(",")[0].strip() if (cfg.trust_proxy and fwd) else (request.client.host if request.client else "?")
            wait = limiter.check(ip)
            if wait is not None:
                return JSONResponse({"detail": "Too many requests", "code": "rate_limited"}, status_code=429,
                                    headers={"Retry-After": str(int(wait) + 1), "X-Request-Id": rid})
            cl = request.headers.get("content-length")
            if cl and cl.isdigit() and int(cl) > cfg.max_body_bytes:
                return JSONResponse({"detail": "Request body too large", "code": "too_large"}, status_code=413,
                                    headers={"X-Request-Id": rid})
        response = await call_next(request)
        response.headers["X-Request-Id"] = rid
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers.setdefault("Cache-Control", "no-store" if path.startswith("/api") else "public, max-age=300")
        log.info("%s %s %s %.0fms rid=%s", request.method, path, response.status_code,
                 (time.perf_counter() - t0) * 1000, rid)
        return response

    @app.exception_handler(ApiError)
    async def api_error(_: Request, e: ApiError):
        return JSONResponse({"detail": e.detail, "code": e.code}, status_code=e.status)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, e: RequestValidationError):
        first = e.errors()[0] if e.errors() else {}
        loc = ".".join(str(x) for x in first.get("loc", []) if x != "body")
        return JSONResponse({"detail": f"{loc}: {first.get('msg', 'invalid request')}", "code": "validation_error"},
                            status_code=422)

    def ctx() -> Context:
        c = getattr(app.state, "ctx", None)
        if c is None:
            raise ApiError(503, "not_ready", "Service is starting")
        return c

    # ---- helpers ----------------------------------------------------------------
    def job_index(c: Context, code: str) -> int:
        try:
            return c.store.job(code)
        except KeyError:
            raise ApiError(404, "unknown_occupation", f"Unknown occupation code: {code}") from None

    def resolve_profile(c: Context, p: ProfileIn) -> Profile:
        try:
            base = Profile.from_job(c.store, job_index(c, p.base_job)) if p.base_job else Profile.blank(c.store)
            user = Profile.from_entries(c.store, {k: (e.level, e.source) for k, e in p.entries.items()})
        except ValueError as e:
            raise ApiError(422, "invalid_profile", str(e)) from None
        return base.overlay(user)

    def resolve_constraints(c: Context, cin, keep: int | None = None) -> np.ndarray:
        cons = Constraints(limits=dict(cin.limits), exclude=set(cin.exclude)) if cin else None
        try:
            mask = allowed_mask(c.store, cons)
        except ValueError as e:
            raise ApiError(422, "invalid_constraints", str(e)) from None
        if keep is not None:
            mask[keep] = True                      # an explicit target is never filtered out
        return mask

    def entries_payload(c: Context, prof: Profile) -> dict:
        return prof.to_entries(c.store)

    # ---- system -------------------------------------------------------------------
    @app.get("/api/health")
    def health():
        return {"status": "ok" if getattr(app.state, "ctx", None) else "starting"}

    @app.get("/api/meta")
    def meta():
        c = ctx()
        m = c.store.meta
        return {
            "version": __version__,
            "built_at": m["built_at"],
            "data_sha256": m["data_sha256"],
            "counts": m["counts"],
            "occupations_in_source": m["occupations_in_source"],
            "occupations_without_level_data": m["occupations_without_level_data"],
            "build_stats": m["stats"],
            "attribution": LICENSE_NOTICE,
            "kinds": {k: v["label"] for k, v in KINDS.items()},
        }

    @app.get("/api/features")
    def features():
        c = ctx()
        s = c.store
        return {
            "kinds": {k: {"label": v["label"], "trainable": v["trainable"]} for k, v in KINDS.items()},
            "features": [
                {"key": s.feat_keys[i], "name": s.feat_name[i], "kind": s.feat_kind[i], "group": s.feat_group[i]}
                for i in range(s.n_features)
            ],
        }

    @app.get("/api/map")
    def occupation_map():
        s = ctx().store
        return {"jobs": [{"code": s.codes[i], "title": s.titles[i], "x": float(s.xy[i, 0]), "y": float(s.xy[i, 1])}
                         for i in range(s.n_jobs)]}

    # ---- roles --------------------------------------------------------------------
    @app.get("/api/roles/search")
    def roles_search(q: str = Query(min_length=2, max_length=100), limit: int = Query(8, ge=1, le=20)):
        c = ctx()
        hits = c.roles.top_k(q, limit)
        return {"results": [{"code": code, "title": c.store.titles[c.store.code_idx[code]], "score": score}
                            for code, score in hits if code in c.store.code_idx]}

    @app.get("/api/roles/{code}")
    def role_detail(code: str):
        c = ctx()
        j = job_index(c, code)
        return {"code": code, "title": c.store.titles[j], "description": c.store.descriptions[j],
                "requirements": c.store.top_requirements(j, 12)}

    # ---- profile inputs ------------------------------------------------------------
    def resume_response(c: Context, text: str):
        out = c.resume.infer(text)
        return {"entries": entries_payload(c, out["profile"]), "top_roles": out["top_roles"],
                "extra_tools": out["extra_tools"], "alpha": out["alpha"], "evidence": out["evidence"]}

    @app.post("/api/profile/from-resume")
    def from_resume(body: ResumeIn):
        return resume_response(ctx(), body.text)

    @app.post("/api/profile/from-resume-file")
    async def from_resume_file(file: UploadFile = File(...)):
        c = ctx()
        name = (file.filename or "").lower()
        data = await file.read(cfg.max_upload_bytes + 1)
        if len(data) > cfg.max_upload_bytes:
            raise ApiError(413, "too_large", f"File is larger than {cfg.max_upload_bytes // 1_000_000} MB")
        if name.endswith(".pdf") or data[:5] == b"%PDF-":
            try:
                reader = PdfReader(io.BytesIO(data))
                if reader.is_encrypted:
                    raise ApiError(422, "encrypted_pdf", "Password-protected PDFs are not supported")
                text = "\n".join((pg.extract_text() or "") for pg in reader.pages[:30])
            except (PdfReadError, ValueError, KeyError, OSError):
                raise ApiError(422, "bad_pdf", "Could not read this PDF") from None
        elif name.endswith(".txt"):
            text = data.decode("utf-8", errors="ignore")
        else:
            raise ApiError(415, "unsupported_type", "Upload a .pdf or .txt file")
        text = text.strip()
        if len(text) < 20:
            raise ApiError(422, "no_text", "No readable text found (scanned PDF?). Paste the text instead.")
        return resume_response(c, text)

    @app.post("/api/profile/from-job")
    def from_job(body: FromJobIn):
        c = ctx()
        return {"entries": entries_payload(c, Profile.from_job(c.store, job_index(c, body.code)))}

    @app.get("/api/quiz")
    def quiz_bank():
        return {"areas": ctx().quiz.public(), "scoring": "difficulty-weighted, guessing-corrected"}

    @app.post("/api/quiz/score")
    def quiz_score(body: QuizScoreIn):
        c = ctx()
        try:
            rows = c.quiz.score(body.answers)
        except ValueError as e:
            raise ApiError(422, "invalid_answers", str(e)) from None
        return {"areas": rows,
                "entries": {r["feature"]: {"level": r["level"], "source": "quiz"} for r in rows}}

    # ---- analysis -------------------------------------------------------------------
    @app.post("/api/analyze")
    def analyze(body: AnalyzeIn):
        c = ctx()
        j = job_index(c, body.target)
        return gaps.analyze(c.store, resolve_profile(c, body.profile), j)

    @app.post("/api/plan")
    def plan(body: PlanIn):
        c = ctx()
        j = job_index(c, body.target)
        prof = resolve_profile(c, body.profile)
        allowed = resolve_constraints(c, body.constraints, keep=j)
        out = roi.plan(c.store, prof, j, allowed, steps=body.steps, breadth=body.breadth)
        for st in out["steps"]:
            st.update(c.recommender.for_feature(st["key"], st["name"]))
        return out

    @app.post("/api/route")
    def route(body: RouteIn):
        c = ctx()
        j = job_index(c, body.target)
        prof = resolve_profile(c, body.profile)
        allowed = resolve_constraints(c, body.constraints, keep=j)
        return gps.route(c.store, prof, j, allowed, alternatives=body.alternatives)

    @app.post("/api/pivot")
    def pivot_route(body: PivotIn):
        c = ctx()
        cur = job_index(c, body.current) if body.current else None
        if cur is not None and not body.profile.entries and not body.profile.base_job:
            body.profile.base_job = body.current          # "start from my current job"
        prof = resolve_profile(c, body.profile)
        allowed = resolve_constraints(c, body.constraints)
        return pivot.pivot(c.store, prof, allowed, current=cur, limit=body.limit)

    # ---- frontend (built Vite app), mounted last so /api wins ----------------------
    fe = Path(cfg.frontend_dir)
    if fe.is_dir() and (fe / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(fe), html=True), name="frontend")

    return app


app = create_app()
