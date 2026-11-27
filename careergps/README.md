# CareerGPS

Career skill assessment and recommendation built on the O*NET database. Tell it your target job and where you are now
(resume, current job, quiz, or manual ratings) and it returns:

1. **Uncertainty-aware gap analysis.** Match score with a 90% interval; every gap is labelled confirmed, likely, uncertain or not rated.
2. **Skill ROI plan.** What to learn first, ranked by match gained per unit of effort, with a "keep options open" dial.
3. **Career GPS.** A stepping-stone route when going via another job is cheaper than going direct.
4. **Pivot mode.** Jobs that fit you, with or without a target. Works for people who don't know what they want.

Everything runs offline after the data build. Resume text is processed in memory and never logged.

## Run it

```bash
pip install -e ".[dev]"            # Python 3.11+
cd frontend && npm install && npm run build && cd ..
uvicorn careergps.api.main:app --port 8000      # http://localhost:8000
```

Dev mode: `make dev` and `make web` in two terminals (Vite proxies `/api` to :8000). Docker: `docker compose up --build`.
`artifacts/` (about 35 MB, derived from O*NET) is committed so you do not need the raw spreadsheets to run.
If `artifacts/role_model.joblib` is missing (it is left out of the shared zip for size), the API retrains the role-search model from `texts.json` on startup, about a minute, or run `python scripts/evaluate.py --save-model` once to save it.

## Rebuild the data and model

Put these O*NET Excel files in `data/raw/` (download from <https://www.onetcenter.org/database.html>):
`Occupation Data`, `Essential Skills`, `Transferable Skills`, `Knowledge`, `Abilities`, `Software Skills`, `Job Titles`,
`Sample of Reported Titles` (all `.xlsx`), then:

```bash
make data          # python -m careergps.pipeline.build  -> artifacts/
make eval          # python scripts/evaluate.py --save-model -> reports/evaluation.md  (about 6 min)
make test          # 87 tests, under a minute; the audit tests run over all 910 real jobs
```

## How it works

```mermaid
flowchart LR
  X[O*NET xlsx] --> P[pipeline/build.py]
  P --> M[(model.npz: R, W, SE)]
  P --> T[(role_model.joblib)]
  subgraph API[FastAPI]
    RS[roles search] --> E
    RES[resume inference] --> E
    Q[quiz] --> E
    E[Profile: level + sigma] --> G[gaps.py]
    G --> R[roi.py]
    G --> S[gps.py]
    G --> V[pivot.py]
  end
  M --> API
  T --> RS
  API --> UI[React + Vite]
```

| Idea | Where | Detail |
| --- | --- | --- |
| Job as a vector | `pipeline/build.py` | 910 jobs x 451 features. Level `r = LV/7`, weight `w = (IM-1)/4`, noise `sigma = SE/7`. Tools are capped at 20% of a job's requirement mass so a long tool list cannot dominate. |
| Match | `engine/gaps.py` | `1 - sum(w * max(0, r - s)) / sum(r * w)`. Only shortfall counts; exceeding a requirement earns nothing. |
| Uncertainty | `engine/uncertainty.py` | `P(gap real) = Phi((r-s)/sqrt(sr^2+ss^2))`, closed-form expected shortfall, and 500 seeded Monte-Carlo draws for the interval. Each profile source carries its own sigma (manual 0.05 ... unassessed 0.28). |
| ROI | `engine/roi.py` | Greedy gain-per-cost over a portfolio: the target plus its 10 nearest ready jobs (weight = breadth). Abilities are never planned. |
| Route | `engine/gps.py` | Dijkstra over 120 candidate waypoints; edge cost is the training effort to reach job B from the skills you'd hold after job A, plus a fixed hop overhead. |
| Pivot | `engine/pivot.py` | Fit = harmonic mean of readiness and alignment, the cosine between your above-average strengths and what the job leans on (z-scores against all 910 jobs, positive part only). Ability limits you set remove jobs; an explicit target is never hidden. |
| Role search | `nlp/roles.py` | Word and character TF-IDF + LinearSVC on about 40k titles, tolerant of typos. |
| Resume | `nlp/resume.py` | Keyword, synonym and tool evidence is matched against job requirements (rare skills count more) and blended with TF-IDF text similarity to pick likely roles. Seniority cues scale the guessed levels. No external calls. |

## Evaluation

See `reports/evaluation.md` (generated, seeded). Headline results on O*NET benchmark data: role search top-1 55.4% / top-5 78.4%
on held-out titles; ROI beats largest-gap-first in 100% of 100 trials when scored by expected match, but only 54% when
scored by the point estimate (the planner optimises expected shortfall, so we report both); GPS never costs more than direct and
is at least 10% cheaper for 53.5% of random pairs. Effort constants are modelling assumptions with a sensitivity table. Nothing
here validates real-world job outcomes.

## API

`GET /api/health | meta | features | map | roles/search?q= | roles/{code} | quiz` and
`POST /api/profile/from-resume | from-resume-file | from-job | quiz/score | analyze | plan | route | pivot`.
Interactive docs at `/docs`. Errors are `{detail, code}`. Config via env: `ARTIFACT_DIR`, `DATA_DIR`, `FRONTEND_DIR`,
`CORS_ORIGINS`, `RATE_LIMIT_PER_MIN` (default 60, per IP), `TRUST_PROXY`, `MAX_UPLOAD_BYTES`, `MAX_BODY_BYTES`.

## Limits

- Learning resources in `data/resources.json` are hand-curated and their links are not checked automatically.
- O*NET describes US occupations; levels are population averages, not hiring requirements.
- The quiz covers 8 areas only; everything else comes from resume inference or self-rating, which is why uncertainty is shown.
- Not career, legal or hiring advice.

## Licence

Code: MIT. Data: O*NET, CC BY 4.0, see `NOTICE`.
