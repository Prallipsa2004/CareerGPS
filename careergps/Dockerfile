# syntax=docker/dockerfile:1
FROM node:22-alpine AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    ARTIFACT_DIR=/app/artifacts DATA_DIR=/app/data FRONTEND_DIR=/app/frontend/dist \
    TRUST_PROXY=0
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install . && useradd --system --uid 10001 careergps
COPY artifacts ./artifacts
COPY data/synonyms.json data/quiz.json data/resources.json ./data/
COPY --from=web /web/dist ./frontend/dist
USER careergps
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health').status==200 else 1)"
CMD ["uvicorn", "careergps.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
