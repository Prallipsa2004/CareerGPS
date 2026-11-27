"""Runtime configuration from environment variables (12-factor style)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass
class Settings:
    artifact_dir: str = field(default_factory=lambda: os.environ.get("ARTIFACT_DIR", "artifacts"))
    data_dir: str = field(default_factory=lambda: os.environ.get("DATA_DIR", "data"))
    frontend_dir: str = field(default_factory=lambda: os.environ.get("FRONTEND_DIR", "frontend/dist"))
    cors_origins: list[str] = field(
        default_factory=lambda: [o.strip() for o in os.environ.get("CORS_ORIGINS", "").split(",") if o.strip()]
    )
    rate_limit_per_min: int = field(default_factory=lambda: _int("RATE_LIMIT_PER_MIN", 60))
    trust_proxy: bool = field(default_factory=lambda: os.environ.get("TRUST_PROXY", "0") == "1")
    max_upload_bytes: int = field(default_factory=lambda: _int("MAX_UPLOAD_BYTES", 3_000_000))
    max_body_bytes: int = field(default_factory=lambda: _int("MAX_BODY_BYTES", 4_000_000))
