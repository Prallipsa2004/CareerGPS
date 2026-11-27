from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from careergps.engine.constraints import VALID_GROUPS

Source = Literal["manual", "quiz", "resume-tool", "resume-keyword", "resume-role", "job-profile"]


class Entry(BaseModel):
    level: float = Field(ge=0.0, le=1.0)
    source: Source = "manual"


class ProfileIn(BaseModel):
    entries: dict[str, Entry] = Field(default_factory=dict, max_length=600)
    base_job: str | None = Field(default=None, max_length=20, description="start from this job's typical profile")


class ConstraintsIn(BaseModel):
    limits: dict[str, float] = Field(default_factory=dict, max_length=8)
    exclude: list[str] = Field(default_factory=list, max_length=50)

    @field_validator("limits")
    @classmethod
    def check_limits(cls, limits):
        for group, cap in limits.items():
            if group not in VALID_GROUPS:
                raise ValueError(f"unknown ability group {group!r}, use one of {sorted(VALID_GROUPS)}")
            if not 0.0 <= cap <= 1.0:
                raise ValueError(f"limit for {group} must be between 0 and 1")
        return limits


class AnalyzeIn(BaseModel):
    profile: ProfileIn
    target: str = Field(min_length=4, max_length=20)
    constraints: ConstraintsIn | None = None


class PlanIn(AnalyzeIn):
    steps: int = Field(default=12, ge=1, le=25)
    breadth: float = Field(default=0.35, ge=0.0, le=1.0)


class RouteIn(AnalyzeIn):
    alternatives: int = Field(default=2, ge=0, le=3)


class PivotIn(BaseModel):
    profile: ProfileIn
    current: str | None = Field(default=None, max_length=20)
    constraints: ConstraintsIn | None = None
    limit: int = Field(default=15, ge=1, le=50)


class ResumeIn(BaseModel):
    text: str = Field(min_length=20, max_length=50_000)


class FromJobIn(BaseModel):
    code: str = Field(min_length=4, max_length=20)


class QuizScoreIn(BaseModel):
    answers: dict[str, int] = Field(max_length=100)
