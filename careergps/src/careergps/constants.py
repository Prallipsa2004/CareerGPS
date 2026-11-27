from __future__ import annotations

LV_MAX = 7.0
IM_MIN, IM_MAX = 1.0, 5.0

KINDS: dict[str, dict] = {
    "essential": {"label": "Essential Skills", "unit_cost": 1.0 * 7, "trainable": True},
    "transfer": {"label": "Transferable Skills", "unit_cost": 1.2 * 7, "trainable": True},
    "knowledge": {"label": "Knowledge", "unit_cost": 1.0 * 7, "trainable": True},
    "tool": {"label": "Software & Tools", "unit_cost": 0.6 * 7, "trainable": True},
    "ability": {"label": "Abilities", "unit_cost": 4.0 * 7, "trainable": False},
}

ABILITY_GROUPS = {
    "1.A.1": "cognitive",
    "1.A.2": "psychomotor",
    "1.A.3": "physical",
    "1.A.4": "sensory",
}

TOOL_REQUIRED_LEVEL = 0.6
TOOL_SHARE = 0.20
TOOL_STEP = 0.5
LEVEL_STEP = 1.0 / LV_MAX

SUPPRESSED_SE_MULT = 2.0
IMPUTED_SE_MULT = 1.5
SE_FLOOR = 0.02

SIGMA_BY_SOURCE = {
    "manual": 0.05,
    "quiz": 0.10,
    "resume-tool": 0.10,
    "resume-keyword": 0.15,
    "resume-role": 0.22,
    "job-profile": 0.12,
    "unassessed": 0.28,
}
UNASSESSED_PRIOR = 0.15

ON_THE_JOB_ALLOWANCE = 0.15
HOP_OVERHEAD = 4.0
GPS_CANDIDATES = 120
READY_THRESHOLD = 0.80

LICENSE_NOTICE = (
    "Occupational data: the O*NET database by the U.S. Department of Labor, Employment and "
    "Training Administration (USDOL/ETA), used under the CC BY 4.0 license. "
    "O*NET® is a trademark of USDOL/ETA. CareerGPS has been modified and is not endorsed by USDOL/ETA."
)
