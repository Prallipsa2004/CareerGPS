"""Shared constants. Every modelling assumption lives here so it can be audited and tuned in one place.

Scales (from the O*NET content model):
  * LV (level)      0..7   -> how proficient a worker must be      -> normalised to r in [0, 1]
  * IM (importance) 1..5   -> how much the descriptor matters      -> normalised to w in [0, 1]
"""
from __future__ import annotations

LV_MAX = 7.0
IM_MIN, IM_MAX = 1.0, 5.0

# kind -> (display label, effort points per FULL proficiency range, trainable?)
# "Effort points" are relative, not hours: 1 point ~ lifting one proficiency level (1/7) on a
# standard trainable descriptor. Abilities are enduring traits (O*NET: "enduring attributes"),
# so they are modelled as expensive/untrainable and surfaced as *fit factors*, not as courses.
KINDS: dict[str, dict] = {
    "essential": {"label": "Essential Skills", "unit_cost": 1.0 * 7, "trainable": True},
    "transfer": {"label": "Transferable Skills", "unit_cost": 1.2 * 7, "trainable": True},
    "knowledge": {"label": "Knowledge", "unit_cost": 1.0 * 7, "trainable": True},
    "tool": {"label": "Software & Tools", "unit_cost": 0.6 * 7, "trainable": True},
    "ability": {"label": "Abilities", "unit_cost": 4.0 * 7, "trainable": False},
}

# Ability groups are derived from the O*NET element-id prefix (content model 1.A.x).
ABILITY_GROUPS = {
    "1.A.1": "cognitive",
    "1.A.2": "psychomotor",
    "1.A.3": "physical",
    "1.A.4": "sensory",
}

# Software/tool requirements: only "hot technology" or "in demand" tools become features.
TOOL_REQUIRED_LEVEL = 0.6          # working proficiency
TOOL_SHARE = 0.20                  # tools may carry at most ~20% of a job's total requirement mass
                                   # (some jobs list 150+ hot tools; uncapped they would swamp real skills)
TOOL_STEP = 0.5                    # learning a tool moves you in coarse steps
LEVEL_STEP = 1.0 / LV_MAX          # one O*NET level on a skill/knowledge descriptor

# Uncertainty model ---------------------------------------------------------
SUPPRESSED_SE_MULT = 2.0           # O*NET "Recommend Suppress" = low precision -> widen SE
IMPUTED_SE_MULT = 1.5              # missing SE -> median SE of that kind * this
SE_FLOOR = 0.02                    # normalised units; avoids divide-by-zero

# Student-side uncertainty (normalised units), by evidence source.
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

# Career GPS ------------------------------------------------------------------
ON_THE_JOB_ALLOWANCE = 0.15        # gap you can close just by doing the job (about 1 level)
HOP_OVERHEAD = 4.0                 # fixed effort points per job change (search, onboarding)
GPS_CANDIDATES = 120               # waypoint jobs considered per query
READY_THRESHOLD = 0.80             # "ready" = match score at or above this

LICENSE_NOTICE = (
    "Occupational data: the O*NET database by the U.S. Department of Labor, Employment and "
    "Training Administration (USDOL/ETA), used under the CC BY 4.0 license. "
    "O*NET® is a trademark of USDOL/ETA. CareerGPS has been modified and is not endorsed by USDOL/ETA."
)
