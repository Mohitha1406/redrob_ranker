"""
Rule-based checks for the ~80 honeypot candidates with subtly impossible
profiles, per redrob_signals_doc.md / submission_spec.md Section 7.

Anything flagged here is excluded from the top-100 output, not just
down-ranked, since a honeypot in the top 100 counts against the 10%
disqualification threshold regardless of its score.
"""

import re
from datetime import date, datetime


EXPERT_LEVELS = {"expert", "advanced"}


def _year_from(date_str):
    if not date_str:
        return None
    m = re.match(r"(\d{4})", str(date_str))
    return int(m.group(1)) if m else None


def is_honeypot(candidate: dict, features: dict) -> tuple[bool, str]:
    # 1. Experience years exceeding plausible working lifetime (sanity floor/ceiling).
    years_exp = features.get("years_exp", 0) or 0
    if years_exp < 0 or years_exp > 45:
        return True, "implausible years_experience"

    # 2. Tenure at a given employer predates that employer's founding year.
    history = candidate.get("employment_history", []) or []
    for h in history:
        founded = h.get("employer_founded_year")
        start_year = _year_from(h.get("start_date"))
        if founded and start_year and start_year < int(founded):
            return True, "tenure predates employer founding year"

    # 3. "Expert" proficiency claimed with 0 years used on that skill.
    skill_scores = (candidate.get("redrob_signals", {}) or {}).get("skill_assessment_scores", {}) or {}
    skill_years = candidate.get("skill_years_used", {}) or {}
    for skill, score in skill_scores.items():
        try:
            if float(score) >= 90 and float(skill_years.get(skill, 1)) == 0:
                return True, f"expert-level '{skill}' claimed with 0 years used"
        except (TypeError, ValueError):
            continue

    # 4. Missing candidate_id or malformed id (shouldn't happen post-load, but
    #    a corrupt/duplicated record is itself a red flag worth excluding).
    if not candidate.get("candidate_id"):
        return True, "missing candidate_id"

    # 5. Contradictory verification: verified_phone/email true with no
    #    profile_completeness and no history at all -- fabricated-looking shell profile.
    signals = candidate.get("redrob_signals", {}) or {}
    if (
        signals.get("profile_completeness_score", 100) == 0
        and (signals.get("verified_email") or signals.get("verified_phone"))
        and not history
    ):
        return True, "shell profile: verified contact info but zero completeness/history"

    return False, ""
