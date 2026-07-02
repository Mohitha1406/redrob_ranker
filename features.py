"""
Turns a raw candidate record + JDRequirements into a bounded fit score,
plus the individual flags used later for reasoning text and honeypot checks.

IMPORTANT: field names below (CANDIDATE_FIELD_MAP) are our best-guess mapping
based on job_description.md / redrob_signals_doc.md. Once you have the real
candidate_schema.json, diff it against CANDIDATE_FIELD_MAP and fix any
mismatches -- this is the one place field names live, so a schema change
only needs an edit here.
"""

from datetime import date, datetime


CANDIDATE_FIELD_MAP = {
    "id": "candidate_id",
    "years_experience": "years_experience",
    "current_title": "current_title",
    "current_employer": "current_employer",
    "employer_type": "employer_type",       # "product" | "services" | "consulting" | ...
    "skills": "skills",                     # list[str]
    "employment_history": "employment_history",  # list[{employer, title, start_date, end_date, ...}]
    "location": "location",
    "willing_to_relocate": "willing_to_relocate",
    "education": "education",
    "open_source_links": "open_source_links",
    "publications": "publications",
    "talks": "talks",
    "last_code_contribution_date": "last_code_contribution_date",
}


def g(candidate: dict, key: str, default=None):
    return candidate.get(CANDIDATE_FIELD_MAP.get(key, key), default)


def _months_since(date_str):
    if not date_str:
        return None
    try:
        d = datetime.fromisoformat(str(date_str)[:10]).date()
    except ValueError:
        return None
    today = date.today()
    return (today.year - d.year) * 12 + (today.month - d.month)


def _skills_lower(candidate: dict) -> set:
    skills = g(candidate, "skills", []) or []
    return {str(s).strip().lower() for s in skills}


def _employer_type(candidate: dict, jd) -> str:
    """Best-effort classification: explicit field wins, else infer from name."""
    explicit = g(candidate, "employer_type")
    if explicit:
        return str(explicit).lower()
    employer = str(g(candidate, "current_employer", "") or "").strip().lower()
    if any(f in employer for f in jd.services_firms):
        return "services"
    return "product"  # default assumption when we can't tell


def extract_features(candidate: dict, jd) -> dict:
    """Returns a dict of named features/flags used by score_candidate()."""
    skills = _skills_lower(candidate)
    years_exp = g(candidate, "years_experience", 0) or 0
    employer_type = _employer_type(candidate, jd)
    title = str(g(candidate, "current_title", "") or "").lower()
    location = str(g(candidate, "location", "") or "").lower()

    history = g(candidate, "employment_history", []) or []
    services_only = bool(history) and all(
        any(f in str(h.get("employer", "")).lower() for f in jd.services_firms)
        for h in history
    )

    cv_only = any(term in skills or term in title for term in jd.cv_speech_robotics_terms) and not any(
        term in skills or term in title for term in jd.nlp_ir_terms
    )

    months_since_code = _months_since(g(candidate, "last_code_contribution_date"))
    stale_code = months_since_code is not None and months_since_code > jd.max_stale_code_months

    validation_signal = bool(
        g(candidate, "open_source_links") or g(candidate, "publications") or g(candidate, "talks")
    )

    must_have_hits = len(skills & jd.must_have_skills)
    nice_to_have_hits = len(skills & jd.nice_to_have_skills)

    location_match = any(loc in location for loc in jd.preferred_locations)
    relocation_ok = bool(g(candidate, "willing_to_relocate", False))

    exp_in_band = jd.exp_min <= years_exp <= jd.exp_max
    exp_near_band = (jd.exp_min - 2) <= years_exp <= (jd.exp_max + 3)

    # tenure stability: average months per employer, penalize < 18mo average (title-chasing)
    tenures = []
    for h in history:
        s, e = _months_since(h.get("start_date")), _months_since(h.get("end_date"))
        if s is not None:
            e = e if e is not None else 0
            tenures.append(max(0, s - e))
    avg_tenure_months = sum(tenures) / len(tenures) if tenures else None
    title_hopper = avg_tenure_months is not None and avg_tenure_months < 18

    return {
        "years_exp": years_exp,
        "exp_in_band": exp_in_band,
        "exp_near_band": exp_near_band,
        "employer_type": employer_type,
        "services_only_career": services_only,
        "cv_speech_robotics_only": cv_only,
        "stale_code": stale_code,
        "validation_signal": validation_signal,
        "must_have_hits": must_have_hits,
        "nice_to_have_hits": nice_to_have_hits,
        "location_match": location_match,
        "relocation_ok": relocation_ok,
        "title_hopper": title_hopper,
        "matched_must_haves": sorted(skills & jd.must_have_skills),
    }


# --- weights, all normalized so a "perfect" profile scores close to 1.0 ---
W_EXP = 0.20
W_MUST_HAVE = 0.35
W_NICE_TO_HAVE = 0.10
W_LOCATION = 0.10
W_VALIDATION = 0.10
W_TENURE = 0.15

HARD_EXCLUSION_PENALTY = 0.85   # multiplicative, near-zeroes the base score
SOFT_PENALTY = 0.5


def score_candidate(candidate: dict, jd) -> tuple[float, dict]:
    """Returns (base_fit_score in [0,1]-ish, features dict) BEFORE the
    behavioral availability multiplier is applied (see signals.py)."""
    f = extract_features(candidate, jd)

    exp_score = 1.0 if f["exp_in_band"] else (0.5 if f["exp_near_band"] else 0.15)
    must_have_score = min(1.0, f["must_have_hits"] / max(3, len(jd.must_have_skills) * 0.3))
    nice_score = min(1.0, f["nice_to_have_hits"] / 4)
    location_score = 1.0 if f["location_match"] else (0.6 if f["relocation_ok"] else 0.2)
    validation_score = 1.0 if f["validation_signal"] else 0.5
    tenure_score = 0.3 if f["title_hopper"] else 1.0

    base = (
        W_EXP * exp_score
        + W_MUST_HAVE * must_have_score
        + W_NICE_TO_HAVE * nice_score
        + W_LOCATION * location_score
        + W_VALIDATION * validation_score
        + W_TENURE * tenure_score
    )

    # Hard disqualifiers from the JD -> heavy multiplicative penalty rather
    # than outright exclusion, so edge cases don't get silently dropped.
    if f["services_only_career"]:
        base *= (1 - HARD_EXCLUSION_PENALTY)
    if f["cv_speech_robotics_only"]:
        base *= (1 - HARD_EXCLUSION_PENALTY)
    if f["stale_code"]:
        base *= (1 - SOFT_PENALTY)

    return max(0.0, min(1.0, base)), f
