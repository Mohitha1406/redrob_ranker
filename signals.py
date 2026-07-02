"""
Turns the redrob_signals object (23 behavioral signals, see
redrob_signals_doc.md) into a bounded availability multiplier applied on
top of the base fit score.

Design: a candidate who is a perfect skills/experience match but hasn't
logged in for months and never replies to recruiters is, per the JD's own
framing, "not actually available" -- so we scale their score down, but we
never zero it out purely on behavior (a great match still deserves a look).
"""

from datetime import date, datetime

MULTIPLIER_MIN = 0.5
MULTIPLIER_MAX = 1.10


def _days_since(date_str):
    if not date_str:
        return None
    try:
        d = datetime.fromisoformat(str(date_str)[:10]).date()
    except ValueError:
        return None
    return (date.today() - d).days


def availability_multiplier(candidate: dict) -> tuple[float, dict]:
    signals = candidate.get("redrob_signals", {}) or {}

    response_rate = float(signals.get("recruiter_response_rate", 0.0) or 0.0)
    interview_completion = float(signals.get("interview_completion_rate", 0.0) or 0.0)
    open_to_work = bool(signals.get("open_to_work_flag", False))
    last_active_days = _days_since(signals.get("last_active_date"))
    profile_completeness = float(signals.get("profile_completeness_score", 0) or 0) / 100.0
    verified = bool(signals.get("verified_email", False)) and bool(signals.get("verified_phone", False))
    offer_acceptance = signals.get("offer_acceptance_rate", -1)
    offer_acceptance = float(offer_acceptance) if offer_acceptance not in (None, -1) else None

    # recency: 0-30 days -> 1.0, 30-180 days -> linear decay, >180 -> floor
    if last_active_days is None:
        recency_score = 0.5  # unknown, don't punish or reward
    elif last_active_days <= 30:
        recency_score = 1.0
    elif last_active_days <= 180:
        recency_score = 1.0 - 0.5 * (last_active_days - 30) / 150
    else:
        recency_score = 0.3

    components = {
        "response_rate": response_rate,
        "interview_completion": interview_completion,
        "recency_score": recency_score,
        "profile_completeness": profile_completeness,
        "verified": 1.0 if verified else 0.6,
        "open_to_work": 1.0 if open_to_work else 0.75,
        "offer_acceptance": offer_acceptance if offer_acceptance is not None else 0.8,
    }

    weighted = (
        0.30 * components["response_rate"]
        + 0.20 * components["recency_score"]
        + 0.15 * components["interview_completion"]
        + 0.10 * components["profile_completeness"]
        + 0.10 * components["verified"]
        + 0.10 * components["open_to_work"]
        + 0.05 * components["offer_acceptance"]
    )

    # rescale weighted (0..1) onto [MULTIPLIER_MIN, MULTIPLIER_MAX]
    mult = MULTIPLIER_MIN + weighted * (MULTIPLIER_MAX - MULTIPLIER_MIN)
    return mult, {
        "last_active_days": last_active_days,
        "response_rate": response_rate,
        "interview_completion": interview_completion,
        "open_to_work": open_to_work,
    }
