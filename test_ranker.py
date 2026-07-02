import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.parse_jd import parse_jd
from src.features import score_candidate
from src.honeypot import is_honeypot
from src.signals import availability_multiplier
from src.reasoning import build_reasoning


def make_candidate(**overrides):
    base = {
        "candidate_id": "CAND_0000001",
        "years_experience": 7,
        "current_title": "Senior ML Engineer",
        "current_employer": "SomeProductCo",
        "skills": ["python", "embeddings", "vector database", "ndcg"],
        "employment_history": [
            {"employer": "SomeProductCo", "title": "Senior ML Engineer",
             "start_date": "2022-01-01", "end_date": None}
        ],
        "location": "Pune, India",
        "willing_to_relocate": True,
        "redrob_signals": {
            "recruiter_response_rate": 0.7,
            "interview_completion_rate": 0.8,
            "open_to_work_flag": True,
            "last_active_date": "2026-06-20",
            "profile_completeness_score": 90,
            "verified_email": True,
            "verified_phone": True,
            "offer_acceptance_rate": 0.6,
        },
    }
    base.update(overrides)
    return base


def test_strong_candidate_scores_high():
    jd = parse_jd()
    c = make_candidate()
    score, features = score_candidate(c, jd)
    assert score > 0.5
    assert features["must_have_hits"] >= 2


def test_services_only_career_penalized():
    jd = parse_jd()
    c = make_candidate(
        current_employer="TCS",
        employment_history=[
            {"employer": "TCS", "title": "Consultant", "start_date": "2018-01-01", "end_date": None}
        ],
    )
    score, features = score_candidate(c, jd)
    assert features["services_only_career"] is True
    baseline, _ = score_candidate(make_candidate(), jd)
    assert score < baseline


def test_honeypot_expert_zero_years():
    jd = parse_jd()
    c = make_candidate(
        redrob_signals={
            **make_candidate()["redrob_signals"],
            "skill_assessment_scores": {"python": 95},
        },
        skill_years_used={"python": 0},
    )
    _, features = score_candidate(c, jd)
    flagged, reason = is_honeypot(c, features)
    assert flagged is True
    assert "0 years" in reason


def test_availability_multiplier_bounds():
    c = make_candidate()
    mult, _ = availability_multiplier(c)
    assert 0.5 <= mult <= 1.10


def test_reasoning_only_uses_present_fields():
    jd = parse_jd()
    c = make_candidate()
    score, features = score_candidate(c, jd)
    _, avail = availability_multiplier(c)
    text = build_reasoning(c, features, avail)
    assert c["current_title"] in text
    assert c["current_employer"] in text
