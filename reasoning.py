"""
Generates the `reasoning` column with plain-string templates that only
insert values already present in the candidate record + computed features.
No LLM call, no freeform generation -- so nothing here can hallucinate a
skill, employer, or fact the candidate doesn't actually have.
"""


def build_reasoning(candidate: dict, features: dict, avail: dict) -> str:
    parts = []

    years = features.get("years_exp")
    title = candidate.get("current_title") or "Unlisted title"
    employer = candidate.get("current_employer") or "unlisted employer"
    parts.append(f"{title} with {years} yrs experience, currently at {employer}.")

    matched = features.get("matched_must_haves") or []
    if matched:
        shown = ", ".join(matched[:4])
        parts.append(f"Matches core JD requirements: {shown}.")
    else:
        parts.append("Limited direct overlap with the JD's must-have skill list.")

    if features.get("services_only_career"):
        parts.append("Concern: career history is entirely at services/consulting firms.")
    if features.get("cv_speech_robotics_only"):
        parts.append("Concern: background is CV/speech/robotics without clear NLP/IR exposure.")
    if features.get("title_hopper"):
        parts.append("Concern: average tenure under 18 months across recent roles.")
    if features.get("stale_code"):
        parts.append("Concern: no recent hands-on code contribution on record.")

    rr = avail.get("response_rate")
    if rr is not None:
        parts.append(f"Recruiter response rate {rr:.2f}.")
    if avail.get("last_active_days") is not None:
        parts.append(f"Last active {avail['last_active_days']} days ago.")

    return " ".join(parts)
