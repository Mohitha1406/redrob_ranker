"""
Parses the Redrob JD into a structured requirement object.

The JD for this challenge is fixed (Senior AI Engineer, Founding Team), so the
"must-have" / "disqualifier" rules below are transcribed directly from
job_description.md. If you re-run this ranker against a different JD, edit
JD_RULES (or extend parse_jd to read free text and re-derive these fields —
out of scope for the 5-minute ranking budget, so we keep JD parsing as a
config step done ahead of time, not a runtime NLP task).
"""

from dataclasses import dataclass, field


SERVICES_FIRMS = {
    "tcs", "tata consultancy services", "infosys", "wipro", "accenture",
    "cognizant", "capgemini", "hcl", "hcltech", "tech mahindra", "mindtree",
    "mphasis", "l&t infotech", "ltimindtree", "genpact",
}

CV_SPEECH_ROBOTICS_ONLY = {
    "computer vision", "cv engineer", "speech recognition", "robotics",
    "autonomous driving", "slam", "image classification",
}

NLP_IR_SIGNALS = {
    "nlp", "natural language processing", "information retrieval", "ir",
    "search", "ranking", "retrieval", "embeddings", "recommendation",
    "recommender", "llm", "rag", "vector search", "semantic search",
}

MUST_HAVE_SKILLS = {
    "embeddings", "vector database", "vector db", "hybrid search",
    "pinecone", "weaviate", "qdrant", "milvus", "opensearch", "elasticsearch",
    "faiss", "sentence-transformers", "bge", "e5", "python",
    "ndcg", "mrr", "map", "a/b testing", "evaluation framework",
}

NICE_TO_HAVE_SKILLS = {
    "lora", "qlora", "peft", "fine-tuning", "learning to rank",
    "xgboost", "hr-tech", "recruiting tech", "distributed systems",
    "open source", "open-source",
}

PREFERRED_LOCATIONS = {"pune", "noida", "hyderabad", "mumbai", "delhi", "delhi ncr", "gurgaon", "gurugram"}


@dataclass
class JDRequirements:
    exp_min: int = 5
    exp_max: int = 9
    preferred_locations: set = field(default_factory=lambda: set(PREFERRED_LOCATIONS))
    must_have_skills: set = field(default_factory=lambda: set(MUST_HAVE_SKILLS))
    nice_to_have_skills: set = field(default_factory=lambda: set(NICE_TO_HAVE_SKILLS))
    services_firms: set = field(default_factory=lambda: set(SERVICES_FIRMS))
    cv_speech_robotics_terms: set = field(default_factory=lambda: set(CV_SPEECH_ROBOTICS_ONLY))
    nlp_ir_terms: set = field(default_factory=lambda: set(NLP_IR_SIGNALS))
    max_stale_code_months: int = 18       # tech-lead-only with no code in 18mo -> penalty
    max_langchain_only_months: int = 12   # <12mo LangChain-only "AI experience" -> penalty
    preferred_notice_days: int = 30
    max_notice_days: int = 30             # soft cutoff; higher notice = higher bar, not auto-exclude


def parse_jd(_jd_path: str = None) -> JDRequirements:
    """Returns the structured requirement object for this challenge's JD.

    `_jd_path` is accepted for interface symmetry with a real "read any JD"
    system, but this challenge ships one fixed JD, so we return the
    transcribed rules rather than re-deriving them from text at runtime.
    """
    return JDRequirements()
