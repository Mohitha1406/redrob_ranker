#!/usr/bin/env python3
"""
Produces the top-100 ranked submission CSV from precomputed artifacts.

This is the script that runs INSIDE the compute budget (submission_spec.md
Section 3): <=5 min wall-clock, <=16GB RAM, CPU-only, no network. It assumes
src/precompute.py has already been run once (offline, network allowed) to
build the artifacts/ directory.

Usage:
    python rank.py --jd job_description.md --artifacts artifacts/ --out submission.csv
"""

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.parse_jd import parse_jd
from src.retrieval import HybridIndex
from src.features import score_candidate
from src.signals import availability_multiplier
from src.honeypot import is_honeypot
from src.reasoning import build_reasoning

RETRIEVAL_TOP_K = 1000
FINAL_TOP_N = 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jd", required=True, help="Path to job description text/markdown file")
    ap.add_argument("--artifacts", default="artifacts", help="Directory built by src/precompute.py")
    ap.add_argument("--out", default="submission.csv")
    args = ap.parse_args()

    t0 = time.time()

    jd_text = Path(args.jd).read_text(encoding="utf-8")
    jd = parse_jd(args.jd)

    print("Loading hybrid index...")
    index = HybridIndex(args.artifacts)

    print(f"Retrieving top {RETRIEVAL_TOP_K} candidates...")
    shortlist = index.query(jd_text, top_k=RETRIEVAL_TOP_K)

    print("Scoring shortlist...")
    scored = []
    for candidate, _retrieval_score in shortlist:
        base_score, features = score_candidate(candidate, jd)

        honeypot, reason = is_honeypot(candidate, features)
        if honeypot:
            continue

        mult, avail = availability_multiplier(candidate)
        final_score = round(base_score * mult, 4)
        reasoning = build_reasoning(candidate, features, avail)

        scored.append((candidate["candidate_id"], final_score, reasoning))

    # Sort: score desc, tie-break candidate_id ascending (matches validate_submission.py)
    scored.sort(key=lambda r: (-r[1], r[0]))
    top = scored[:FINAL_TOP_N]

    if len(top) < FINAL_TOP_N:
        print(
            f"WARNING: only {len(top)} candidates survived filtering, "
            f"need {FINAL_TOP_N}. Loosen honeypot/exclusion rules or "
            f"increase RETRIEVAL_TOP_K.",
            file=sys.stderr,
        )

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, (cid, score, reasoning) in enumerate(top, start=1):
            writer.writerow([cid, rank, score, reasoning])

    elapsed = time.time() - t0
    print(f"Wrote {args.out} ({len(top)} rows) in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
