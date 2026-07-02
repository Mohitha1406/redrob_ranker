# RankOne — Redrob Intelligent Candidate Discovery & Ranking

Hybrid retrieval + rule-aware ranking system for the Redrob "India.Runs"
hackathon (Intelligent Candidate Discovery & Ranking Challenge).

## How it works

1. **Retrieve** — the JD is embedded once (local CPU sentence-transformer,
   `all-MiniLM-L6-v2`) and matched against precomputed candidate embeddings
   via cosine similarity, blended with a BM25 sparse score. Narrows 100,000
   candidates to a ~1,000-candidate shortlist in a single batched NumPy op.
2. **Score** — the shortlist is scored by a hand-crafted, JD-grounded
   feature scorer (`src/features.py`) that encodes the JD's stated
   must-haves and explicit disqualifiers (employer type, research-vs-
   production history, domain adjacency, tenure stability) as structured
   features, not keyword counts.
3. **Adjust for availability** — a behavioral multiplier
   (`src/signals.py`) built from the 23 Redrob signals scales the fit
   score based on recruiter response rate, recency of activity, interview
   completion, and similar signals.
4. **Filter honeypots** — `src/honeypot.py` runs rule-based consistency
   checks (impossible tenure, expert-skill/zero-years contradictions,
   etc.) and excludes flagged profiles before the final cut.
5. **Explain** — `src/reasoning.py` builds the `reasoning` column from a
   fixed template that only inserts fields already present in the
   candidate's own record. No LLM sits in the ranking loop, so nothing in
   the reasoning column can be hallucinated.

Full design rationale is in `docs/deck.pdf`.

## Setup

```bash
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Step 1 — Precompute (run once, offline, network allowed)

```bash
python src/precompute.py --candidates candidates.jsonl.gz --out-dir artifacts/
```

This downloads the embedding model, encodes every candidate, and builds
the BM25 index. It is **not** counted against the 5-minute ranking budget
(submission_spec.md Section 3) — only the next step is.

## Step 2 — Rank (the command that produces the submission CSV)

```bash
python rank.py --jd job_description.md --artifacts artifacts/ --out submission.csv
```

Reproduces the full top-100 ranking from precomputed artifacts, CPU-only,
no network calls, well inside 5 minutes / 16GB / 5GB disk.

## Step 3 — Validate before submitting

```bash
python validate_submission.py submission.csv
```

## Tests

```bash
pytest tests/ -v
```

## Field-name note

`src/features.py` has a `CANDIDATE_FIELD_MAP` at the top listing every
candidate field this code expects (`years_experience`, `current_title`,
`employer_type`, `redrob_signals`, etc.). These are best-guess names based
on `job_description.md` and `redrob_signals_doc.md` since `candidate_schema.json`
wasn't available when this was built. **Before your first real run, diff
`CANDIDATE_FIELD_MAP` against the actual `candidate_schema.json` and fix any
mismatches** — it's the only place field names live, so a schema change is a
one-file edit.

## Repo layout

```
rank.py                     # entry point — the one command Stage 3 reproduces
src/
  parse_jd.py                # JD -> structured requirements (must-haves, disqualifiers)
  precompute.py               # offline: builds embeddings + BM25 index
  retrieval.py                 # hybrid dense+sparse retrieval over precomputed artifacts
  features.py                   # rule-aware fit scoring
  signals.py                     # 23-signal behavioral availability multiplier
  honeypot.py                     # consistency / honeypot filter
  reasoning.py                     # template-only reasoning generator
tests/test_ranker.py         # unit tests (scorer, honeypot, reasoning)
job_description.md           # this challenge's JD, transcribed to markdown
submission_metadata.yaml     # portal metadata mirror
requirements.txt
```

## Compute constraints (submission_spec.md Section 3)

| Constraint | Limit | This system |
|---|---|---|
| Runtime | ≤5 min | Ranking step is pure NumPy array math over precomputed vectors |
| Memory | ≤16GB | 100K × 384-dim float32 embeddings ≈ 150MB |
| Compute | CPU only | No GPU calls anywhere in `rank.py` |
| Network | Off | `rank.py` never calls a hosted API; only `precompute.py` does (once, offline) |
