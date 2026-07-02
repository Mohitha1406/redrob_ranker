#!/usr/bin/env python3
"""
Run ONCE, offline, before ranking. Builds:
  artifacts/candidate_ids.npy      - array of candidate_id strings, row order fixed
  artifacts/embeddings.npy         - float32 [N, 384] dense embeddings (MiniLM)
  artifacts/bm25_corpus.pkl        - tokenized corpus for BM25 (rank_bm25)
  artifacts/candidates_cache.jsonl - the raw candidate records in the same row order

This step is allowed to use the network once (to download the embedding
model) and is allowed to take longer than 5 minutes -- only rank.py's
ranking step is bound by the compute constraints in submission_spec.md
Section 3. After this script runs once, rank.py never touches the network.

Usage:
    python src/precompute.py --candidates candidates.jsonl.gz --out-dir artifacts/
"""

import argparse
import gzip
import json
import pickle
from pathlib import Path

import numpy as np


def load_candidates(path: str):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def candidate_text(c: dict) -> str:
    """Flatten the fields that matter for semantic + sparse matching into one string."""
    parts = [
        c.get("current_title", ""),
        c.get("current_employer", ""),
        " ".join(c.get("skills", []) or []),
    ]
    for h in c.get("employment_history", []) or []:
        parts.append(h.get("title", ""))
        parts.append(h.get("description", ""))
    return " ".join(str(p) for p in parts if p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out-dir", default="artifacts")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading candidates...")
    candidates = list(load_candidates(args.candidates))
    print(f"Loaded {len(candidates)} candidates.")

    ids = [c["candidate_id"] for c in candidates]
    texts = [candidate_text(c) for c in candidates]

    print("Encoding dense embeddings (this downloads the model once)...")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(args.model, device="cpu")
    embeddings = model.encode(
        texts, batch_size=args.batch_size, show_progress_bar=True,
        convert_to_numpy=True, normalize_embeddings=True,
    ).astype(np.float32)

    print("Building BM25 corpus...")
    from rank_bm25 import BM25Okapi  # noqa: F401  (import check only; index built in retrieval.py at load time)

    tokenized = [t.lower().split() for t in texts]

    np.save(out_dir / "embeddings.npy", embeddings)
    np.save(out_dir / "candidate_ids.npy", np.array(ids, dtype="U20"))
    with open(out_dir / "bm25_corpus.pkl", "wb") as f:
        pickle.dump(tokenized, f)
    with open(out_dir / "candidates_cache.jsonl", "w", encoding="utf-8") as f:
        for c in candidates:
            f.write(json.dumps(c) + "\n")

    print(f"Done. Artifacts written to {out_dir}/")


if __name__ == "__main__":
    main()
