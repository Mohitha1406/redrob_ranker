"""
Hybrid (dense + sparse) retrieval over precomputed artifacts.

Everything here runs on artifacts already on disk (see precompute.py) --
no network calls, no GPU, pure NumPy + rank_bm25 array math. This is the
retrieval half of the ranking step and must stay fast: a single
[N, 384] x [384] matmul for cosine similarity is a few hundred ms even at
N=100,000 on CPU.
"""

import json
import pickle
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

DENSE_WEIGHT = 0.6
SPARSE_WEIGHT = 0.4


class HybridIndex:
    def __init__(self, artifacts_dir: str):
        d = Path(artifacts_dir)
        self.candidate_ids = np.load(d / "candidate_ids.npy", allow_pickle=False)
        self.embeddings = np.load(d / "embeddings.npy")  # already L2-normalized
        with open(d / "bm25_corpus.pkl", "rb") as f:
            tokenized_corpus = pickle.load(f)
        self.bm25 = BM25Okapi(tokenized_corpus)

        self.candidates = []
        with open(d / "candidates_cache.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                self.candidates.append(json.loads(line))

    def query(self, jd_text: str, top_k: int = 1000):
        # Dense: embed the JD once with the same local model used at precompute time.
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
        jd_vec = model.encode([jd_text], convert_to_numpy=True, normalize_embeddings=True)[0]
        dense_scores = self.embeddings @ jd_vec  # cosine similarity, both sides normalized

        # Sparse: BM25 over the same flattened candidate text.
        sparse_scores = np.array(self.bm25.get_scores(jd_text.lower().split()))
        if sparse_scores.max() > 0:
            sparse_scores = sparse_scores / sparse_scores.max()

        blended = DENSE_WEIGHT * dense_scores + SPARSE_WEIGHT * sparse_scores
        top_idx = np.argpartition(-blended, min(top_k, len(blended) - 1))[:top_k]
        top_idx = top_idx[np.argsort(-blended[top_idx])]

        return [(self.candidates[i], float(blended[i])) for i in top_idx]
