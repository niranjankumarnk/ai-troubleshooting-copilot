"""Hybrid retrieval: dense vectors + BM25, fused with reciprocal rank fusion.

Dense embeddings capture paraphrase ("how do I swap the fuse" -> "fuse
replacement"), but they blur exact tokens. Service manuals are full of tokens
where an exact match is the whole answer -- part numbers, error codes, connector
IDs like "227 492 21" or "J14". BM25 nails those. Fusing the two rankings covers
both cases without needing to tune a score-blending weight.
"""

import math
import re
from collections import Counter

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+(?:[-/][a-z0-9]+)*")

# Words too common in manuals to carry signal.
_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are",
    "be", "with", "that", "this", "it", "as", "at", "by", "from", "if", "you",
    "your", "can", "will", "should", "must", "how", "do", "does", "what", "when",
    "which", "there", "then", "than", "page", "figure", "see", "not",
}


def tokenize(text):
    """Lowercase word tokens, keeping alphanumeric part numbers intact."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


class BM25:
    """Okapi BM25 over a fixed corpus."""

    def __init__(self, documents, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs = [tokenize(d) for d in documents]
        self.doc_lengths = np.array([len(d) for d in self.docs], dtype="float32")
        self.avg_length = float(self.doc_lengths.mean()) if len(self.docs) else 0.0

        self.term_frequencies = [Counter(d) for d in self.docs]
        document_frequency = Counter()
        for counts in self.term_frequencies:
            document_frequency.update(counts.keys())

        n = len(self.docs)
        self.idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5))
            for term, df in document_frequency.items()
        }

    def scores(self, query):
        scores = np.zeros(len(self.docs), dtype="float32")
        if not self.avg_length:
            return scores

        for term in tokenize(query):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, counts in enumerate(self.term_frequencies):
                tf = counts.get(term)
                if not tf:
                    continue
                norm = 1 - self.b + self.b * self.doc_lengths[i] / self.avg_length
                scores[i] += idf * (tf * (self.k1 + 1)) / (tf + self.k1 * norm)
        return scores

    def top(self, query, n):
        scores = self.scores(query)
        if not scores.any():
            return []
        n = min(n, len(scores))
        idx = np.argpartition(-scores, n - 1)[:n]
        return [int(i) for i in idx[np.argsort(-scores[idx])] if scores[i] > 0]


def reciprocal_rank_fusion(rankings, k=60):
    """Fuse ranked ID lists. Rank-based, so no score normalisation needed."""
    fused = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return [doc_id for doc_id, _ in sorted(fused.items(), key=lambda kv: -kv[1])]


class HybridRetriever:
    """Combines a FAISS index and BM25 over the same chunk list."""

    def __init__(self, chunks, faiss_index, candidates=50):
        self.chunks = chunks
        self.index = faiss_index
        self.candidates = candidates
        self.bm25 = BM25([c["text"] for c in chunks])

    def search_ids(self, query, query_vector, top_k=5, use_dense=True, use_sparse=True):
        rankings = []
        if use_dense and query_vector is not None:
            n = min(self.candidates, self.index.ntotal)
            _, indices = self.index.search(np.asarray([query_vector], dtype="float32"), n)
            rankings.append([int(i) for i in indices[0] if i >= 0])
        if use_sparse:
            rankings.append(self.bm25.top(query, self.candidates))

        if not rankings:
            return []
        if len(rankings) == 1:
            return rankings[0][:top_k]
        return reciprocal_rank_fusion(rankings)[:top_k]

    def search(self, query, query_vector, top_k=5):
        return [self.chunks[i] for i in self.search_ids(query, query_vector, top_k)]
