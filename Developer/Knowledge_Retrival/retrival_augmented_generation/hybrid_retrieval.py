import math
import re
from collections import Counter
from typing import Iterable, List, Sequence, Tuple
import numpy as np
from Developer.Knowledge_Retrival.retrival_augmented_generation.retrieval import (
    cosine_similarties,
)


def tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


def bm25_scores(
    documents: Sequence[str],
    query: str,
    k1: float = 1.5,
    b: float = 0.75,
) -> np.ndarray:
    num_docs = len(documents)
    scores = np.zeros(num_docs, dtype=np.float64)
    if num_docs == 0:
        return scores

    query_tokens = tokenize(query)
    if not query_tokens:
        return scores

    tokenized_docs = [tokenize(doc) for doc in documents]
    doc_lens = [len(tokens) for tokens in tokenized_docs]
    avgdl = sum(doc_lens) / num_docs if num_docs else 0.0
    if avgdl == 0.0:
        return scores

    term_freqs = [Counter(tokens) for tokens in tokenized_docs]
    unique_query_terms = set(query_tokens)

    doc_freqs = {
        term: sum(1 for tf in term_freqs if term in tf)
        for term in unique_query_terms
    }

    for i, tf in enumerate(term_freqs):
        dl = doc_lens[i]
        score = 0.0
        for term in query_tokens:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            df = doc_freqs[term]
            idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
            denom = freq + k1 * (1.0 - b + b * dl / avgdl)
            score += idf * (freq * (k1 + 1.0)) / denom
        scores[i] = score

    return scores


def reciprocal_rank_fusion(
    ranked_lists: Iterable[Sequence[int]],
    k: int = 60,
) -> List[Tuple[int, float]]:
    rrf_scores: dict[int, float] = {}

    for ranked in ranked_lists:
        for rank, doc_idx in enumerate(ranked, start=1):
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (k + rank)

    return sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)


def hybrid_search(
    chunks,
    vectors,
    query_vector,
    query: str,
    top_k: int = 10,
    rrf_k: int = 60,
) -> List[int]:
    if len(chunks) == 0 or len(vectors) == 0:
        return []

    sem_scores = cosine_similarties(vectors, query_vector)[:, 0]
    sem_ranked = np.argsort(sem_scores)[::-1].tolist()

    documents = [c.page_content for c in chunks]
    kw_scores = bm25_scores(documents, query)
    kw_ranked = [int(i) for i in np.argsort(kw_scores)[::-1] if kw_scores[i] > 0]

    fused = reciprocal_rank_fusion([sem_ranked, kw_ranked], k=rrf_k)
    return [doc_idx for doc_idx, _ in fused[:top_k]]
