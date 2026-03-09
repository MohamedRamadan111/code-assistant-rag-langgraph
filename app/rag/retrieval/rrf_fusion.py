from __future__ import annotations

import logging
from collections import defaultdict

from langchain_core.documents import Document

#from config import settings
from app.config.settings import settings

logger = logging.getLogger(__name__)

_RRF_K: int = 60


def _doc_key(doc: Document) -> str:
    """
    Stable identifier for deduplication.

    Uses task_id metadata when available (HumanEval), otherwise the first
    200 characters of the content.
    """
    return doc.metadata.get("task_id") or doc.page_content[:200]


def reciprocal_rank_fusion(
    semantic_results: list[tuple[Document, float]],
    bm25_results: list[tuple[Document, float]],
    top_k: int = settings.RETRIEVAL_TOP_K,
    semantic_weight: float = settings.SEMANTIC_WEIGHT,
) -> list[Document]:
    """
    Merge two ranked lists using Reciprocal Rank Fusion.

    Parameters
    ----------
    semantic_results : [(Document, score), ...]
        Results from the vector (semantic) retriever, sorted best-first.
    bm25_results : [(Document, score), ...]
        Results from the BM25 retriever, sorted best-first.
    top_k : int
        Number of documents to return after fusion.
    semantic_weight : float
        Weight applied to semantic ranks. BM25 weight = 1 - semantic_weight.

    Returns
    -------
    list[Document]
        Top-k documents after RRF, best-first.
    """
    bm25_weight = 1.0 - semantic_weight
    rrf_scores: dict[str, float] = defaultdict(float)
    key_to_doc: dict[str, Document] = {}

    def _accumulate(results: list[tuple[Document, float]], weight: float) -> None:
        for rank, (doc, _score) in enumerate(results, start=1):
            key = _doc_key(doc)
            key_to_doc[key] = doc
            rrf_scores[key] += weight / (_RRF_K + rank)

    _accumulate(semantic_results, semantic_weight)
    _accumulate(bm25_results, bm25_weight)

    ranked_keys = sorted(rrf_scores, key=lambda k: rrf_scores[k], reverse=True)

    result = [key_to_doc[k] for k in ranked_keys[:top_k]]
    logger.debug("RRF fusion produced %d documents (requested %d).", len(result), top_k)
    return result
