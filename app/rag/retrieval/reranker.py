from __future__ import annotations

import logging

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

#from config import settings
from app.config.settings import settings
from app.utils import log_call

logger = logging.getLogger(__name__)


class Reranker:
    """
    Wraps a HuggingFace CrossEncoder to rerank a candidate list of documents.

    The model is loaded once at construction and reused across calls.
    """

    def __init__(self) -> None:
        logger.info("Loading reranker model: %s", settings.RERANKER_MODEL)
        self._model = CrossEncoder(settings.RERANKER_MODEL)

    @log_call
    def rerank(
        self,
        query: str,
        candidates: list[Document],
        top_k: int = settings.RERANKER_TOP_K,
    ) -> list[Document]:
        """
        Rerank *candidates* against *query* and return the best *top_k*.

        Parameters
        ----------
        query : str
            The user's original query.
        candidates : list[Document]
            Documents from the first-stage retrieval (RRF output).
        top_k : int
            Number of final documents to return.

        Returns
        -------
        list[Document]
            Reranked documents, best-first.
        """
        if not candidates:
            return []

        pairs = [(query, doc.page_content) for doc in candidates]
        scores: list[float] = self._model.predict(pairs).tolist()

        scored = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)

        top_docs = [doc for doc, _ in scored[:top_k]]
        logger.info(
            "Reranker selected %d/%d candidates. Best score=%.4f",
            len(top_docs),
            len(candidates),
            scored[0][1] if scored else 0.0,
        )
        return top_docs
