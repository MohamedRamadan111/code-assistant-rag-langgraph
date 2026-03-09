from __future__ import annotations

import logging
import re
from typing import Optional

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from app.utils import log_call

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> list[str]:
    """
    Lowercase and split text into tokens.
    Strips punctuation so 'function,' and 'function' match the same token.
    """
    return re.findall(r"\b\w+\b", text.lower())


class BM25Retriever:
    """
    In-memory BM25 retriever built from a list of LangChain Documents.

    The index is rebuilt whenever `fit()` is called, which happens:
      - Once at startup (from the full Chroma collection).
      - Again after every self-learning update.
    """

    def __init__(self) -> None:
        self._documents: list[Document] = []
        self._index: Optional[BM25Okapi] = None


    def fit(self, documents: list[Document]) -> None:
        """
        Build the BM25 index from documents.

        Call this whenever the document corpus changes.
        """
        if not documents:
            logger.warning("BM25Retriever.fit() called with empty document list.")
            return

        self._documents = documents
        tokenized_corpus = [_tokenize(doc.page_content) for doc in documents]
        self._index = BM25Okapi(tokenized_corpus)
        logger.info("BM25 index built with %d documents.", len(documents))

    def add_documents(self, new_docs: list[Document]) -> None:
        """Incrementally add documents and rebuild the index."""
        self._documents.extend(new_docs)
        self.fit(self._documents)


    @log_call
    def retrieve(self, query: str, k: int = 10) -> list[tuple[Document, float]]:
        """
        Return the top-k documents with their normalised BM25 scores.

        Scores are normalised to [0, 1] by dividing by the max score so they
        can be compared with semantic similarity scores during RRF fusion.

        Returns
        -------
        list of (Document, normalised_score) sorted descending.
        """
        if self._index is None:
            logger.warning("BM25 index not built yet — call fit() first.")
            return []

        tokens = _tokenize(query)
        raw_scores: list[float] = self._index.get_scores(tokens)

        max_score = max(raw_scores) if raw_scores else 1.0
        max_score = max_score if max_score > 0 else 1.0

        scored: list[tuple[Document, float]] = [
            (self._documents[i], raw_scores[i] / max_score)
            for i in range(len(self._documents))
        ]

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]
