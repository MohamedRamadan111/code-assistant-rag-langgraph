from __future__ import annotations

import logging
from typing import Optional

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document


from app.config.settings import settings
from app.utils import log_call, handle_errors

logger = logging.getLogger(__name__)


class VectorStore:
    """Thin wrapper around LangChain's Chroma integration."""

    def __init__(self) -> None:
        self._embeddings = HuggingFaceEmbeddings(
            model_name=settings.EMBEDDING_MODEL
        )
        self._db: Chroma = self._load_or_create()


    def _load_or_create(self) -> Chroma:
        """Load an existing Chroma collection or create a new one."""
        logger.info("Loading Chroma from '%s'", settings.CHROMA_PERSIST_DIR)
        return Chroma(
            collection_name=settings.CHROMA_COLLECTION,
            embedding_function=self._embeddings,
            persist_directory=settings.CHROMA_PERSIST_DIR,
        )


    @log_call
    @handle_errors(fallback=False)
    def add_documents(self, documents: list[Document]) -> bool:
        """
        Embed and persist a list of LangChain Documents.

        Returns True on success, False if an error was caught by @handle_errors.
        """
        self._db.add_documents(documents)
        logger.info("Stored %d document(s) in Chroma.", len(documents))
        return True


    @log_call
    def retrieve(self, query: str, k: int = settings.RETRIEVAL_TOP_K) -> list[Document]:
        """Return the top-k most relevant documents for *query*."""
        return self._db.similarity_search(query, k=k)

    @log_call
    def retrieve_with_score(
        self, query: str, k: int = settings.RETRIEVAL_TOP_K
    ) -> list[tuple[Document, float]]:
        """
        Return (document, similarity_score) pairs.

        Chroma returns *distance* (lower = more similar).
        We convert to a 0-1 similarity score: score = 1 - distance.
        """
        results = self._db.similarity_search_with_score(query, k=k)
        # Convert distance → similarity
        return [(doc, 1.0 - dist) for doc, dist in results]
