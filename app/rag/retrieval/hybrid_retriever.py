from __future__ import annotations

import logging

from langchain_core.documents import Document

from app.config.settings import settings
from app.rag.retrieval.bm25_retriever import BM25Retriever
from app.rag.retrieval.reranker import Reranker
from app.rag.retrieval.rrf_fusion import reciprocal_rank_fusion
from app.rag.vector_store import VectorStore
from app.utils import log_call

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Combines semantic search, BM25, RRF fusion, and cross-encoder reranking
    into a single `retrieve()` call.
    """

    def __init__(self, vector_store: VectorStore) -> None:
        self._vector_store = vector_store
        self._bm25 = BM25Retriever()
        self._reranker = Reranker()


    def fit_bm25(self, documents: list[Document]) -> None:
        """
        Rebuild the BM25 index from *documents*.

        Call this once after loading the dataset and again after any
        self-learning update so BM25 stays in sync with Chroma.
        """
        self._bm25.fit(documents)

    def add_documents(self, new_docs: list[Document]) -> None:
        """
        Store new documents in Chroma **and** update the BM25 index.

        Always use this method (not VectorStore.add_documents directly) so
        both retrievers stay in sync.
        """
        self._vector_store.add_documents(new_docs)
        self._bm25.add_documents(new_docs)
        logger.info("HybridRetriever: added %d new document(s).", len(new_docs))


    @log_call
    def retrieve(self, query: str) -> list[Document]:
        """
        Run the full hybrid retrieval pipeline for *query*.

        Returns
        -------
        list[Document]
            Final top-k documents after BM25 + semantic + RRF + reranking.
        """
        k = settings.HYBRID_CANDIDATE_K

        semantic_results = self._vector_store.retrieve_with_score(query, k=k)

        bm25_results = self._bm25.retrieve(query, k=k)

        fused_candidates = reciprocal_rank_fusion(
            semantic_results=semantic_results,
            bm25_results=bm25_results,
            top_k=k,  
        )

        final_docs = self._reranker.rerank(
            query=query,
            candidates=fused_candidates,
            top_k=settings.RERANKER_TOP_K,
        )

        return final_docs

    @log_call
    def retrieve_with_confidence(
        self, query: str
    ) -> tuple[list[Document], float]:
        """
        Retrieve documents and also return a confidence score.

        The confidence is the semantic similarity score of the single best
        Chroma match — used by the self-learning layer to decide whether
        the system already knows the answer.

        Returns
        -------
        (documents, confidence_score)
        """
        semantic_results = self._vector_store.retrieve_with_score(query, k=1)
        confidence = semantic_results[0][1] if semantic_results else 0.0

        documents = self.retrieve(query)
        return documents, confidence
