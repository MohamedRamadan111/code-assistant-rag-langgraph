from __future__ import annotations

import logging
from typing import Optional

from langchain_core.documents import Document

from app.rag.llm_client import codegen_llm
from app.rag.memory import SessionMemory, build_memory
from app.rag.retrieval import HybridRetriever
from app.rag.router import IntentRouter
from app.rag.self_learning import SelfLearningRAG
from app.rag.system_prompt import build_prompt
from app.rag.vector_store import VectorStore
from app.utils import log_call

logger = logging.getLogger(__name__)


class RAGCodeGenPipeline:
    """
    End-to-end pipeline that answers code-related queries using:
      - 5-intent routing (Explain / Generate / Debug / Refactor / Test)
      - Hybrid retrieval (BM25 + semantic + RRF + cross-encoder reranker)
      - Self-learning RAG with code validation and deduplication
      - Session-based ChatMessageHistory memory
      - Intent-specific system prompts

    Attributes
    ----------
    session_id : str
        The active session ID — printed at startup so the user can reuse it.
    """

    def __init__(self, session_id: Optional[str] = None) -> None:
        vector_store = VectorStore()
        self._hybrid_retriever = HybridRetriever(vector_store)
        self._router = IntentRouter()
        self._self_learning = SelfLearningRAG(self._hybrid_retriever)
        self._memory: SessionMemory = build_memory(session_id=session_id)


    @property
    def session_id(self) -> str:
        """The unique ID of the active conversation session."""
        return self._memory.session_id

    @log_call
    def answer(self, query: str) -> str:
        """
        Process *query* through the full pipeline and return the model's reply.

        Parameters
        ----------
        query : str
            The user's natural-language question or task description.

        Returns
        -------
        str
            Generated explanation, code, debug fix, refactoring, or tests.
        """
        intent = self._router.classify(query)
        logger.info("Processing query | intent=%s | session=%s", intent, self.session_id)

        context = self._retrieve_context(query, intent)

        response = self._invoke_llm(query=query, context=context, intent=intent)

        return response

    def prime_bm25(self, documents: list[Document]) -> None:
        """
        Seed the BM25 index with *documents* from the dataset.

        Call this once after ingesting HumanEval so BM25 is ready.
        """
        self._hybrid_retriever.fit_bm25(documents)
        logger.info("BM25 index primed with %d documents.", len(documents))


    def _retrieve_context(self, query: str, intent: str) -> str:
        """
        Decide whether to retrieve and, if so, run the full hybrid pipeline.

        For intents that don't need retrieval (Explain, Debug, Refactor), the
        user's own code in the query IS the context — no DB lookup needed.
        """
        if not self._router.needs_retrieval(intent):
            logger.debug("Intent=%s → skipping retrieval.", intent)
            return ""

        result = self._self_learning.run_learning_loop(query)

        if result.warning:
            logger.warning("Self-learning warning: %s", result.warning)

        if result.is_known and result.documents:
            return self._format_context(result.documents)

        docs = self._hybrid_retriever.retrieve(query)
        return self._format_context(docs)

    @staticmethod
    def _format_context(documents: list[Document]) -> str:
        """Join document contents with a clear separator for the prompt."""
        if not documents:
            return "No relevant examples found."
        return "\n\n── Example ──\n\n".join(doc.page_content for doc in documents)

    def _invoke_llm(self, *, query: str, context: str, intent: str) -> str:
        """
        Build the intent-specific chain and invoke it with full session history.

        Pulls messages from SessionMemory, injects into the prompt,
        then saves the new turn back into the session after the response.
        """
        history = self._memory.get_messages()

        prompt = build_prompt(intent)
        chain = prompt | codegen_llm

        response = chain.invoke(
            {
                "chat_history": history,
                "context": context,
                "query": query,
            }
        )

        self._memory.save_turn(user=query, ai=response.content)

        return response.content
