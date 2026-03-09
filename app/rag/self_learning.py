from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

from langchain_core.documents import Document

#from config import settings
from app.config.settings import settings
from app.rag.sandbox import validate_code
from app.rag.vector_store import VectorStore
from app.utils import log_call, handle_errors, validate_input

if TYPE_CHECKING:
    
    from rag.retrieval import HybridRetriever

logger = logging.getLogger(__name__)


@dataclass
class TeachingInput:
    """Structured data collected from the user during the teaching dialog."""
    function_name: str
    code: str
    explanation: str
    example: str = ""


@dataclass
class LearningResult:
    """Outcome of a full self-learning loop iteration."""
    is_known: bool
    confidence: float
    documents: list[Document] = field(default_factory=list)
    
    warning: Optional[str] = None


class SelfLearningRAG:
    """
    Self-learning wrapper around HybridRetriever.

    Detects knowledge gaps, collects structured user input, validates the
    submitted code, deduplicates, and persists new knowledge to Chroma.
    """

    def __init__(self, hybrid_retriever: "HybridRetriever") -> None:
        self._retriever = hybrid_retriever
        
        self._known_functions: set[str] = set()

    

    @log_call
    def retrieve_with_confidence(
        self, query: str
    ) -> tuple[list[Document], float]:
        """
        Run hybrid retrieval and return (documents, confidence_score).

        Confidence is the semantic similarity of the single best Chroma hit,
        independent of BM25, so it reflects pure semantic closeness.
        """
        return self._retriever.retrieve_with_confidence(query)

    

    @staticmethod
    def request_teaching(query: str) -> TeachingInput:
        """
        Prompt the user for structured knowledge about *query*.

        Collects function_name, code, explanation, and an optional example
        as separate inputs so each field can be validated independently.
        """
        print(
            f"\n I don't know enough about: '{query}'\n"
            "Please teach me — I'll ask for each piece separately.\n"
        )

        def _read_block(prompt: str) -> str:
            """Read multi-line input until the user enters a blank line."""
            print(f"{prompt} (blank line to finish):")
            lines: list[str] = []
            while True:
                line = input()
                if line == "":
                    break
                lines.append(line)
            return "\n".join(lines)

        function_name = input(" Function name: ").strip()
        code = _read_block(" Code")
        explanation = _read_block(" Explanation")
        example = _read_block(" Example usage (optional — press Enter to skip)")

        return TeachingInput(
            function_name=function_name,
            code=code,
            explanation=explanation,
            example=example,
        )


    @log_call
    @validate_input("function_name", "code", "explanation")
    def learn_new_function(
        self,
        *,
        function_name: str,
        code: str,
        explanation: str,
        example: str = "",
    ) -> tuple[bool, Optional[str]]:
        """
        Validate, deduplicate, and store a new function in the knowledge base.

        Returns
        -------
        (success, warning_message)
            success = True and warning = None on a clean store.
            success = False and warning = reason string on rejection.
        """
        if function_name.lower() in self._known_functions:
            msg = f"Function '{function_name}' is already in the knowledge base — skipping."
            logger.warning(msg)
            return False, msg

        result = validate_code(code)
        if not result.success:
            msg = f"Code rejected by sandbox: {result.error}"
            logger.warning(msg)
            return False, msg

        document_text = (
            f"Function: {function_name}\n\n"
            f"Code:\n{code}\n\n"
            f"Explanation:\n{explanation}\n"
            + (f"\nExample:\n{example}" if example else "")
        )

        doc = Document(
            page_content=document_text,
            metadata={
                "function_name": function_name,
                "type": "user_taught",
                "source": "self_learning",
            },
        )

        self._retriever.add_documents([doc])
        self._known_functions.add(function_name.lower())

        logger.info(" Learned new function: '%s'", function_name)
        return True, None


    @log_call
    def run_learning_loop(self, query: str) -> LearningResult:
        """
        Execute the complete self-learning RAG loop for a single query.

        Returns
        -------
        LearningResult
            .is_known   = True  → .documents contains context for the LLM.
            .is_known   = False → teaching flow was triggered; result stored.
            .warning    = set if storing failed (sandbox rejection / duplicate).
        """
        documents, confidence = self.retrieve_with_confidence(query)
        is_known = confidence >= settings.CONFIDENCE_THRESHOLD

        if is_known:
            return LearningResult(
                is_known=True,
                confidence=confidence,
                documents=documents,
            )

        teaching = self.request_teaching(query)

        if not teaching.code.strip():
            return LearningResult(
                is_known=False,
                confidence=confidence,
                warning="User provided no code — nothing was stored.",
            )

        success, warning = self.learn_new_function(
            function_name=teaching.function_name,
            code=teaching.code,
            explanation=teaching.explanation or f"User-provided answer to: {query}",
            example=teaching.example,
        )

        if success:
            print(f"\n Learned '{teaching.function_name}' successfully!\n")

        return LearningResult(
            is_known=False,
            confidence=confidence,
            warning=warning,
        )
