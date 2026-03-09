from __future__ import annotations

import logging

from langchain_core.prompts import PromptTemplate

from app.rag.llm_client import router_llm
from app.utils import log_call, handle_errors

logger = logging.getLogger(__name__)


INTENT_EXPLAIN = "Explain"
INTENT_GENERATE = "Generate"
INTENT_DEBUG = "Debug"
INTENT_REFACTOR = "Refactor"
INTENT_TEST = "Test"

VALID_INTENTS: frozenset[str] = frozenset(
    {INTENT_EXPLAIN, INTENT_GENERATE, INTENT_DEBUG, INTENT_REFACTOR, INTENT_TEST}
)

RETRIEVAL_INTENTS: frozenset[str] = frozenset({INTENT_GENERATE, INTENT_TEST})


_ROUTER_PROMPT = PromptTemplate.from_template(
    """
You are a strict intent classification engine for a Python coding assistant.

Your task:
Classify the user's query into EXACTLY ONE of the following intents:

Explain   → The user wants a conceptual explanation, clarification, or how something works.
Generate  → The user wants new Python code written from a description.
Debug     → The user provides broken/buggy code and wants it fixed.
Refactor  → The user provides working code and wants it improved, optimized, or cleaned.
Test      → The user wants unit tests written for existing code.

Intent Selection Rules:

1) If the user provides code AND asks to fix errors, exceptions, or incorrect behavior → Debug.
2) If the user provides code AND asks to improve readability, performance, structure, or style → Refactor.
3) If the user provides code AND asks for unit tests → Test.
4) If the user does NOT provide code and asks to write something from scratch → Generate.
5) If the user asks for an explanation of code, a concept, or output → Explain.
6) If multiple intents appear possible, choose the MOST SPECIFIC one.
7) If still uncertain, default to Generate.

Strict Output Rules:
- Output ONLY one word from: Explain, Generate, Debug, Refactor, Test
- No punctuation.
- No extra text.
- No reasoning.
- No formatting.

User Query:
{query}

Intent:
"""
)


class IntentRouter:
    """Classifies user queries into one of five intents using an LLM."""

    def __init__(self) -> None:
        self._chain = _ROUTER_PROMPT | router_llm

    @log_call
    @handle_errors(fallback=INTENT_GENERATE)
    def classify(self, query: str) -> str:
        """
        Return the predicted intent for *query*.

        Falls back to 'Generate' on any LLM/network error so the pipeline
        keeps running without interruption.
        """
        response = self._chain.invoke({"query": query})
        intent = response.content.strip().capitalize()

        for valid in VALID_INTENTS:
            if intent.lower().startswith(valid.lower()):
                intent = valid
                break

        if intent not in VALID_INTENTS:
            logger.warning(
                "Unexpected intent '%s' from router; defaulting to Generate.", intent
            )
            return INTENT_GENERATE

        logger.info("Intent classified as: %s", intent)
        return intent

    @staticmethod
    def needs_retrieval(intent: str) -> bool:
        """Return True if this intent should trigger vector DB retrieval."""
        return intent in RETRIEVAL_INTENTS
