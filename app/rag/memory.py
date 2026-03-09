from __future__ import annotations

import uuid
import logging
from typing import Optional

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import BaseMessage

logger = logging.getLogger(__name__)


class SessionMemory:
    """
    Wrapper around InMemoryChatMessageHistory with an explicit session_id.

    Attributes
    ----------
    session_id : str
        Unique identifier for this conversation session.
        Auto-generated as a UUID if not provided.
    _history : InMemoryChatMessageHistory
        The underlying LangChain message store.
    """

    def __init__(self, session_id: Optional[str] = None) -> None:
        self.session_id: str = session_id or str(uuid.uuid4())
        self._history = InMemoryChatMessageHistory()
        logger.info("Session started — id=%s", self.session_id)

    
    def get_messages(self) -> list[BaseMessage]:
        """Return all messages in this session (used to inject into prompt)."""
        return self._history.messages

   
    def add_user_message(self, content: str) -> None:
        """Append a HumanMessage to the session history."""
        self._history.add_user_message(content)

    def add_ai_message(self, content: str) -> None:
        """Append an AIMessage to the session history."""
        self._history.add_ai_message(content)

    def save_turn(self, *, user: str, ai: str) -> None:
        """
        Save one full turn (user + AI) in a single call.

        This is the method called by the pipeline after every answer.
        """
        self.add_user_message(user)
        self.add_ai_message(ai)
        logger.debug(
            "Turn saved to session %s — history length=%d",
            self.session_id,
            len(self._history.messages),
        )


    def clear(self) -> None:
        """Wipe all messages from this session."""
        self._history.clear()
        logger.info("Session %s cleared.", self.session_id)

    def __len__(self) -> int:
        """Return the total number of messages in this session."""
        return len(self._history.messages)

    def __repr__(self) -> str:
        return f"SessionMemory(session_id={self.session_id!r}, messages={len(self)})"


def build_memory(session_id: Optional[str] = None) -> SessionMemory:
   
    return SessionMemory(session_id=session_id)
