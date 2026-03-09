"""
app/utils/decorators.py
────────────────────
Reusable decorators used across the project:
  - @log_call        → prints function name + args on entry
  - @handle_errors   → catches exceptions and returns a fallback value
  - @validate_input  → checks that required string args are non-empty
"""

import functools
import logging
from typing import Any, Callable, TypeVar

logger = logging.getLogger(__name__)
F = TypeVar("F", bound=Callable[..., Any])


def log_call(func: F) -> F:
    """Log function name and positional args every time it is called."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        logger.debug("[CALL] %s | args=%s kwargs=%s", func.__name__, args, kwargs)
        return func(*args, **kwargs)

    return wrapper  # type: ignore[return-value]


def handle_errors(fallback: Any = None) -> Callable[[F], F]:
    """
    Catch any exception raised by the decorated function.

    Parameters
    ----------
    fallback:
        Value returned when an exception is caught.
    """

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                logger.error("[ERROR] %s raised %s: %s", func.__name__, type(exc).__name__, exc)
                return fallback

        return wrapper  # type: ignore[return-value]

    return decorator


def validate_input(*arg_names: str) -> Callable[[F], F]:
    """
    Raise ValueError if any of the listed keyword arguments are empty strings.

    Usage
    -----
    @validate_input("query", "code")
    def my_func(query: str, code: str): ...
    """

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for name in arg_names:
                value = kwargs.get(name)
                if value is not None and not str(value).strip():
                    raise ValueError(f"Argument '{name}' must not be empty.")
            return func(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator
