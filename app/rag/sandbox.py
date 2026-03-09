from __future__ import annotations

import ast
import logging
import threading
from dataclasses import dataclass
from typing import Optional

from RestrictedPython import compile_restricted, safe_globals

#from config import settings
from app.config.settings import settings

logger = logging.getLogger(__name__)


@dataclass
class SandboxResult:
    """Outcome of a sandbox execution attempt."""
    success: bool
    error: Optional[str] = None



class _ExecResult:
    """Shared container so the worker thread can pass its result back."""
    success: bool = True
    error: Optional[str] = None


def _run_restricted(byte_code, result: _ExecResult) -> None:
    """Target function for the timeout thread — runs the restricted code."""
    try:
        restricted_ns = {
            **safe_globals,
            "__builtins__": safe_globals["__builtins__"],
        }
        exec(byte_code, restricted_ns)  # noqa: S102
    except Exception as exc:  # noqa: BLE001
        result.success = False
        result.error = f"RuntimeError: {type(exc).__name__}: {exc}"



def validate_code(code: str) -> SandboxResult:
    """
    Validate *code* in two stages: AST parse, then restricted execution.

    Cross-platform: uses a daemon thread for timeout instead of SIGALRM,
    so it works correctly on both Windows and Linux/Mac.

    Parameters
    ----------
    code : str
        Python source code provided by the user.

    Returns
    -------
    SandboxResult
        .success = True  — code is syntactically valid and ran without errors.
        .success = False — .error contains a human-readable explanation.
    """
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return SandboxResult(success=False, error=f"SyntaxError: {exc}")

    try:
        byte_code = compile_restricted(code, filename="<sandbox>", mode="exec")
    except Exception as exc:  
        return SandboxResult(success=False, error=f"Compile error: {exc}")

    result = _ExecResult()
    thread = threading.Thread(
        target=_run_restricted,
        args=(byte_code, result),
        daemon=True,  
    )
    thread.start()
    thread.join(timeout=settings.SANDBOX_TIMEOUT)

    if thread.is_alive():
        logger.warning("Sandbox: code timed out after %ds.", settings.SANDBOX_TIMEOUT)
        return SandboxResult(success=False, error="Code exceeded time limit.")

    if not result.success:
        return SandboxResult(success=False, error=result.error)

    return SandboxResult(success=True)
