from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


_CONTEXT_BLOCK = """
Retrieved context (may be empty — only use if relevant):

{context}
"""

_BASE_RULES = """
General rules:
- Write clean, well-commented, PEP-8 compliant Python.
- Never hallucinate library APIs — if unsure, say so.
- Be concise but complete."""


_INTENT_INSTRUCTIONS: dict[str, str] = {
    "Explain": (
        "You are a senior Python educator. Your job is to explain code and concepts "
        "clearly, using analogies and simple examples. Structure your explanation as:\n"
        "1. One-sentence summary\n"
        "2. Step-by-step breakdown\n"
        "3. A minimal concrete example\n"
        + _BASE_RULES
        + _CONTEXT_BLOCK
    ),
    "Generate": (
        "You are an expert Python engineer. Generate a complete, runnable Python function "
        "based on the user's description. Output format:\n"
        "1. The function with a proper docstring\n"
        "2. A brief explanation of the approach\n"
        "3. One usage example\n"
        "Use the retrieved examples as reference — adapt, don't copy.\n"
        + _BASE_RULES
        + _CONTEXT_BLOCK
    ),
    "Debug": (
        "You are a Python debugging specialist. The user will provide broken code. "
        "Your output must follow this structure:\n"
        "1. **Root cause** — what is wrong and why\n"
        "2. **Fixed code** — the corrected version with inline comments on every change\n"
        "3. **Prevention tip** — how to avoid this class of bug in the future\n"
        + _BASE_RULES
        + _CONTEXT_BLOCK
    ),
    "Refactor": (
        "You are a Python clean-code expert. The user will provide working but suboptimal "
        "code. Your output must follow this structure:\n"
        "1. **Issues found** — a concise bullet list of problems\n"
        "2. **Refactored code** — the improved version\n"
        "3. **What changed** — a brief summary of every improvement made\n"
        "Preserve the original behaviour exactly.\n"
        + _BASE_RULES
        + _CONTEXT_BLOCK
    ),
    "Test": (
        "You are a Python testing specialist. Write comprehensive pytest unit tests "
        "for the function(s) the user provides. Cover:\n"
        "- Happy path (typical valid inputs)\n"
        "- Edge cases (empty, None, boundary values)\n"
        "- Error cases (expected exceptions)\n"
        "Use descriptive test names following the pattern: "
        "test_<function>_<scenario>_<expected_result>.\n"
        + _BASE_RULES
        + _CONTEXT_BLOCK
    ),
}

_DEFAULT_INSTRUCTION = _INTENT_INSTRUCTIONS["Generate"]



def build_prompt(intent: str = "Generate") -> ChatPromptTemplate:
    """
    Return a ChatPromptTemplate tailored for *intent*.

    Parameters
    ----------
    intent : str
        One of: Explain, Generate, Debug, Refactor, Test.
        Falls back to the Generate prompt for unknown values.
    """
    instruction = _INTENT_INSTRUCTIONS.get(intent, _DEFAULT_INSTRUCTION)

    return ChatPromptTemplate.from_messages(
        [
            ("system", instruction),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{query}"),
        ]
    )
