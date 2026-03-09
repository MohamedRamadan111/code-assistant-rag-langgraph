from langchain_openai import ChatOpenAI

#from config import settings
from app.config.settings import settings


#def _make_llm(model: str, temperature: float = 0.2) -> ChatOpenAI:
#    """Return a ChatOpenAI instance routed through OpenRouter."""
#    return ChatOpenAI(
#        model=model,
#        temperature=temperature,
#        openai_api_key=settings.OPENROUTER_API_KEY,
#        openai_api_base=settings.OPENROUTER_BASE_URL,
#    )



def _make_llm(model: str, temperature: float = 0.2) -> ChatOpenAI:
    """Return a ChatOpenAI instance with mandatory OpenRouter headers."""
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        openai_api_key=settings.OPENROUTER_API_KEY,
        openai_api_base="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": "http://localhost:8000", 
            "X-Title": "ITI_RAG_Project",
        }
    )

router_llm = _make_llm("meta-llama/llama-3-8b-instruct", temperature=0.0)
codegen_llm = _make_llm("meta-llama/llama-3-8b-instruct", temperature=0.2)