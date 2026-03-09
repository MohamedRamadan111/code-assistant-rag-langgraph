import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    """Singleton-style settings object built from environment variables."""

    OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"

    EMBEDDING_MODEL: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    CODE_GEN_MODEL: str = os.getenv("CODE_GEN_MODEL", "meta-llama/llama-3-8b-instruct")
    ROUTER_MODEL: str = os.getenv(
        "ROUTER_MODEL", "meta-llama/llama-3-8b-instruct"
    )

    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    CHROMA_COLLECTION: str = "humaneval_code"

    
    RETRIEVAL_TOP_K: int = 3
    CONFIDENCE_THRESHOLD: float = float(
        os.getenv("CONFIDENCE_THRESHOLD", "0.7")
    )

    
    HYBRID_CANDIDATE_K: int = int(os.getenv("HYBRID_CANDIDATE_K", "10"))
    SEMANTIC_WEIGHT: float = float(os.getenv("SEMANTIC_WEIGHT", "0.6"))
    RERANKER_MODEL: str = os.getenv(
        "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
    RERANKER_TOP_K: int = int(os.getenv("RERANKER_TOP_K", "3"))

    MEMORY_MAX_TOKENS: int = 2000

    
    SANDBOX_TIMEOUT: int = int(os.getenv("SANDBOX_TIMEOUT", "5"))


settings = Settings()
