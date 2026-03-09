import logging
from fastapi import FastAPI

from app.api.endpoints import router as query_router

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAG Code Generation API",
    description="An AI-powered programming assistant API built with LangGraph and FastAPI.",
    version="1.0.0"
)

app.include_router(query_router, prefix="/api/v1")


@app.get("/health", tags=["Health"])
async def health_check() -> dict:
    """
    Simple health check endpoint to verify the API is running.
    """
    return {
        "status": "healthy", 
        "message": "API is up and running!"
    }