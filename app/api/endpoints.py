import logging
from fastapi import APIRouter, HTTPException

from app.schemas.payloads import QueryRequest, QueryResponse, LearnRequest, LearnResponse
from app.graph.pipeline import LangGraphCodeGenPipeline

logger = logging.getLogger(__name__)
router = APIRouter()


try:
    pipeline = LangGraphCodeGenPipeline()
except Exception as e:
    logger.error(f"Failed to initialize LangGraphCodeGenPipeline: {e}")
    pipeline = None

@router.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    if not pipeline:
        raise HTTPException(status_code=500, detail="AI Pipeline not initialized.")

    try:
    
        result = pipeline.answer(request.prompt)
        return QueryResponse(
            mode=result["mode"],
            final_response=result["final_response"]
        )
    except Exception as e:
        logger.error(f"Execution error: {e}")
        raise HTTPException(status_code=500, detail="Internal processing error.")

@router.post("/learn", response_model=LearnResponse)
async def learn_new_code(request: LearnRequest):
    if not pipeline:
        raise HTTPException(status_code=500, detail="AI Pipeline not initialized.")

    try:
        
        success, warning = pipeline.self_learning.learn_new_function(
            function_name=request.function_name,
            code=request.code,
            explanation=request.explanation,
            example=request.example
        )
        
        if not success:
            return LearnResponse(
                status="failed",
                message=warning or "Code validation failed."
            )
            
        return LearnResponse(
            status="success",
            message=f"Function '{request.function_name}' learned successfully."
        )
        
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"Learning error: {e}")
        raise HTTPException(status_code=500, detail="Internal learning error.")