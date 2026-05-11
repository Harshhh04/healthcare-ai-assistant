"""
main.py — FastAPI application entry point for the Healthcare AI Assistant.
Defines all API endpoints, middleware, and startup events.
"""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator

from app.embeddings import ingest_documents
from app.agent import route_question

# ------------------------------------------------------------------ #
# Logging configuration
# ------------------------------------------------------------------ #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
# Lifespan event handler (replaces deprecated @app.on_event)
# ------------------------------------------------------------------ #
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle application startup and shutdown events."""
    logger.info("Healthcare AI Assistant started and ready to serve requests.")
    yield
    logger.info("Healthcare AI Assistant is shutting down.")


# ------------------------------------------------------------------ #
# FastAPI app initialization
# ------------------------------------------------------------------ #
app = FastAPI(
    title="Healthcare AI Assistant",
    description=(
        "A RAG-powered healthcare information assistant backed by Ollama (llama3.2), "
        "ChromaDB, and LangChain."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ------------------------------------------------------------------ #
# Request logging middleware
# ------------------------------------------------------------------ #
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """
    Middleware that logs the HTTP method, path, and response time
    for every incoming request.
    """
    start_time = time.time()
    response = await call_next(request)
    duration_ms = (time.time() - start_time) * 1000
    logger.info(
        "REQUEST  %s %s  →  %d  (%.2f ms)",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    return response


# ------------------------------------------------------------------ #
# Request / Response schemas
# ------------------------------------------------------------------ #
class AskRequest(BaseModel):
    """Request body for the /ask endpoint."""

    question: str

    @field_validator("question")
    @classmethod
    def question_must_not_be_empty(cls, value: str) -> str:
        """Validate that the question field is not an empty or whitespace-only string."""
        if not value or not value.strip():
            raise ValueError("question must not be empty.")
        return value.strip()


# ------------------------------------------------------------------ #
# Endpoints
# ------------------------------------------------------------------ #
@app.get("/health", summary="Health Check", tags=["System"])
async def health_check():
    """
    Simple health check endpoint to verify the service is running.

    Returns:
        JSON with status 'ok' and a descriptive message.
    """
    return {"status": "ok", "message": "Healthcare AI Assistant is running"}


@app.post("/ingest", summary="Ingest Documents", tags=["Data"])
async def ingest():
    """
    Trigger document ingestion: load all .txt and .pdf files from the data
    directory, generate embeddings, and persist them in ChromaDB.

    Returns:
        JSON with a success message and the count of chunks stored.

    Raises:
        HTTPException 500: If ingestion fails for any reason.
    """
    logger.info("POST /ingest called.")
    try:
        chunks_stored = ingest_documents()
        logger.info("Ingestion complete. Chunks stored: %d", chunks_stored)
        return {
            "message": "Ingestion complete",
            "chunks_stored": chunks_stored,
        }
    except Exception as exc:
        logger.exception("Ingestion failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(exc)}")


@app.post("/ask", summary="Ask a Question", tags=["AI"])
async def ask(request: AskRequest):
    """
    Route a patient question through the agent and return an answer with
    supporting sources and confidence level.

    Args:
        request: AskRequest body containing the patient's question.

    Returns:
        JSON with answer, sources, confidence, and detected intent.

    Raises:
        HTTPException 422: If the question field is empty (validation error).
        HTTPException 500: If the agent fails to process the question.
    """
    logger.info("POST /ask called. Question: %s", request.question[:80])
    try:
        result = route_question(request.question)
        return {
            "answer": result.get("answer", ""),
            "sources": result.get("sources", []),
            "confidence": result.get("confidence", "unknown"),
            "intent": result.get("intent", "unknown"),
        }
    except Exception as exc:
        logger.exception("Failed to process question: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred while processing your question: {str(exc)}",
        )


# ------------------------------------------------------------------ #
# Global exception handler
# ------------------------------------------------------------------ #
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """
    Catch-all exception handler for any unhandled server errors.
    Returns a structured JSON error response rather than a raw traceback.
    """
    logger.exception("Unhandled exception on %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred. Please try again later."},
    )
