from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import settings
from app.core.ollama_client import (
    initialize_ollama_clients,
    close_ollama_clients,
)
from app.api.qa import router as qa_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage shared Ollama HTTP clients."""

    await initialize_ollama_clients()

    try:
        yield
    finally:
        await close_ollama_clients()


app = FastAPI(
    title=settings.app_name,
    description=(
        "An English-only AI-powered HR policy assistant "
        "using Retrieval-Augmented Generation (RAG)."
    ),
    version=settings.app_version,
    lifespan=lifespan,
)


app.include_router(qa_router)


@app.get("/")
async def root():
    return {
        "message": f"Welcome to the {settings.app_name} API",
        "status": "running",
        "version": settings.app_version,
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "application": settings.app_name,
    }
