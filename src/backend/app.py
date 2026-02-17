from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from src.backend.config import settings
from src.backend.models.schemas import HealthResponse, InfoResponse
import structlog

logger = structlog.get_logger()

app = FastAPI(
    title=settings.app_name,
    version=settings.version,
    description=settings.description,
    openapi_url="/api/openapi.json",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
frontend_dir = Path(__file__).parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=frontend_dir), name="static")


@app.get("/", tags=["Root"])
async def root() -> FileResponse:
    """Root endpoint serving landing page."""
    index_path = frontend_dir / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {
        "name": settings.app_name,
        "version": settings.version,
        "status": "operational",
        "documentation": "/api/docs",
    }


@app.get("/api/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    """Health check endpoint for service monitoring."""
    import httpx

    logger.info("health_check_requested")

    ollama_connected = False
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            response = await client.get(
                f"{settings.ollama_base_url}/api/tags",
            )
            ollama_connected = response.status_code == 200
    except Exception:
        logger.warning("ollama_not_ready")

    from pathlib import Path

    index_exists = (Path(settings.rag_index_dir) / "index.faiss").exists()

    return HealthResponse(
        status="healthy",
        timestamp=datetime.now(),
        ollama_connected=ollama_connected,
        data_indexed=index_exists,
    )


@app.get("/api/info", response_model=InfoResponse, tags=["Info"])
async def app_info() -> InfoResponse:
    """Return application metadata."""
    return InfoResponse(
        name=settings.app_name,
        version=settings.version,
        description=settings.description,
        ollama_model=settings.ollama_model,
    )


# Register routes
from src.backend.routes import chat

app.include_router(chat.router, tags=["Chat"])

# TODO: Add additional routes
# from src.backend.routes import scenarios, data_explorer
# app.include_router(scenarios.router, prefix="/api/scenarios", tags=["Scenarios"])
# app.include_router(data_explorer.router, prefix="/api/data", tags=["Data Explorer"])
