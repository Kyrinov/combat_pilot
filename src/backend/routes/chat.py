from __future__ import annotations

import json
import re
from pathlib import Path
from typing import AsyncGenerator, Optional
from fastapi import APIRouter, HTTPException, Request, status
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from jinja2 import Template
from pydantic import BaseModel, Field

from src.backend.config import settings
from src.backend.models.schemas import TacticalQuery, TacticsResponse
from src.backend.services.llm_service import LLMService, LLMServiceError
import structlog

app_dir = Path(__file__).parent.parent.parent / "frontend"
templates = Jinja2Templates(directory=app_dir / "templates")

logger = structlog.get_logger()

router = APIRouter(prefix="/api/chat", tags=["Chat"])

# --- RAG singleton (loaded once, reused across requests) ---
_retriever = None
_rag_loaded = False


def _get_retriever():
    """Lazy-load the RAG retriever singleton.

    Returns the Retriever if the FAISS index exists on disk, else None.
    Only attempts to load once — if it fails, returns None on all future calls.
    """
    global _retriever, _rag_loaded
    if _rag_loaded:
        return _retriever

    _rag_loaded = True
    index_dir = Path(settings.rag_index_dir)
    if not (index_dir / "index.faiss").exists():
        logger.info("rag_index_not_found", path=str(index_dir))
        return None

    try:
        from src.rag.index import FAISSIndex
        from src.rag.embedder import EmbeddingService
        from src.rag.retriever import Retriever

        index = FAISSIndex.from_disk(str(index_dir))
        embedder = EmbeddingService()
        _retriever = Retriever(index=index, embedder=embedder)
        logger.info("rag_retriever_loaded", vectors=index.size)
    except Exception as e:
        logger.warning("rag_init_failed", error=str(e))
        _retriever = None

    return _retriever


class ChatRequest(BaseModel):
    """Chat request with user input."""

    message: str = Field(..., description="User message")
    scenario_name: Optional[str] = Field(None, description="Optional scenario name")


class ChatResponse(BaseModel):
    """Chat response."""

    message: str
    scenario_name: Optional[str]
    timestamp: str


@router.post(
    "/tactical-query",
    response_model=TacticsResponse,
    status_code=status.HTTP_200_OK,
    summary="Get tactical advice",
    description="Submit a tactical situation for analysis with RAG context",
    tags=["Chat"],
)
async def submit_tactical_query(query: TacticalQuery) -> TacticsResponse:
    """Submit a tactical situation for LLM-based analysis with RAG context.

    This endpoint analyzes the commander's situation using the GLM-4.7-Flash
    LLM to provide historically-informed tactical recommendations, optionally
    augmented with retrieved historical data from the knowledge base.

    Args:
        query: Validated tactical query with situation description.

    Returns:
        Structured tactical response with analysis and courses of action.

    Raises:
        HTTPException: If LLM service fails (status 503).
    """
    logger.info(
        "tactical_query_received",
        scenario_name=query.scenario_name,
        situation_length=len(query.situation),
    )

    try:
        llm_service = LLMService()

        # Retrieve RAG context using the singleton retriever
        rag_context = None
        retriever = _get_retriever()
        if retriever:
            try:
                retrieved_results = retriever.search(query.situation, top_k=5)
                rag_context = retriever.format_context(retrieved_results)
                logger.info(
                    "rag_search_complete",
                    context_length=len(rag_context),
                    results=len(retrieved_results),
                )
            except Exception as e:
                logger.warning("rag_search_failed", error=str(e))

        # Generate analysis with optional RAG context
        result = await llm_service.generate_analysis(
            situation=query.situation,
            rag_context=rag_context,
        )

        # Parse the analysis into structured response
        raw_analysis = result["analysis"]
        response_data = parse_llm_response(raw_analysis)

        # Determine status - use raw analysis text and parsed situation_assessment
        has_content = bool(raw_analysis) or bool(
            response_data.get("situation_assessment")
        )
        status_type = "success" if has_content else "error"
        error_message = response_data.get("error") if status_type == "error" else None

        return TacticsResponse(
            status=status_type,
            scenario_name=query.scenario_name,
            analysis=raw_analysis if has_content else None,
            courses_of_action=response_data.get("courses_of_action"),
            confidence=response_data.get("confidence"),
            citations=response_data.get("citations"),
            error=error_message,
        )

    except LLMServiceError as e:
        logger.error(
            "llm_service_error", scenario_name=query.scenario_name, error=str(e)
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "LLM service unavailable",
                "message": str(e),
                "status": "error",
            },
        ) from e

    except Exception as e:
        logger.exception("unexpected_error", scenario_name=query.scenario_name)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": "Internal server error",
                "status": "error",
            },
        ) from e


def parse_llm_response(analysis: str) -> dict:
    """Parse LLM response to extract structured tactical data.

    Args:
        analysis: Raw analysis text from LLM.

    Returns:
        Dictionary with parsed content and metadata.
    """
    sections = {
        "situation_assessment": None,
        "historical_context": None,
        "courses_of_action": [],
        "recommendation": None,
        "information_gaps": None,
        "error": None,
    }

    confidence_levels = ["HIGH", "MEDIUM", "LOW"]
    confidence = None

    lines = analysis.strip().split("\n")
    current_coa: Optional[dict] = None
    in_coa = False
    in_recommendation = False

    for line in lines:
        processed_line = line.strip()

        # Collect text for situation assessment (only before COA section starts)
        if sections["situation_assessment"] is None and not in_coa:
            if not processed_line.startswith("**") and processed_line:
                if not sections["situation_assessment"]:
                    sections["situation_assessment"] = processed_line
                else:
                    sections["situation_assessment"] += " " + processed_line
                # Extract confidence inline if this is a CONFIDENCE line
                if processed_line.startswith("CONFIDENCE:"):
                    for conf in confidence_levels:
                        if conf in processed_line.upper():
                            confidence = conf
                            break
                continue

        # Detect COA section
        if processed_line.startswith("**COURSES OF ACTION**"):
            in_coa = True
            in_recommendation = False
            continue

        # Collect COA components (concept, advantages, disadvantages, risk level)
        if in_coa and not in_recommendation and processed_line.startswith("3."):
            if current_coa:
                sections["courses_of_action"].append(current_coa)
            current_coa = {
                "concept": processed_line.replace("3.", "").strip(),
                "advantages": [],
                "disadvantages": [],
                "risk_level": None,
            }

        elif processed_line.startswith("Advantages:"):
            if current_coa:
                adv_text = processed_line.split(":", 1)[1].strip()
                current_coa["advantages"] = [a.strip() for a in adv_text.split(",")]
        elif processed_line.startswith("Disadvantages:"):
            if current_coa:
                dis_text = processed_line.split(":", 1)[1].strip()
                current_coa["disadvantages"] = [d.strip() for d in dis_text.split(",")]
        elif processed_line.startswith("Risk Level:"):
            if current_coa:
                risk = processed_line.split(":", 1)[1].strip()
                risk = risk.replace("LEVEL:", "").strip()
                current_coa["risk_level"] = risk

        else:
            # Confidence detection — only runs if no other field matched (COA fields)
            if (
                "CONFIDENCE:" in processed_line or "CONFIDENCE " in processed_line
            ) and (any(conf in processed_line.upper() for conf in confidence_levels)):
                # Extract the confidence level from the line
                for conf in confidence_levels:
                    if conf in processed_line.upper():
                        confidence = conf
                        break
                continue

        # Process Recommendation marker AFTER COA components are fully extracted
        if processed_line.startswith("**RECOMMENDATION**"):
            if current_coa:
                sections["courses_of_action"].append(current_coa)
            current_coa = None
            in_coa = False
            in_recommendation = True

            recommendation_text = ""

            for next_line in lines[lines.index(line) + 1 :]:
                next_line_stripped = next_line.strip()

                # Add line after starting first non-empty, non-COA line
                if (
                    recommendation_text
                    and next_line_stripped
                    and not next_line_stripped.startswith("**")
                ):
                    recommendation_text += next_line_stripped + "\n"
                elif next_line_stripped and not next_line_stripped.startswith("**"):
                    recommendation_text += next_line_stripped + "\n"
                elif next_line_stripped.startswith("**"):
                    break

            sections["recommendation"] = (
                recommendation_text.strip() or "No recommendation provided"
            )
            continue

    # Add final COA if still being built
    if current_coa:
        sections["courses_of_action"].append(current_coa)

    # Set error if no analysis
    if not any(sections.values()):
        sections["error"] = "Failed to parse LLM response"

    sections["confidence"] = confidence

    # Strip whitespace from situation_assessment
    if sections["situation_assessment"]:
        sections["situation_assessment"] = sections["situation_assessment"].strip()

    # Default recommendation if none provided
    if not sections["recommendation"]:
        sections["recommendation"] = "No recommendation provided"

    return sections


@router.get("/", response_class=HTMLResponse)
async def chat_page(request: Request) -> str:
    """Render the chat interface page."""
    return templates.TemplateResponse("chat.html", {"request": request})


@router.post(
    "/stream",
    tags=["Chat"],
    response_model=None,
)
async def stream_chat(request: Request) -> AsyncGenerator[str, None]:
    """Stream chat response for real-time UI updates.

    Args:
        request: Chat request with user message.

    Yields:
        Server-sent events with partial responses.
    """
    body = await request.json()
    message = body.get("message", "")
    scenario_name = body.get("scenario_name", "")

    logger.info("stream_chat_requested", scenario_name=scenario_name)

    try:
        llm_service = LLMService()

        import httpx

        async with httpx.AsyncClient(timeout=600.0) as client:
            async with client.stream(
                "POST",
                f"{settings.ollama_base_url}/api/generate",
                json={
                    "model": settings.ollama_model,
                    "prompt": f"""Provide tactical analysis for:
{message}

In this format:
1. SITUATION ASSESSMENT — Restate the tactical problem
2. HISTORICAL CONTEXT — Relevant Vietnam parallels
3. COURSES OF ACTION — 2-3 COAs with risks
4. RECOMMENDATION — Preferred option (ADVISORY)
5. INFORMATION GAPS — What additional info is needed""",
                    "stream": True,
                    "options": {
                        "temperature": 0.3,
                        "top_p": 0.9,
                        "num_ctx": 16384,
                    },
                },
            ) as response:
                if response.status_code != 200:
                    yield f"data: {{'error': 'Stream failed'}}\n\n"
                    return

                logger.info("stream_started")

                async for chunk in response.aiter_lines():
                    if chunk:
                        yield f"data: {json.dumps({'text': chunk})}\n\n"

                logger.info("stream_complete")

    except Exception as e:
        logger.error("stream_error", error=str(e))
        yield f"data: {json.dumps({'error': str(e)})}\n\n"
