from __future__ import annotations

import json
import structlog
from typing import Optional

from src.backend.config import settings

logger = structlog.get_logger()


class LLMServiceError(Exception):
    """Base exception for LLM service errors."""

    pass


class OllamaConnectionError(LLMServiceError):
    """Raised when Ollama server is unreachable."""

    pass


class LLMInferenceError(LLMServiceError):
    """Raised when LLM inference fails."""

    pass


class LLMService:
    """Orchestrates LLM inference via Ollama."""

    def __init__(self, ollama_base_url: Optional[str] = None) -> None:
        """Initialize LLM service.

        Args:
            ollama_base_url: Override default Ollama server URL.
        """
        self._base_url = ollama_base_url or settings.ollama_base_url
        self._model_name = settings.ollama_model

    async def _call_ollama(self, prompt: str, rag_context: Optional[str] = None) -> str:
        """Make request to Ollama API.

        Args:
            prompt: User tactical query text.
            rag_context: Optional RAG-retrieved historical context from knowledge base.

        Returns:
            LLM response as string.

        Raises:
            OllamaConnectionError: If Ollama server is unreachable.
            LLMInferenceError: If inference fails.
        """
        import httpx

        system_prompt = f"""Below is a tactical situation from a Canadian Forces commander. Your role is to provide historically-informed tactical analysis and courses of action based on Vietnam War-era ground combat data.

You are an ADVISORY tool. You do not make decisions. The commander decides.
Always present multiple options. Never present a single recommendation as the only path.
Clearly distinguish between historical fact (from retrieved data) and inference.
State confidence levels: HIGH (strong historical precedent), MEDIUM (partial parallel), LOW (limited data, extrapolating).
Use Canadian/NATO tactical terminology and doctrine references where applicable.
Never fabricate combat incidents. Only reference data retrieved from the knowledge base."""

        if rag_context:
            system_prompt += f"""

TACTICAL QUERY: {prompt}

RETRIEVED HISTORICAL CONTEXT:
{rag_context}

"""
        else:
            system_prompt += f"""

TACTICAL QUERY: {prompt}

"""

        prompt_to_send = (
            system_prompt
            + """RESPONSE IN THIS EXACT FORMAT:
1. SITUATION ASSESSMENT — Restate the tactical problem as understood
2. HISTORICAL CONTEXT — Relevant Vietnam-era parallels with source citations
3. COURSES OF ACTION — 2-3 COAs, each with:
   - Concept of operations
   - Advantages / Disadvantages
   - Risk level (LOW / MODERATE / HIGH / EXTREME)
4. RECOMMENDATION — Preferred COA with rationale (clearly labelled as advisory)
5. INFORMATION GAPS — What additional information would improve this analysis"""
        )

        async with httpx.AsyncClient(timeout=600.0) as client:
            try:
                messages = [
                    {"role": "system", "content": system_prompt.strip()},
                    {"role": "user", "content": prompt_to_send.strip()},
                ]
                response = await client.post(
                    f"{self._base_url}/v1/chat/completions",
                    json={
                        "model": self._model_name,
                        "messages": messages,
                        "stream": False,
                        "temperature": 0.3,
                        "top_p": 0.9,
                        "num_ctx": 16384,
                    },
                )
                response.raise_for_status()

                result = response.json()
                logger.info(
                    "ollama_response_received",
                    model=self._model_name,
                    has_content=bool(
                        result.get("choices") and result["choices"][0].get("message")
                    ),
                )

                if not result.get("choices") or not result["choices"][0].get("message"):
                    raise LLMInferenceError("LLM returned empty response")

                return result["choices"][0]["message"]["content"]

            except httpx.ConnectError as e:
                logger.error(
                    "ollama_connection_failed", url=self._base_url, error=str(e)
                )
                raise OllamaConnectionError(
                    f"Ollama server at {self._base_url} is unreachable"
                ) from e
            except httpx.HTTPStatusError as e:
                logger.error(
                    "ollama_http_error",
                    status_code=e.response.status_code,
                    error=str(e),
                )
                raise LLMInferenceError(
                    f"Ollama returned status {e.response.status_code}"
                ) from e
            except json.JSONDecodeError as e:
                logger.error("ollama_json_decode_error", error=str(e))
                raise LLMInferenceError("Failed to parse Ollama response") from e
            except httpx.ReadTimeout as e:
                logger.error("ollama_read_timeout", timeout=600)
                raise LLMInferenceError(
                    "LLM took too long to respond (timeout 600s)"
                ) from e

    async def generate_analysis(
        self,
        situation: str,
        rag_context: Optional[str] = None,
        scenario_name: Optional[str] = None,
    ) -> dict:
        """Generate tactical analysis for a commander's situation with optional RAG context.

        Args:
            situation: Commander's tactical situation description.
            rag_context: Optional RAG-retrieved historical context from knowledge base.
            scenario_name: Optional scenario name (for UI tracking).

        Returns:
            Dictionary with analysis text and metadata.

        Raises:
            OllamaConnectionError: If Ollama server is unreachable.
            LLMInferenceError: If LLM inference fails.
        """
        logger.info(
            "starting_llm_analysis",
            situation_length=len(situation),
            has_rag_context=bool(rag_context),
            scenario_name=scenario_name,
        )

        analysis = await self._call_ollama(situation, rag_context=rag_context)

        logger.info("llm_analysis_complete", analysis_length=len(analysis))

        return {
            "analysis": analysis,
            "model": self._model_name,
        }
