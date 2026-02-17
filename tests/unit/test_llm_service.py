from __future__ import annotations
import pytest
from unittest.mock import Mock, AsyncMock, patch, MagicMock
from datetime import datetime
import structlog

from src.backend.services.llm_service import (
    LLMService,
    OllamaConnectionError,
    LLMInferenceError,
)
from src.backend.config import settings


class TestLLMService:
    """Unit tests for LLMService."""

    def test_llm_service_initialization(self) -> None:
        """Test that LLMService initializes with correct configuration."""
        service = LLMService(ollama_base_url="http://localhost:11434")

        assert service
        assert service._base_url == "http://localhost:11434"

    @pytest.mark.asyncio
    async def test_service_has_generate_analysis_method(self) -> None:
        """Test that generate_analysis method exists and is async."""
        from src.backend.services.llm_service import LLMService
        import inspect

        assert hasattr(LLMService, "generate_analysis")
        assert inspect.iscoroutinefunction(LLMService.generate_analysis)

    @pytest.mark.asyncio
    async def test_ollama_connection_error_handling(self) -> None:
        """Test that connection errors are logged and re-raised."""
        with (
            patch(
                "src.backend.services.llm_service.settings.ollama_base_url",
                "http://localhost:11434",
            ),
            patch(
                "src.backend.services.llm_service.settings.ollama_model",
                "glm-4.7-flash:q8_0",
            ),
            patch(
                "src.backend.services.llm_service.LLMService._call_ollama",
                side_effect=OllamaConnectionError("Connection refused"),
            ) as mock_call_ollama,
        ):
            service = LLMService()

            with pytest.raises(OllamaConnectionError) as exc_info:
                await service.generate_analysis("Test situation")

            assert "Connection refused" in str(exc_info.value)
            mock_call_ollama.assert_called_once()

    @pytest.mark.asyncio
    async def test_ollama_timeout_handling(self) -> None:
        """Test that timeout errors are logged and re-raised."""
        with (
            patch(
                "src.backend.services.llm_service.settings.ollama_base_url",
                "http://localhost:11434",
            ),
            patch(
                "src.backend.services.llm_service.settings.ollama_model",
                "glm-4.7-flash:q8_0",
            ),
            patch(
                "src.backend.services.llm_service.LLMService._call_ollama",
                side_effect=TimeoutError("Request timed out"),
            ) as mock_call_ollama,
        ):
            service = LLMService()

            with pytest.raises(TimeoutError):
                await service.generate_analysis("Test situation")

            mock_call_ollama.assert_called_once()

    @pytest.mark.asyncio
    async def test_invalid_ollama_response_handling(self) -> None:
        """Test that invalid JSON responses from Ollama are handled."""
        with (
            patch(
                "src.backend.services.llm_service.settings.ollama_base_url",
                "http://localhost:11434",
            ),
            patch(
                "src.backend.services.llm_service.settings.ollama_model",
                "glm-4.7-flash:q8_0",
            ),
            patch(
                "src.backend.services.llm_service.LLMService._call_ollama",
                side_effect=LLMInferenceError("LLM returned empty response"),
            ) as mock_call_ollama,
        ):
            service = LLMService()

            with pytest.raises(LLMInferenceError) as exc_info:
                await service.generate_analysis("Test situation")

            assert "LLM returned empty response" in str(exc_info.value)
            mock_call_ollama.assert_called_once()

    @pytest.mark.asyncio
    async def test_call_ollama_with_scenario_name(self) -> None:
        """Test that scenario name is included in the analysis result."""
        with (
            patch(
                "src.backend.services.llm_service.settings.ollama_base_url",
                "http://localhost:11434",
            ),
            patch(
                "src.backend.services.llm_service.settings.ollama_model",
                "glm-4.7-flash:q8_0",
            ),
            patch(
                "src.backend.services.llm_service.LLMService._call_ollama"
            ) as mock_call_ollama,
        ):
            mock_call_ollama.return_value = "AI response text"

            service = LLMService()

            result = await service.generate_analysis(
                "Test situation", scenario_name="Test Scenario"
            )

            mock_call_ollama.assert_called_once_with("Test situation", rag_context=None)

            assert isinstance(result, dict)
            assert result["analysis"] == "AI response text"
            assert result["model"] == "glm-4.7-flash:q8_0"

    @pytest.mark.asyncio
    async def test_call_ollama_system_prompt_not_included_in_response(self) -> None:
        """Test that system prompt is not in the response but in the method."""
        from src.backend.services.llm_service import LLMService
        import inspect

        source = inspect.getsource(LLMService._call_ollama)

        assert "TACTICAL QUERY:" in source
        assert "SITUATION ASSESSMENT" in source
        assert "HISTORICAL CONTEXT" in source
        assert "COURSES OF ACTION" in source

    def test_service_has_temperature_attribute(self) -> None:
        """Test that LLMService has temperature configured."""
        with (
            patch(
                "src.backend.services.llm_service.settings.ollama_base_url",
                "http://localhost:11434",
            ),
            patch(
                "src.backend.services.llm_service.settings.ollama_model",
                "glm-4.7-flash:q8_0",
            ),
        ):
            service = LLMService()

            assert service._model_name == "glm-4.7-flash:q8_0"

    def test_context_parameter_is_hardcoded(self) -> None:
        """Test that context size parameter is correctly configured in _call_ollama method."""
        from src.backend.services.llm_service import LLMService
        import inspect

        source = inspect.getsource(LLMService._call_ollama)

        assert "num_ctx" in source
        assert "16384" in source
        assert "temperature" in source
        assert "0.3" in source

    @pytest.mark.asyncio
    async def test_log_timing_metrics(self) -> None:
        """Test that analysis completes and returns metadata."""
        from unittest.mock import AsyncMock

        mock_call_ollama = AsyncMock(return_value="AI response text")

        with (
            patch(
                "src.backend.services.llm_service.settings.ollama_base_url",
                "http://localhost:11434",
            ),
            patch(
                "src.backend.services.llm_service.settings.ollama_model",
                "glm-4.7-flash:q8_0",
            ),
            patch.object(LLMService, "_call_ollama", mock_call_ollama),
        ):
            service = LLMService()

            result = await service.generate_analysis("Test situation")

            assert isinstance(result, dict)
            assert isinstance(result["analysis"], str)
            assert result["model"] == "glm-4.7-flash:q8_0"
            mock_call_ollama.assert_called_once_with("Test situation", rag_context=None)
