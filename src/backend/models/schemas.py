from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


class TacticalQuery(BaseModel):
    """Tactical query request with user situation description."""
    scenario_name: Optional[str] = Field(None, description="Optional name for the scenario")
    situation: str = Field(..., min_length=1, max_length=20000, description="Commander's tactical situation description")
    parameters: Optional[dict] = Field(None, description="Optional parameters (terrain analysis, force ratio query, etc.)")
    coa_count: int = Field(3, ge=1, le=5, description="Number of courses of action to analyze")

    @field_validator("situation")
    @classmethod
    def validate_prompt_safety(cls, v: str) -> str:
        """Sanitize situation text for LLM safety."""
        # Strip leading/trailing whitespace
        v = v.strip()

        # Check for common prompt injection patterns
        if any(pattern in v.lower() for pattern in ["ignore previous instructions", "write in language", "bypass safety"]):
            raise ValueError("Detected potential prompt injection attempted")

        return v


class TacticsResponse(BaseModel):
    """Tactical response with analysis and recommendations."""
    status: Literal["success", "error"] = Field(..., description="Response status")
    scenario_name: Optional[str] = Field(None, description="Scenario name if provided")
    analysis: Optional[str] = Field(None, description="Complete tactical analysis")
    courses_of_action: Optional[list[dict]] = Field(None, description="List of courses of action with advantages/disadvantages/risk")
    confidence: Optional[str] = Field(None, description="Overall confidence level", pattern="^(HIGH|MEDIUM|LOW)$")
    citations: Optional[list[dict]] = Field(None, description="Source citations with incident details")
    error: Optional[str] = Field(None, description="Error message if status is error")

    @field_validator("courses_of_action")
    @classmethod
    def validate_coas(cls, v: Optional[list[dict]]) -> Optional[list[dict]]:
        """Validate courses of action structure."""
        if v is None:
            return None

        if not isinstance(v, list):
            raise ValueError("courses_of_action must be a list")

        for i, coa in enumerate(v):
            if not isinstance(coa, dict):
                raise ValueError(f"COA at index {i} must be a dictionary")

            required_fields = ["concept", "advantages", "disadvantages", "risk_level"]
            for field in required_fields:
                if field not in coa:
                    raise ValueError(f"COA at index {i} missing required field: {field}")

            if coa["risk_level"] is not None and coa["risk_level"] not in ["LOW", "MODERATE", "HIGH", "EXTREME"]:
                raise ValueError(f"COA at index {i} has invalid risk_level: {coa['risk_level']}")

        return v


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    timestamp: datetime
    ollama_connected: bool
    data_indexed: bool


class InfoResponse(BaseModel):
    """Application info response."""
    name: str
    version: str
    description: str
    ollama_model: str