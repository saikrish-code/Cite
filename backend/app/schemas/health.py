"""Health check response schemas."""

from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    """Schema representing service health status and deployment metadata."""

    model_config = ConfigDict(from_attributes=True)

    status: str = Field(default="ok", description="Overall health state of the service")
    project_name: str = Field(..., description="Name of the running project")
    environment: str = Field(
        ..., description="Current environment (e.g. development, production)"
    )
    version: str = Field(..., description="Semantic application version")
    llm_provider: str = Field(default="mock", description="Selected LLM provider")
    llm_ready: bool = Field(
        default=True, description="False if the provider's API key is missing"
    )
    max_upload_mb: int = Field(default=50, description="Largest accepted upload in MB")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="UTC timestamp of the health check evaluation",
    )
