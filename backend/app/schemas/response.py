
"""Common API response schemas."""

from pydantic import BaseModel, ConfigDict


class ErrorResponse(BaseModel):
    """Consistent API error response."""

    model_config = ConfigDict(extra="forbid")

    detail: str
