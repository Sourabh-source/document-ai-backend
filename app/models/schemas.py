"""Pydantic models for API responses."""

from typing import Any

from pydantic import BaseModel, Field


class OcrLine(BaseModel):
    text: str
    confidence: float
    bbox: list[list[float]] = Field(
        ...,
        description="Quadrilateral vertices as [[x,y], ...] in image coordinates",
    )


class OcrResultItem(BaseModel):
    """Single recognized line for minimal `/ocr/upload` JSON contract."""

    text: str
    confidence: float


class OcrUploadResponse(BaseModel):
    success: bool = True
    filename: str
    results: list[OcrResultItem]
    structured_data: dict = Field(default_factory=dict, description="Extracted structured fields")


class OcrImageResponse(BaseModel):
    filename: str
    lines: list[OcrLine]
    full_text: str
    engine: str = Field(
        default="paddleocr",
        description="OCR backend identifier",
    )
    raw_debug: dict[str, Any] | None = Field(
        default=None,
        description="Present only when debug=true on the request",
    )


class HealthResponse(BaseModel):
    status: str = "ok"
