"""FastAPI entrypoint for document-ai Phase 1 OCR API."""

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI

from app.models.schemas import HealthResponse
from app.routes.ocr import router as ocr_router
from app.routes.ocr_upload import router as ocr_upload_router
from app.utils.config import settings


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    settings.uploads_path.mkdir(parents=True, exist_ok=True)
    settings.outputs_path.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(
    title="document-ai",
    description="Phase 1: image upload and PaddleOCR JSON results.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse()


@app.get(
    "/api/v1/debug/ocr-env",
    tags=["debug"],
    summary="OCR environment probe (non-secret)",
    description=(
        "Returns import versions and whether PaddleOCR exposes `predict` (3.x) "
        "or only `ocr` (2.x). Safe for operators; does not load heavy models until "
        "first real OCR request."
    ),
)
async def debug_ocr_env() -> dict[str, object]:
    try:
        import paddleocr as po  # type: ignore import-not-found

        ver = getattr(po, "__version__", "unknown")
    except Exception as exc:  # noqa: BLE001
        return {"paddleocr_installed": False, "error": str(exc)}
    try:
        from paddleocr import PaddleOCR  # type: ignore import-not-found

        has_predict = callable(getattr(PaddleOCR, "predict", None))
        has_ocr = callable(getattr(PaddleOCR, "ocr", None))
    except Exception as exc:  # noqa: BLE001
        return {"paddleocr_installed": True, "paddleocr_version": ver, "inspect_error": str(exc)}
    return {
        "paddleocr_installed": True,
        "paddleocr_version": ver,
        "has_predict": has_predict,
        "has_ocr": has_ocr,
        "note": "First /api/v1/ocr/image request initializes models and may be slow.",
    }


app.include_router(ocr_upload_router)
app.include_router(ocr_router)
