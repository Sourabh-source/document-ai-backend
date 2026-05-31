"""HTTP routes for OCR (legacy `/api/v1/ocr/image` + shared upload handling)."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from app.models.schemas import OcrImageResponse
from app.services.ocr import full_text_from_lines, run_ocr_with_preprocessing
from app.utils.file_handler import save_upload_to_disk

router = APIRouter(prefix="/api/v1/ocr", tags=["ocr"])


@router.post("/image", response_model=OcrImageResponse)
async def ocr_image(
    file: UploadFile = File(..., description="Raster image file"),
    debug: bool = Query(
        default=False,
        description="If true, include raw OCR JSON in raw_debug (can be large).",
    ),
) -> OcrImageResponse:
    dest: Path | None = None
    try:
        dest, original_name = await save_upload_to_disk(file)
        try:
            lines, engine_mode, raw_pages = await run_ocr_with_preprocessing(dest)
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Unreadable or invalid image: {exc}",
            ) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=500,
                detail=f"OCR failed: {exc}",
            ) from exc

        full_text = full_text_from_lines(lines)
        raw_debug = None
        if debug and raw_pages:
            raw_debug = {"pages": raw_pages, "engine_mode": engine_mode}

        return OcrImageResponse(
            filename=original_name,
            lines=lines,
            full_text=full_text,
            engine=f"{engine_mode}",
            raw_debug=raw_debug,
        )
    finally:
        if dest is not None:
            try:
                dest.unlink(missing_ok=True)
            except OSError:
                pass
