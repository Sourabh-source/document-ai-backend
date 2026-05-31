"""Top-level OCR upload endpoint (`POST /ocr/upload`)."""

from __future__ import annotations

from pathlib import Path

# pyrefly: ignore [missing-import]
from fastapi import APIRouter, HTTPException, UploadFile, File
import logging
import traceback

from app.models.schemas import OcrResultItem, OcrUploadResponse
from app.services.extractor import extract_structured_data
from app.services.ocr import full_text_from_lines
from app.services.ocr import run_ocr_with_preprocessing
from app.utils.file_handler import save_upload_to_disk

router = APIRouter(tags=["ocr"])


@router.post("/ocr/upload", response_model=OcrUploadResponse)
async def ocr_upload(file: UploadFile = File(...)) -> OcrUploadResponse:
    # FastAPI provides the uploaded file via the 'file' parameter defined in the function signature.
    dest: Path | None = None
    try:
        dest, original_name = await save_upload_to_disk(file)
        try:
            lines, _engine_mode, _raw_pages = await run_ocr_with_preprocessing(dest)
        except ValueError as exc:
            logging.error("Unreadable or invalid image: %s", exc)
            raise HTTPException(
                status_code=400,
                detail=f"Unreadable or invalid image: {exc}",
            ) from exc
        except RuntimeError as exc:
            logging.error("Runtime error during OCR: %s", exc)
            raise HTTPException(
                status_code=500,
                detail=str(exc),
            ) from exc
        except Exception as exc:
            logging.error("Unexpected OCR error: %s", traceback.format_exc())
            raise HTTPException(
                status_code=500,
                detail=f"OCR failed: {exc}",
            ) from exc

        # Normalize OCR line objects to OcrResultItem regardless of PaddleOCR version
        results = []
        for line in lines:
            # Extract text and confidence, supporting both object and dict formats
            if hasattr(line, "text") and hasattr(line, "confidence"):
                text = line.text
                confidence = float(line.confidence)
            elif isinstance(line, dict):
                text = line.get("text") or line.get("content") or ""
                confidence = float(line.get("confidence", line.get("score", 0)))
            else:
                continue
            # Return only high‑confidence lines
            if text and confidence > 0.5:
                results.append(OcrResultItem(text=text, confidence=confidence))
        # Assemble structured data from raw OCR text
        raw_text = full_text_from_lines(lines)
        print("RAW TEXT:")
        print(raw_text)
        structured = extract_structured_data(raw_text)
        print("STRUCTURED:")
        print(structured)
        print("RETURNING:")
        print({
            "success": True,
            "filename": original_name,
            "results_count": len(results),
            "structured_data": structured,
        })    

        return OcrUploadResponse(
            success=True,
            filename=original_name,
            results=results,
            structured_data=structured,
        )
    finally:
        pass