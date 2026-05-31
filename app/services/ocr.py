"""OCR business logic: PaddleOCR invocation and result normalization."""

from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from app.models.schemas import OcrLine
from app.services.preprocess import preprocess_for_ocr
from app.utils.config import settings


def _numpy_to_python(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _poly_to_bbox_points(poly: Any) -> list[list[float]]:
    arr = np.asarray(poly, dtype=np.float64)
    if arr.ndim == 1 and arr.size % 2 == 0:
        arr = arr.reshape(-1, 2)
    if arr.ndim != 2 or arr.shape[1] != 2:
        return []
    return [[float(arr[i, 0]), float(arr[i, 1])] for i in range(arr.shape[0])]


def _scores_to_list(scores: Any) -> list[float]:
    if scores is None:
        return []
    arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    return [float(x) for x in arr.tolist()]


def _parse_paddle_v3_page(page_obj: Any) -> tuple[list[OcrLine], dict[str, Any] | None]:
    """Parse PaddleOCR 3.x pipeline result object (has .json dict, see official docs)."""
    raw_json: dict[str, Any] | None = None
    j = getattr(page_obj, "json", None)
    if callable(j):
        j = j()
    if j is not None:
        raw_json = json.loads(json.dumps(j, default=_numpy_to_python))
        data: dict[str, Any] = j if isinstance(j, dict) else {}
    elif isinstance(page_obj, dict):
        data = page_obj
        raw_json = json.loads(json.dumps(page_obj, default=_numpy_to_python))
    else:
        return [], None

    res = data.get("res") if isinstance(data.get("res"), dict) else data
    texts = res.get("rec_texts")
    if texts is None:
        texts = []
    scores = _scores_to_list(res.get("rec_scores"))
    polys = res.get("rec_polys")
    if polys is None:
        polys = res.get("dt_polys")

    lines: list[OcrLine] = []
    if polys is None:
        polys_list: list[Any] = []
    else:
        polys_list = list(polys) if hasattr(polys, "__iter__") and not isinstance(polys, (str, bytes)) else []

    n = len(texts)
    for i in range(n):
        text = str(texts[i]) if texts[i] is not None else ""
        conf = scores[i] if i < len(scores) else 0.0
        pts: list[list[float]] = []
        if i < len(polys_list):
            pts = _poly_to_bbox_points(polys_list[i])
        lines.append(OcrLine(text=text, confidence=float(conf), bbox=pts))

    return lines, raw_json


def _flatten_v2_result(raw: list[Any]) -> list[Any]:
    """Normalize PaddleOCR 2.x return shape to a list of [box, (text, score)]."""
    if not raw:
        return []
    if raw[0] is None:
        return []
    first = raw[0]
    if isinstance(first, list) and first and isinstance(first[0], (list, np.ndarray)):
        inner = first[0]
        if len(inner) >= 2 and isinstance(inner[1], (tuple, list)):
            return first  # type: ignore[return-value]
    return raw  # type: ignore[return-value]


def _parse_paddle_v2(raw: list[Any]) -> list[OcrLine]:
    rows = _flatten_v2_result(raw)
    lines: list[OcrLine] = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) < 2:
            continue
        box, rec = row[0], row[1]
        if isinstance(rec, (tuple, list)) and len(rec) >= 2:
            text, conf = str(rec[0]), float(rec[1])
        else:
            text, conf = str(rec), 0.0
        lines.append(OcrLine(text=text, confidence=conf, bbox=_poly_to_bbox_points(box)))
    return lines


@dataclass
class _OcrEngineHolder:
    _ocr: Any = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _mode: str = "unknown"


_engine = _OcrEngineHolder()


def _build_engine() -> tuple[Any, str]:
    from paddleocr import PaddleOCR

    kwargs: dict[str, Any] = {"lang": settings.ocr_lang}
    try:
        ocr = PaddleOCR(**kwargs)
    except TypeError:
        ocr = PaddleOCR(use_angle_cls=True, lang=settings.ocr_lang)
    if hasattr(ocr, "predict"):
        return ocr, "paddleocr>=3"
    return ocr, "paddleocr2"


def get_ocr_engine() -> tuple[Any, str]:
    with _engine._lock:
        if _engine._ocr is None:
            _engine._ocr, _engine._mode = _build_engine()
        return _engine._ocr, _engine._mode


def run_ocr_sync(image_path: Path) -> tuple[list[OcrLine], str, list[dict[str, Any] | None]]:
    """
    Run OCR on a single image path. Returns lines, engine label, per-page raw JSON for debug.
    """
    ocr, mode = get_ocr_engine()
    raw_debug_pages: list[dict[str, Any] | None] = []

    if hasattr(ocr, "predict"):
        raw = ocr.predict(str(image_path))
        if not isinstance(raw, list):
            raw = [raw]
        all_lines: list[OcrLine] = []
        for page in raw:
            page_lines, page_raw = _parse_paddle_v3_page(page)
            all_lines.extend(page_lines)
            raw_debug_pages.append(page_raw)
        return all_lines, mode, raw_debug_pages

    raw = ocr.ocr(str(image_path), cls=False)
    if raw is None or raw == [None]:
        return [], mode, [None]
    lines = _parse_paddle_v2(raw if isinstance(raw, list) else [raw])
    return lines, mode, [None]


async def run_ocr_on_image(image_path: Path) -> tuple[list[OcrLine], str, list[dict[str, Any] | None]]:
    return await asyncio.to_thread(run_ocr_sync, image_path)


def _preprocess_sync(original: Path, processed: Path) -> None:
    preprocess_for_ocr(original, processed)


async def run_ocr_with_preprocessing(
    saved_original_path: Path,
) -> tuple[list[OcrLine], str, list[dict[str, Any] | None]]:
    """
    Preprocess with OpenCV to a temporary PNG next to the upload, then run PaddleOCR on it.
    """
    processed = saved_original_path.parent / f"{saved_original_path.stem}_preprocessed.png"
    try:
        await asyncio.to_thread(_preprocess_sync, saved_original_path, processed)
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Preprocessing failed: {exc}") from exc

    try:
        return await run_ocr_on_image(processed)
    finally:
        try:
            processed.unlink(missing_ok=True)
        except OSError:
            pass


def full_text_from_lines(lines: list[OcrLine]) -> str:
    return "\n".join(line.text for line in lines if line.text)
