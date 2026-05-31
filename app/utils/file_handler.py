"""Validate uploads (extension, MIME-ish type, size) and save safely under uploads/."""

from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import HTTPException, UploadFile

from app.utils.config import settings

ALLOWED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
        ".gif",
        ".bmp",
        ".tif",
        ".tiff",
    }
)

ALLOWED_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "image/jpeg",
        "image/png",
        "image/webp",
        "image/gif",
        "image/bmp",
        "image/tiff",
        "image/x-ms-bmp",
    }
)

# Browsers sometimes send generic type; still require a known image extension.
FALLBACK_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "application/octet-stream",
        "binary/octet-stream",
    }
)


def _resolved_uploads_root() -> Path:
    root = settings.uploads_path.resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _suffix_from_filename(filename: str) -> str:
    return Path(filename).suffix.lower()


def _normalize_content_type(content_type: str | None) -> str:
    if not content_type:
        return ""
    return content_type.split(";")[0].strip().lower()


def validate_upload_metadata(filename: str | None, content_type: str | None) -> str:
    """
    Validate filename and declared content type. Returns normalized file suffix (e.g. ".png").
    """
    if not filename or not str(filename).strip():
        raise HTTPException(status_code=400, detail="Missing or empty filename on upload")

    ext = _suffix_from_filename(str(filename))
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=(
                f"Unsupported file extension {ext!r}; "
                f"allowed: {sorted(ALLOWED_EXTENSIONS)}"
            ),
        )

    ct = _normalize_content_type(content_type)
    if ct and ct not in ALLOWED_CONTENT_TYPES and ct not in FALLBACK_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=(
                f"Unsupported media type {ct!r}; "
                f"allowed image types or {sorted(FALLBACK_CONTENT_TYPES)} with a known extension"
            ),
        )

    return ext


def _ensure_under_uploads(candidate: Path, root: Path) -> Path:
    resolved = candidate.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail="Resolved upload path escaped uploads directory",
        ) from exc
    return resolved


async def save_upload_to_disk(file: UploadFile) -> tuple[Path, str]:
    """
    Read upload body with a size cap, validate metadata, and write to uploads/ with a random name.

    Returns (absolute_path_on_disk, original_client_filename).
    """
    max_bytes = int(settings.max_upload_mb * 1024 * 1024)
    body = await file.read()
    if not body:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(body) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Payload too large: {len(body)} bytes; "
                f"max {max_bytes} bytes ({settings.max_upload_mb} MB)"
            ),
        )

    ext = validate_upload_metadata(file.filename, file.content_type)
    root = _resolved_uploads_root()
    dest = root / f"{uuid.uuid4().hex}{ext}"
    dest = _ensure_under_uploads(dest, root)

    dest.write_bytes(body)
    return dest, str(file.filename)
