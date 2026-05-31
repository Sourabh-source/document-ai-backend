# document-ai backend (Phase 1)

FastAPI service: upload a raster image, **save under `uploads/`**, **OpenCV preprocess** (grayscale → denoise → Otsu threshold), run **PaddleOCR** on the processed image, return JSON.

## Layout

```
backend/
  app/
    main.py
    routes/
      ocr.py           # POST /api/v1/ocr/image (lines + bbox + full_text)
      ocr_upload.py    # POST /ocr/upload (minimal success/filename/results[])
    services/
      ocr.py
      preprocess.py
    utils/
      file_handler.py
      config.py
    models/
      schemas.py
  uploads/             # staged uploads (.gitkeep only in git)
  outputs/             # e.g. test PNG for curl (.gitkeep only in git)
  scripts/
    gen_test_ocr_image.py
  requirements.txt
```

## Prerequisites

- Python 3.11 or newer
- PaddlePaddle CPU (or GPU) wheel that matches your OS, plus PaddleOCR (see below)

### Windows CPU — Paddle install

If `pip install -r requirements.txt` fails on **`paddlepaddle`** from PyPI, install the official CPU wheel for your Python version, then install the rest:

```powershell
pip install paddlepaddle==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
pip install -r requirements.txt
```

Adjust the `paddlepaddle==…` build if the index lists a different 3.x wheel for your Python. **`paddleocr` is pinned to `3.5.0`**; the service uses `predict()` when available and falls back to `ocr()` for 2.x-style installs.

### OpenCV

Requirements use **`opencv-python-headless`** (no GUI). Swap for `opencv-python` in `requirements.txt` if you need desktop codecs; the API code is the same.

## Setup

**Windows (PowerShell):**

```powershell
cd document-ai/backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Linux or macOS:**

```bash
cd document-ai/backend
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Configuration (optional)

Environment variables (`pydantic-settings`):

| Variable | Default | Description |
| --- | --- | --- |
| `UPLOAD_DIR` | `<backend>/uploads` | Upload staging directory |
| `OUTPUT_DIR` | `<backend>/outputs` | Outputs / test artifacts |
| `MAX_UPLOAD_MB` | `10` | Maximum upload size in MB |
| `OCR_LANG` | `en` | PaddleOCR `lang` (e.g. `en`, `ch`) |

Override via `.env` in `document-ai/backend/` if needed.

## Run

```powershell
cd document-ai/backend
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

## API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Liveness: `{"status":"ok"}` |
| `POST` | `/ocr/upload` | Multipart field **`file`**. Response: `success`, `filename`, `results[]` with `text`, `confidence` |
| `POST` | `/api/v1/ocr/image` | Same pipeline; response includes `lines` (with `bbox`), `full_text`, optional `raw_debug` if `?debug=true` |
| `GET` | `/api/v1/debug/ocr-env` | PaddleOCR import / `predict` vs `ocr` probe (no heavy model load until first OCR) |

### HTTP errors (both upload routes)

| Situation | Code |
| --- | ---: |
| Missing `file` (`/ocr/upload` only) | 400 |
| Empty filename / empty body | 400 |
| Bad extension or unsupported MIME | 415 |
| Payload over `MAX_UPLOAD_MB` | 413 |
| OpenCV cannot decode image | 400 |
| Preprocessing error | 500 |
| OCR engine failure | 500 |

`POST /api/v1/ocr/image` with no file is typically **422** (FastAPI validation) — prefer **`/ocr/upload`** for strict **400** on a missing part.

## Examples

Generate a tiny test image (writes `outputs/test_ocr.png`):

```powershell
cd document-ai/backend
.\.venv\Scripts\python.exe scripts\gen_test_ocr_image.py
```

**`POST /ocr/upload`** (Windows: use `curl.exe`):

```powershell
curl.exe -s -X POST "http://127.0.0.1:8000/ocr/upload" -F "file=@outputs\test_ocr.png"
```

Example JSON shape:

```json
{
  "success": true,
  "filename": "test_ocr.png",
  "results": [
    {"text": "OCR PHASE1 TEST", "confidence": 0.99}
  ]
}
```

**Health:**

```powershell
curl.exe -s "http://127.0.0.1:8000/health"
```

**Legacy v1 OCR:**

```powershell
curl.exe -s -X POST "http://127.0.0.1:8000/api/v1/ocr/image" -F "file=@outputs\test_ocr.png"
```

## Verification commands

From `document-ai/backend` (with venv activated):

```powershell
python -m compileall app
pip install -r requirements.txt
python -c "from app.services.ocr import run_ocr_with_preprocessing; from app.services.preprocess import preprocess_for_ocr; print('imports_ok')"
```

This checks imports **without** initializing Paddle models. The first real OCR request downloads/loads weights and can take noticeable time.

**Smoke server** (run in one terminal, then curl in another):

```powershell
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

## Notes

- **PyMuPDF** is listed for future PDF work; Phase 1 does not run a PDF pipeline.
- **PaddleOCR 2.x vs 3.x:** `app/services/ocr.py` uses `predict()` when present, otherwise `ocr()` with 2.x-shaped parsing.
