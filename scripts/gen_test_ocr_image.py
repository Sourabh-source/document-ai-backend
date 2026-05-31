"""Generate `outputs/test_ocr.png` with simple text for local OCR / curl checks."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out = root / "outputs" / "test_ocr.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (400, 140), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((24, 48), "OCR PHASE1 TEST", fill="black")
    img.save(out)
    print(out)


if __name__ == "__main__":
    main()
