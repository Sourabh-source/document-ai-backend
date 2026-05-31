import re
from typing import List, Dict

# Regular expressions for Indian document patterns
_EMAIL_REGEX = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
# Phone numbers: 10 digits, optional +91 or 0 prefix
_PHONE_REGEX = re.compile(r"(?:\+91|0)?[6-9]\d{9}")
# PAN: 5 letters, 4 digits, 1 letter
_PAN_REGEX = re.compile(r"[A-Z]{5}[0-9]{4}[A-Z]")
# Aadhaar: 12 digits, optionally spaced groups of 4
_AADHAAR_REGEX = re.compile(r"(?:\d{4}\s?){3}\d{0,4}")
# Dates: common formats DD/MM/YYYY, YYYY-MM-DD, etc.
_DATE_REGEX = re.compile(r"\b(?:\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}|\d{4}[\/\-]\d{1,2}[\/\-]\d{1,2})\b")


def _find_all(pattern: re.Pattern, text: str) -> List[str]:
    """Return all non‑overlapping matches of *pattern* in *text*.
    ``re.findall`` already returns a list, but we strip whitespace for
    consistency (especially for Aadhaar which may contain spaces).
    """
    return [match.strip() for match in pattern.findall(text)]


def extract_structured_data(text: str) -> Dict[str, List[str]]:
    """Extract structured fields from raw OCR *text*.

    Returns a dictionary with keys: ``email``, ``phone``, ``pan``, ``aadhaar``, ``dates``.
    Each value is a list of matches (empty list if none found).
    """
    return {
        "email": _find_all(_EMAIL_REGEX, text),
        "phone": _find_all(_PHONE_REGEX, text),
        "pan": _find_all(_PAN_REGEX, text),
        "aadhaar": _find_all(_AADHAAR_REGEX, text),
        "dates": _find_all(_DATE_REGEX, text),
    }
