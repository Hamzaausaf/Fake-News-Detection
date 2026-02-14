"""Extract text from .txt, .pdf, .docx files."""
import os
from typing import Optional, Tuple


def extract_txt(filepath: str) -> Optional[str]:
    """Read plain text file."""
    try:
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except Exception:
        return None


def extract_pdf(filepath: str) -> Optional[str]:
    """Extract text from PDF using PyPDF2."""
    try:
        from PyPDF2 import PdfReader
        reader = PdfReader(filepath)
        parts = []
        for page in reader.pages:
            parts.append(page.extract_text() or "")
        return "\n".join(parts).strip() or None
    except Exception:
        return None


def extract_docx(filepath: str) -> Optional[str]:
    """Extract text from DOCX using python-docx."""
    try:
        from docx import Document
        doc = Document(filepath)
        return "\n".join(p.text for p in doc.paragraphs).strip() or None
    except Exception:
        return None


def extract_text_from_file(filepath: str) -> Tuple[bool, str]:
    """
    Extract text from file based on extension.
    Returns (success, text_or_error_message).
    """
    if not filepath or not os.path.isfile(filepath):
        return False, "File not found"
    ext = os.path.splitext(filepath)[1].lower().lstrip(".")
    text = None
    if ext == "txt":
        text = extract_txt(filepath)
    elif ext == "pdf":
        text = extract_pdf(filepath)
    elif ext in ("docx", "doc"):
        text = extract_docx(filepath)
    else:
        return False, f"Unsupported format: .{ext}. Use .txt, .pdf, or .docx"
    if text and text.strip():
        return True, text.strip()
    return False, "No text could be extracted from the file"
