"""
Resume parsing utilities.
Handles PDF (.pdf) and plain text (.txt) files with robust error handling.
"""
import io
import re
from typing import Tuple, Optional

try:
    import pypdf
except ImportError:
    pypdf = None

try:
    import pdfplumber
except ImportError:
    pdfplumber = None


class ResumeParseError(Exception):
    """Custom exception for resume parsing failures."""
    pass


def extract_text_from_pdf(file_bytes: bytes) -> Tuple[str, bool]:
    """
    Extract text from PDF using pypdf (fast) with pdfplumber fallback.
    Returns (extracted_text, is_scanned_flag).
    """
    text = ""
    is_scanned = False

    # Try pypdf first (faster)
    if pypdf:
        try:
            reader = pypdf.PdfReader(io.BytesIO(file_bytes))
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        except Exception:
            pass  # Fall through to pdfplumber

    # Fallback to pdfplumber if pypdf got nothing or failed
    if not text.strip() and pdfplumber:
        try:
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        except Exception:
            pass

    # Heuristic: scanned PDF if very little text extracted
    if len(text.strip()) < 100:
        is_scanned = True

    return text.strip(), is_scanned


def extract_text_from_txt(file_bytes: bytes) -> str:
    """Extract text from .txt file with encoding fallback."""
    encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
    for enc in encodings:
        try:
            return file_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    # Last resort: replace errors
    return file_bytes.decode('utf-8', errors='replace')


def parse_resume(file_bytes: bytes, filename: str) -> Tuple[str, Optional[str], bool]:
    """
    Parse a resume file (PDF or TXT).
    Returns (extracted_text, warning_message, is_scanned).
    """
    ext = filename.lower().split('.')[-1] if '.' in filename else ''

    if ext == 'pdf':
        if not file_bytes:
            raise ResumeParseError("Uploaded file is empty.")
        text, is_scanned = extract_text_from_pdf(file_bytes)
        warning = None
        if is_scanned:
            warning = "This appears to be a scanned/image-only PDF. Text extraction may be incomplete. Please try a text-based PDF or .txt file."
        if not text.strip():
            warning = (warning or "") + " No extractable text found in the PDF."
        return text, warning, is_scanned

    elif ext == 'txt':
        if not file_bytes:
            raise ResumeParseError("Uploaded file is empty.")
        text = extract_text_from_txt(file_bytes)
        if not text.strip():
            raise ResumeParseError("The .txt file appears to be empty.")
        return text, None, False

    else:
        raise ResumeParseError(f"Unsupported file type: .{ext}. Please upload a .pdf or .txt file.")


def clean_text(text: str) -> str:
    """Normalize whitespace and remove control characters."""
    # Replace multiple whitespace with single space
    text = re.sub(r'\s+', ' ', text)
    # Remove control characters except newlines/tabs
    text = re.sub(r'[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f]', '', text)
    return text.strip()


def truncate_text(text: str, max_chars: int = 50000) -> Tuple[str, bool]:
    """Truncate text to max_chars, return (truncated_text, was_truncated)."""
    if len(text) <= max_chars:
        return text, False
    return text[:max_chars], True