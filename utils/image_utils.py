"""Image handling: OCR text extraction using Tesseract."""
import os
from typing import Tuple

from .text_processing import preprocess_text


def extract_text_from_image(image_path: str) -> Tuple[bool, str]:
    """
    Extract text from image using Tesseract OCR.
    Returns (success, extracted_text_or_error).
    """
    if not image_path or not os.path.isfile(image_path):
        return False, "Image file not found"
    try:
        import pytesseract
        from PIL import Image
        img = Image.open(image_path)
        # Handle RGBA or P mode
        if img.mode in ("RGBA", "P"):
            img = img.convert("RGB")
        text = pytesseract.image_to_string(img)
        text = (text or "").strip()
        if text:
            return True, text
        return False, "No text could be extracted from the image (OCR returned empty)"
    except ImportError as e:
        return False, f"OCR dependencies missing: {e}. Install pytesseract and Pillow. Install Tesseract engine on system."
    except Exception as e:
        return False, str(e)
