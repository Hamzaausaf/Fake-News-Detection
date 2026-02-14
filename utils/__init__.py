"""Utils for Fake News Detection."""
from .text_processing import preprocess_text, get_top_important_words
from .url_scraper import scrape_url
from .file_extractor import extract_text_from_file
from .image_utils import extract_text_from_image

__all__ = [
    "preprocess_text",
    "get_top_important_words",
    "scrape_url",
    "extract_text_from_file",
    "extract_text_from_image",
]
