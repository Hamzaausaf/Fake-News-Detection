"""Text preprocessing and feature importance for fake news detection."""
import re
import string
from typing import List, Tuple

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

# Fallback stopwords if NLTK not available
FALLBACK_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "was", "are", "were", "been",
    "be", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "must", "shall", "can", "need",
    "this", "that", "these", "those", "i", "you", "he", "she", "it", "we", "they",
}


def _ensure_nltk_data():
    """Download NLTK data if needed."""
    if not NLTK_AVAILABLE:
        return
    try:
        stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        nltk.download("punkt", quiet=True)
        nltk.download("punkt_tab", quiet=True)


def preprocess_text(text: str) -> str:
    """
    Clean and normalize text: lowercase, remove URLs, numbers, punctuation, extra spaces.
    Optionally remove stopwords (done in tokenized form for training).
    """
    if not text or not isinstance(text, str):
        return ""
    text = text.lower().strip()
    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    # Remove numbers
    text = re.sub(r"\d+", " ", text)
    # Remove punctuation
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    # Collapse multiple spaces
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def preprocess_for_model(text: str, remove_stopwords: bool = True) -> str:
    """
    Preprocess text for model input: lowercase, clean, optionally remove stopwords.
    Returns space-joined tokens for TF-IDF.
    """
    cleaned = preprocess_text(text)
    if not cleaned:
        return ""
    if not remove_stopwords:
        return cleaned
    _ensure_nltk_data()
    if NLTK_AVAILABLE:
        try:
            stop = set(stopwords.words("english"))
            tokens = word_tokenize(cleaned)
            tokens = [t for t in tokens if t not in stop and len(t) > 1]
            return " ".join(tokens)
        except Exception:
            pass
    # Fallback: simple split and filter
    tokens = cleaned.split()
    tokens = [t for t in tokens if t not in FALLBACK_STOPWORDS and len(t) > 1]
    return " ".join(tokens)


def get_top_important_words(
    vectorizer,
    classifier,
    text: str,
    top_n: int = 10,
    class_idx: int = 1,
) -> List[Tuple[str, float]]:
    """
    Get top N words that contribute most to the prediction (for 'Fake' class_idx=1).
    Uses classifier coefficients and TF-IDF transform of the input text.
    """
    try:
        import numpy as np
        X = vectorizer.transform([text])
        if hasattr(classifier, "coef_"):
            coef = classifier.coef_[0]
            if class_idx == 0:
                coef = -coef
            indices = np.argsort(coef)[-top_n:][::-1]
            feature_names = vectorizer.get_feature_names_out()
            # Get values for this document
            X_dense = X.toarray()[0]
            importance = []
            for i in indices:
                if i < len(feature_names) and X_dense[i] > 0:
                    importance.append((feature_names[i], float(coef[i] * X_dense[i])))
            return importance[:top_n]
        return []
    except Exception:
        return []
