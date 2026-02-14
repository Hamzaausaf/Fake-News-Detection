"""Configuration for Fake News Detection System."""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR = os.path.join(BASE_DIR, "models")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")

# Dataset
DATASET_CSV = os.path.join(DATASET_DIR, "news_dataset.csv")

# Saved model paths
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
CLASSIFIER_PATH = os.path.join(MODEL_DIR, "classifier.pkl")
MODEL_META_PATH = os.path.join(MODEL_DIR, "model_meta.json")

# Multi-modal fusion weights (text_weight + image_weight = 1.0)
TEXT_WEIGHT = 0.7
IMAGE_WEIGHT = 0.3

# Allowed file upload extensions
ALLOWED_EXTENSIONS = {"txt", "pdf", "docx"}
ALLOWED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}

# Flask
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB max upload

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)
