"""
Train Fake News Detection model from dataset in /dataset.
Uses TF-IDF + Logistic Regression. Saves vectorizer and classifier to /models.
Run once to train, or use saved .pkl files on startup.
"""
import json
import os
import sys

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DATASET_CSV, MODEL_DIR, VECTORIZER_PATH, CLASSIFIER_PATH, MODEL_META_PATH
from utils.text_processing import preprocess_for_model


def load_dataset(csv_path: str, max_samples: int = 100_000) -> pd.DataFrame:
    """Load and merge dataset from CSV. Expects columns: label, text."""
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    df = pd.read_csv(csv_path, on_bad_lines="skip", encoding="utf-8", quoting=1)
    required = {"label", "text"}
    if not required.issubset(df.columns):
        raise ValueError(f"Dataset must have columns {required}. Found: {list(df.columns)}")
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(str).str.upper().str.strip()
    df = df[df["label"].isin(("FAKE", "REAL"))]
    if len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42)
    return df


def train(
    csv_path: str = None,
    test_size: float = 0.2,
    max_features: int = 50000,
    ngram_range: tuple = (1, 2),
    random_state: int = 42,
    save: bool = True,
):
    csv_path = csv_path or DATASET_CSV
    df = load_dataset(csv_path)
    df["text_clean"] = df["text"].apply(lambda x: preprocess_for_model(str(x)[:50000]))
    df = df[df["text_clean"].str.len() > 10]
    y = (df["label"] == "FAKE").astype(int)  # 1 = Fake, 0 = Real
    X_text = df["text_clean"]
    X_train, X_test, y_train, y_test = train_test_split(
        X_text, y, test_size=test_size, random_state=random_state, stratify=y
    )
    # Class distribution (for debugging / logs)
    n_real = (y_train == 0).sum()
    n_fake = (y_train == 1).sum()
    print(f"Train set: REAL={n_real}, FAKE={n_fake}")

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=True,
        min_df=1,  # keep rare words so short/new inputs get more signal
        max_df=0.95,
    )
    X_train_tf = vectorizer.fit_transform(X_train)
    X_test_tf = vectorizer.transform(X_test)
    classifier = LogisticRegression(
        max_iter=500,
        random_state=random_state,
        C=1.0,
        solver="lbfgs",
        class_weight="balanced",  # avoid defaulting to majority; 50-50 when unsure
    )
    classifier.fit(X_train_tf, y_train)
    y_pred = classifier.predict(X_test_tf)
    acc = accuracy_score(y_test, y_pred)
    print("Accuracy:", round(acc, 4))
    print(classification_report(y_test, y_pred, target_names=["Real", "Fake"]))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
    if save:
        os.makedirs(MODEL_DIR, exist_ok=True)
        import joblib
        joblib.dump(vectorizer, VECTORIZER_PATH)
        joblib.dump(classifier, CLASSIFIER_PATH)
        meta = {
            "accuracy": float(acc),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "max_features": max_features,
            "ngram_range": list(ngram_range),
        }
        with open(MODEL_META_PATH, "w") as f:
            json.dump(meta, f, indent=2)
        print(f"Saved vectorizer to {VECTORIZER_PATH}")
        print(f"Saved classifier to {CLASSIFIER_PATH}")
    return vectorizer, classifier


if __name__ == "__main__":
    train()
