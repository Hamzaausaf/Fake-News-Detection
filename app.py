"""
Fake News Detection System - Flask backend.
Supports: Text, Image upload, and Multi-modal (text + image) fusion.
"""
import os
import sqlite3
import uuid
from datetime import datetime

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib

from config import (
    VECTORIZER_PATH,
    CLASSIFIER_PATH,
    MODEL_META_PATH,
    UPLOAD_DIR,
    TEXT_WEIGHT,
    IMAGE_WEIGHT,
    ALLOWED_IMAGE_EXTENSIONS,
    MAX_CONTENT_LENGTH,
)
from utils.text_processing import preprocess_for_model, get_top_important_words
from utils.image_utils import extract_text_from_image

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
CORS(app)

# Global model (loaded on first use)
_vectorizer = None
_classifier = None


def get_model():
    """Load or train model once."""
    global _vectorizer, _classifier
    if _vectorizer is not None and _classifier is not None:
        return _vectorizer, _classifier
    if os.path.isfile(VECTORIZER_PATH) and os.path.isfile(CLASSIFIER_PATH):
        _vectorizer = joblib.load(VECTORIZER_PATH)
        _classifier = joblib.load(CLASSIFIER_PATH)
        return _vectorizer, _classifier
    # Train and save
    from model_train import train
    _vectorizer, _classifier = train(save=True)
    return _vectorizer, _classifier


def predict_from_text(text: str):
    """Return prediction dict: label, confidence, top_words."""
    text = (text or "").strip()
    if not text:
        return {"label": "Unknown", "confidence": 0.0, "top_words": [], "error": "Empty text"}
    vectorizer, classifier = get_model()
    cleaned = preprocess_for_model(text)
    if not cleaned:
        return {"label": "Unknown", "confidence": 0.0, "top_words": [], "error": "No content after preprocessing"}
    X = vectorizer.transform([cleaned])
    proba = classifier.predict_proba(X)[0]
    # class 0 = Real, class 1 = Fake
    pred = classifier.predict(X)[0]
    label = "Fake" if pred == 1 else "Real"
    confidence = float(proba[pred])
    top_words = get_top_important_words(vectorizer, classifier, cleaned, top_n=10, class_idx=1)
    word_count = len(cleaned.split())
    conf_pct = round(confidence * 100, 2)
    hint = None
    if word_count < 25:
        hint = "Short snippet. This model is trained on full news articles—it detects style and patterns, not world facts. For better results paste a full article."
    elif label == "Real" and 55 <= conf_pct <= 72:
        hint = "Confidence is uncertain. The model judges writing style, not facts—verify from other sources."
    if _looks_absurd_or_satire(text):
        hint = "This may be satire or false. The model does not check facts—verify from other sources."
    return {
        "label": label,
        "confidence": conf_pct,
        "top_words": [w[0] for w in top_words],
        "error": None,
        "hint": hint,
    }


def _looks_absurd_or_satire(text: str) -> bool:
    """Simple heuristic: phrases that often appear in absurd/satirical fake news."""
    if not text:
        return False
    t = text.lower()
    patterns = [
        ("pigeon", "internet"),
        ("pigeon", "wi-fi"),
        ("pigeon", "wifi"),
        ("birds", "deliver", "internet"),
        ("routers on their backs"),
        ("routers on backs"),
        ("trained pigeons", "internet"),
        ("cats elected", "mayor"),
        ("zombie", "outbreak", "confirmed"),
    ]
    for p in patterns:
        if isinstance(p, tuple):
            if all(phrase in t for phrase in p):
                return True
        elif p in t:
            return True
    return False


def init_db():
    """Initialize SQLite DB for prediction history."""
    conn = sqlite3.connect(os.path.join(os.path.dirname(__file__), "fake_news.db"))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id TEXT PRIMARY KEY,
            input_type TEXT,
            created_at TEXT,
            label TEXT,
            confidence REAL,
            top_words TEXT,
            preview TEXT
        )
    """)
    conn.commit()
    conn.close()


def save_prediction(input_type: str, result: dict, preview: str = ""):
    try:
        conn = sqlite3.connect(os.path.join(os.path.dirname(__file__), "fake_news.db"))
        conn.execute(
            "INSERT INTO predictions (id, input_type, created_at, label, confidence, top_words, preview) VALUES (?,?,?,?,?,?,?)",
            (
                str(uuid.uuid4()),
                input_type,
                datetime.utcnow().isoformat(),
                result.get("label", ""),
                result.get("confidence", 0),
                ",".join(result.get("top_words", [])[:10]),
                (preview or "")[:500],
            ),
        )
        conn.commit()
        conn.close()
    except Exception:
        pass


@app.route("/")
def index():
    """Redirect or show info: UI runs on port 3000, this is the API."""
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Fake News API</title></head><body style='font-family:sans-serif;max-width:600px;margin:2rem auto;padding:1rem'>"
        "<h1>Fake News Detection API</h1>"
        "<p>This is the <strong>backend</strong>. The web UI runs separately.</p>"
        "<p>→ Open the <strong>frontend</strong> at <a href='http://localhost:3000'>http://localhost:3000</a> (run <code>npm start</code> in the <code>frontend</code> folder first).</p>"
        "<p><a href='/api/health'>/api/health</a> – check API and model status</p>"
        "</body></html>"
    ), 200


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": _vectorizer is not None})


@app.route("/api/predict/text", methods=["POST"])
def predict_text():
    data = request.get_json() or {}
    text = data.get("text", "")
    result = predict_from_text(text)
    save_prediction("text", result, text[:300])
    return jsonify(result)


def allowed_file(filename, allowed):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed


@app.route("/api/predict/image", methods=["POST"])
def predict_image():
    if "file" not in request.files:
        return jsonify({"error": "No file part", "label": "Unknown", "confidence": 0.0, "top_words": []})
    f = request.files["file"]
    if f.filename == "":
        return jsonify({"error": "No selected file", "label": "Unknown", "confidence": 0.0, "top_words": []})
    if not allowed_file(f.filename, ALLOWED_IMAGE_EXTENSIONS):
        return jsonify({"error": "Allowed: .jpg, .jpeg, .png, .webp", "label": "Unknown", "confidence": 0.0, "top_words": []})
    path = os.path.join(UPLOAD_DIR, f.filename)
    f.save(path)
    try:
        ok, text_or_err = extract_text_from_image(path)
        if not ok:
            return jsonify({"error": text_or_err, "label": "Unknown", "confidence": 0.0, "top_words": []})
        result = predict_from_text(text_or_err)
        save_prediction("image", result, text_or_err[:300])
        return jsonify(result)
    finally:
        if os.path.isfile(path):
            try:
                os.remove(path)
            except Exception:
                pass


@app.route("/api/predict/multimodal", methods=["POST"])
def predict_multimodal():
    """
    Multi-modal fusion: optional 'text' and/or 'image' (file).
    If both provided: final confidence = TEXT_WEIGHT * text_conf + IMAGE_WEIGHT * image_conf.
    Label = Fake if fused probability for Fake > 0.5 else Real.
    """
    # Text can come from form (multipart) or JSON body
    if request.form.get("text") is not None:
        text = request.form.get("text") or ""
    else:
        try:
            data = request.get_json(silent=True)
            text = (data.get("text", "") or "") if isinstance(data, dict) else ""
        except Exception:
            text = ""
    has_text = bool((text or "").strip())
    has_image = "image" in request.files and request.files["image"].filename
    if not has_text and not has_image:
        return jsonify({
            "label": "Unknown",
            "confidence": 0.0,
            "top_words": [],
            "error": "Provide either text or image (or both)",
            "fusion": None,
        })
    text_result = None
    image_result = None
    if has_text:
        text_result = predict_from_text(text)
    if has_image:
        f = request.files["image"]
        path = os.path.join(UPLOAD_DIR, f.filename or "img")
        f.save(path)
        try:
            ok, extracted = extract_text_from_image(path)
            if ok:
                image_result = predict_from_text(extracted)
            else:
                image_result = {"label": "Unknown", "confidence": 0.0, "top_words": [], "error": extracted}
        finally:
            if os.path.isfile(path):
                try:
                    os.remove(path)
                except Exception:
                    pass
    # Fusion: weighted average of confidence toward "Fake"
    if text_result and image_result and not text_result.get("error") and not image_result.get("error"):
        conf_fake_text = (text_result["confidence"] / 100.0) if text_result["label"] == "Fake" else (1 - text_result["confidence"] / 100.0)
        conf_fake_img = (image_result["confidence"] / 100.0) if image_result["label"] == "Fake" else (1 - image_result["confidence"] / 100.0)
        fused_fake_prob = TEXT_WEIGHT * conf_fake_text + IMAGE_WEIGHT * conf_fake_img
        fused_label = "Fake" if fused_fake_prob >= 0.5 else "Real"
        fused_confidence = fused_fake_prob * 100 if fused_label == "Fake" else (1 - fused_fake_prob) * 100
        top_words = list(dict.fromkeys((text_result.get("top_words") or []) + (image_result.get("top_words") or [])))[:10]
        out = {
            "label": fused_label,
            "confidence": round(fused_confidence, 2),
            "top_words": top_words,
            "error": None,
            "fusion": {
                "text_label": text_result["label"],
                "text_confidence": text_result["confidence"],
                "image_label": image_result["label"],
                "image_confidence": image_result["confidence"],
            },
        }
        save_prediction("multimodal", out, text[:300])
        return jsonify(out)
    if text_result and not text_result.get("error"):
        save_prediction("multimodal", text_result, text[:300])
        return jsonify({**text_result, "fusion": {"text_only": True}})
    if image_result and not image_result.get("error"):
        save_prediction("multimodal", image_result, "")
        return jsonify({**image_result, "fusion": {"image_only": True}})
    return jsonify({
        "label": "Unknown",
        "confidence": 0.0,
        "top_words": [],
        "error": text_result.get("error") or image_result.get("error") or "No valid input",
        "fusion": None,
    })


@app.route("/api/history", methods=["GET"])
def history():
    """Return recent prediction history from SQLite."""
    try:
        conn = sqlite3.connect(os.path.join(os.path.dirname(__file__), "fake_news.db"))
        rows = conn.execute(
            "SELECT id, input_type, created_at, label, confidence, top_words FROM predictions ORDER BY created_at DESC LIMIT 50"
        ).fetchall()
        conn.close()
        return jsonify([
            {"id": r[0], "input_type": r[1], "created_at": r[2], "label": r[3], "confidence": r[4], "top_words": (r[5] or "").split(",") if r[5] else []}
            for r in rows
        ])
    except Exception:
        return jsonify([])


if __name__ == "__main__":
    init_db()
    get_model()
    app.run(host="0.0.0.0", port=5000, debug=True)
