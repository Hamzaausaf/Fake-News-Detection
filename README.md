# Fake News Detection System

Multi-modal Fake News Detection: **Text**, **URL**, **File** (.txt, .pdf, .docx), and **Image** (OCR) with optional **Text + Image fusion**.

---

## Project structure

```
Fake news detection/
├── app.py                 # Flask backend (all routes)
├── model_train.py         # Train TF-IDF + Logistic Regression, save .pkl
├── config.py              # Paths and settings
├── requirements.txt
├── dataset/
│   └── news_dataset.csv   # Your dataset (label, text)
├── models/                # Saved vectorizer & classifier (created on first train)
├── uploads/               # Temp uploads (auto-cleaned)
├── frontend/              # React (Vite) UI
│   ├── package.json
│   ├── vite.config.js
│   ├── index.html
│   └── src/
│       ├── main.jsx
│       ├── App.jsx
│       ├── api.js
│       └── ResultCard.jsx
├── train_colab.ipynb      # Google Colab training option
└── README.md
```

---

## Setup (step-by-step)

### 1. Python backend

- **Python 3.10+** recommended.

```bash
cd "Fake news detection"
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate   # Linux/Mac

pip install -r requirements.txt
```

- **Tesseract OCR** (for image upload):  
  - Download and install from [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki).  
  - Add Tesseract to PATH, or set `pytesseract.pytesseract.tesseract_cmd` in code to the executable path.

- **NLTK** (optional): first run may download data:

```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt'); nltk.download('punkt_tab')"
```

### 2. Train the model (once)

Model is trained automatically on first API request if no saved model exists. To train explicitly:

```bash
python model_train.py
```

This reads `dataset/news_dataset.csv`, trains TF-IDF + Logistic Regression, and saves:

- `models/tfidf_vectorizer.pkl`
- `models/classifier.pkl`
- `models/model_meta.json`

### 3. Run Flask backend

```bash
python app.py
```

Backend runs at **http://localhost:5000**.

### 4. React frontend

```bash
cd frontend
npm install
npm run dev
```

Frontend runs at **http://localhost:3000** and proxies `/api` to the backend.

### 5. Use the app

- Open **http://localhost:3000**.
- Use tabs: **Text**, **URL**, **File**, **Image**, **Text + Image**.
- Submit and see: **Real** (green) / **Fake** (red), **confidence %**, and **important words**.

---

## Google Colab training option

1. Upload your project (or at least `dataset/news_dataset.csv`, `model_train.py`, `config.py`, and `utils/`) to Google Drive or upload the CSV to Colab.
2. Open `train_colab.ipynb` in Colab.
3. Run the cells to install dependencies, mount Drive (if needed), and run `model_train.py` with your dataset path.
4. Download `models/*.pkl` and place them in your local `models/` folder so the Flask app uses the trained model.

See the notebook for exact steps and path adjustments.

---

## Multi-modal fusion (how it works)

When both **text** and **image** are provided:

1. **Text path**: input text is preprocessed and sent to the same TF-IDF + classifier → probability of **Fake** (and **Real**).
2. **Image path**: image is run through **Tesseract OCR** → extracted text → same TF-IDF + classifier → probability of **Fake** (and **Real**).
3. **Fusion**:  
   - `P_fake_fused = TEXT_WEIGHT * P_fake_text + IMAGE_WEIGHT * P_fake_image`  
   - Default weights: `TEXT_WEIGHT = 0.7`, `IMAGE_WEIGHT = 0.3` (in `config.py`).  
4. **Final label**:  
   - If `P_fake_fused >= 0.5` → **Fake**, else **Real**.  
   - **Confidence** shown is the fused probability for the chosen label (as %).

So “multimodal” here means: two **text-based** predictions (one from typed/pasted text, one from OCR from image), then a **weighted average** of the two Fake probabilities to get the final decision.

---

## API endpoints

| Method | Endpoint | Body / usage |
|--------|----------|--------------|
| GET | `/api/health` | — |
| POST | `/api/predict/text` | `{"text": "..."}` |
| POST | `/api/predict/url` | `{"url": "https://..."}` |
| POST | `/api/predict/file` | `multipart/form-data`: `file` |
| POST | `/api/predict/image` | `multipart/form-data`: `file` |
| POST | `/api/predict/multimodal` | `multipart`: `text`, `image` (optional) |
| GET | `/api/history` | — (last 50 predictions from SQLite) |

---

## Dataset format

- **CSV** with columns: `label`, `text`.
- **label**: `REAL` or `FAKE`.
- **text**: full article or claim text (multiline OK).

The app loads from `dataset/news_dataset.csv` by default; you can change the path in `config.py` or pass it when calling `train()`.

---

## Tech stack

- **Backend**: Python, Flask, Flask-CORS, scikit-learn, Pandas, BeautifulSoup, Newspaper3k, PyPDF2, python-docx, Tesseract (pytesseract), Pillow, NLTK (optional), SQLite.
- **Frontend**: React 18, Vite, CSS modules.
- **Model**: TF-IDF + Logistic Regression; optional Colab training via `train_colab.ipynb`.
