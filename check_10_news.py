"""
Test the fake news detector with 10 samples: 5 REAL and 5 FAKE from the dataset.
Run from project root: python check_10_news.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
from config import DATASET_CSV
from app import get_model, predict_from_text

def main():
    # Load dataset and pick 5 REAL + 5 FAKE (use first 5 of each for reproducibility)
    df = pd.read_csv(DATASET_CSV, on_bad_lines="skip", encoding="utf-8", quoting=1)
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(str).str.upper().str.strip()
    df = df[df["label"].isin(("FAKE", "REAL"))]

    real_df = df[df["label"] == "REAL"].head(5)
    fake_df = df[df["label"] == "FAKE"].head(5)
    samples = []
    for _, row in real_df.iterrows():
        samples.append(("REAL", row["text"]))
    for _, row in fake_df.iterrows():
        samples.append(("FAKE", row["text"]))

    print("Loading model...")
    get_model()
    print("Running predictions on 10 news (5 Real, 5 Fake)...\n")

    results = []
    for i, (expected, text) in enumerate(samples, 1):
        # Use first 2000 chars so we don't print huge blocks
        text_short = (text or "")[:2000].strip()
        out = predict_from_text(text_short)
        pred = out["label"]
        conf = out["confidence"]
        ok = "OK" if pred.upper() == expected else "WRONG"
        results.append((i, expected, pred, conf, ok))
        preview = (text_short[:80] + "..." if len(text_short) > 80 else text_short).replace("\n", " ")
        print(f"  [{i}] Expected: {expected}  ->  Predicted: {pred} ({conf}%)  {ok}")
        print(f"      Preview: {preview}")
        print()

    # Summary
    correct = sum(1 for r in results if r[4] == "OK")
    print("=" * 60)
    print(f"RESULT: {correct}/10 correct ({100 * correct / 10:.0f}%)")
    print("=" * 60)
    print("\nDetail:")
    print(f"  {'#':<3} {'Expected':<6} {'Predicted':<6} {'Conf':<8} {'OK'}")
    print("  " + "-" * 40)
    for r in results:
        print(f"  {r[0]:<3} {r[1]:<6} {r[2]:<6} {r[3]:<8} {r[4]}")


if __name__ == "__main__":
    main()
