"""
Test the fake news detector with 5 MANUALLY written news (known Real/Fake).
Run from project root: python check_manual_5.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app import get_model, predict_from_text

# 5 manually written samples: (Expected label, News text)
MANUAL_SAMPLES = [
    ("REAL", """
    The Reserve Bank of India kept the repo rate unchanged at 6.5 percent on Friday, in line with market expectations. 
    The Monetary Policy Committee voted unanimously to hold rates, citing easing inflation and stable growth. 
    Governor Shaktikanta Das said the decision was consistent with the objective of achieving the 4 percent inflation target.
    """),
    ("FAKE", """
    SHOCKING: Government secretly installing 5G chips in COVID vaccines to control your mind! 
    A leaked document from an anonymous source reveals that Bill Gates and big pharma are behind the plot. 
    Share this before they delete it! Wake up people! #TruthExposed #VaccineScam
    """),
    ("REAL", """
    Mumbai airport handled a record 4.5 million passengers in January, up 12 percent from a year earlier, 
    the airport operator said in a statement. The growth was driven by more international flights and 
    strong domestic demand. The airport is India's second busiest after Delhi.
    """),
    ("FAKE", """
    BREAKING: Celebrity couple secretly divorced six months ago! Insiders say they only stay together 
    for the cameras. You won't believe what we found. Click here for the full story. 
    Comment YES if you want part 2. This will go viral!
    """),
    ("REAL", """
    India and France signed an agreement on Tuesday to expand cooperation in defence and clean energy. 
    The pact includes joint development of engines and collaboration on small modular reactors. 
    Officials from both sides described the talks as productive and said more announcements would follow.
    """),
]


def main():
    print("Loading model...")
    get_model()
    print("Running predictions on 5 MANUAL news (3 Real, 2 Fake)...\n")

    results = []
    for i, (expected, text) in enumerate(MANUAL_SAMPLES, 1):
        text_clean = (text or "").strip()
        out = predict_from_text(text_clean)
        pred = out["label"]
        conf = out["confidence"]
        ok = "OK" if pred.upper() == expected else "WRONG"
        results.append((i, expected, pred, conf, ok))
        preview = (text_clean[:70] + "..." if len(text_clean) > 70 else text_clean).replace("\n", " ")
        print(f"  [{i}] Expected: {expected}  ->  Predicted: {pred} ({conf}%)  {ok}")
        print(f"      Preview: {preview}")
        print()

    correct = sum(1 for r in results if r[4] == "OK")
    print("=" * 55)
    print(f"RESULT: {correct}/5 correct ({100 * correct / 5:.0f}%)")
    print("=" * 55)
    print("\nDetail:")
    print(f"  {'#':<3} {'Expected':<8} {'Predicted':<8} {'Conf':<8} {'Result'}")
    print("  " + "-" * 45)
    for r in results:
        print(f"  {r[0]:<3} {r[1]:<8} {r[2]:<8} {r[3]:<8} {r[4]}")


if __name__ == "__main__":
    main()
