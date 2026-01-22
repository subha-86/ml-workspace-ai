import joblib
import pandas as pd
import os

MODEL_PATH = "ml/models/toxicity_gbt_model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Toxicity model not found")

model = joblib.load(MODEL_PATH)


def predict_toxicity(
    text,
    sender_role="member",
    caps_ratio=None,
    exclamation_count=None
):
    if text is None or str(text).strip() == "":
        text = "<EMPTY>"

    text = str(text)

    if caps_ratio is None:
        caps_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)

    if exclamation_count is None:
        exclamation_count = text.count("!")

    df = pd.DataFrame([{
        "text": text,
        "sender_role_encoded": 1 if sender_role == "admin" else 0,
        "caps_ratio": min(max(float(caps_ratio), 0), 1),
        "exclamation_count": min(max(int(exclamation_count), 0), 10)
    }])

    score = model.predict_proba(df)[0][1]
    return round(float(score), 3)


if __name__ == "__main__":
    tests = [
        "you are stupid",
        "PLEASE FIX THIS NOW!!!",
        "thanks for the update",
        "what the hell is this?",
        None,
        "👍"
    ]

    for t in tests:
        print(f"{t} → toxicity: {predict_toxicity(t)}")
