## message urgency prediction service
import joblib
import pandas as pd
import os


# -------------------------------
# 1. Load model
# -------------------------------
MODEL_PATH = "ml/models/urgency_model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Urgency model not found. Train first.")

model = joblib.load(MODEL_PATH)
print("Urgency model loaded ✅")


# -------------------------------
# 2. Safe input builder
# -------------------------------
def build_input(
    message_text,
    sender_role=None,
    mentions_count=None,
    message_length=None,
    is_question=None,
    contains_urgency=None
):
    # Text
    if message_text is None or str(message_text).strip() == "":
        message_text = "<EMPTY>"
    message_text = str(message_text)

    # Sender role
    sender_role = str(sender_role).lower() if sender_role else "member"
    sender_role_encoded = 1 if sender_role == "admin" else 0

    # Helpers
    def safe_int(val, default=0):
        try:
            return int(val)
        except Exception:
            return default

    mentions_count = safe_int(mentions_count, 0)
    message_length = safe_int(message_length, len(message_text))
    is_question = safe_int(is_question, 1 if "?" in message_text else 0)

    # Urgency heuristic if missing
    contains_urgency = safe_int(
        contains_urgency,
        1 if any(w in message_text.lower()
                 for w in ["urgent", "asap", "now", "immediately", "eod"])
        or "!" in message_text
        or message_text.isupper()
        else 0
    )

    # Cap values
    message_length = min(max(message_length, 0), 500)

    return pd.DataFrame([{
        "message_text": message_text,
        "sender_role_encoded": sender_role_encoded,
        "mentions_count": mentions_count,
        "message_length": message_length,
        "is_question": is_question,
        "contains_urgency": contains_urgency
    }])


# -------------------------------
# 3. Prediction function
# -------------------------------
def predict_urgency(**kwargs):
    X = build_input(**kwargs)
    score = model.predict_proba(X)[0][1]
    return round(float(score), 3)


# -------------------------------
# 4. Demo tests
# -------------------------------
if __name__ == "__main__":

    samples = [
        {"message_text": "SERVER DOWN ASAP!!!", "sender_role": "admin"},
        {"message_text": "pls check when free", "sender_role": "member"},
        {"message_text": "@team deploy blocked now", "sender_role": "admin", "mentions_count": 1},
        {"message_text": "ok noted", "sender_role": "member"},
        {"message_text": "deploy kar diya", "sender_role": "member"},
        {"message_text": None}
    ]

    for s in samples:
        print(f"Message: {s.get('message_text')} → Urgency: {predict_urgency(**s)}")
