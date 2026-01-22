#### message importance prediction service

import joblib
import pandas as pd
import os

# -------------------------------
# 1. Load trained pipeline
# -------------------------------
MODEL_PATH = "ml/models/importance_model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Trained model not found. Run training first.")

model = joblib.load(MODEL_PATH)


# -------------------------------
# 2. SAFE INPUT BUILDER
# -------------------------------
def build_input(
    message_text,
    sender_role=None,
    mentions_count=None,
    message_length=None,
    is_question=None,
    contains_urgency=None,
    reply_time_minutes=None
):
    """
    Builds a safe DataFrame for prediction.
    Handles missing, noisy, and real-time inputs.
    """

    # --- Text ---
    if message_text is None or str(message_text).strip() == "":
        message_text = "<EMPTY>"

    message_text = str(message_text)

    # --- Sender role ---
    sender_role = str(sender_role).lower() if sender_role else "member"
    sender_role_encoded = 1 if sender_role == "admin" else 0

    # --- Numeric safety ---
    def safe_int(value, default=0):
        try:
            return int(value)
        except Exception:
            return default

    mentions_count = safe_int(mentions_count, 0)
    message_length = safe_int(message_length, len(message_text))
    is_question = safe_int(is_question, 1 if "?" in message_text else 0)
    contains_urgency = safe_int(
        contains_urgency,
        1 if any(w in message_text.lower() for w in ["urgent", "asap", "pls"]) else 0
    )
    reply_time_minutes = safe_int(reply_time_minutes, 30)

    # --- Cap extreme values ---
    reply_time_minutes = min(max(reply_time_minutes, 0), 1440)
    message_length = min(max(message_length, 0), 500)

    return pd.DataFrame([{
        "message_text": message_text,
        "sender_role_encoded": sender_role_encoded,
        "mentions_count": mentions_count,
        "message_length": message_length,
        "is_question": is_question,
        "contains_urgency": contains_urgency,
        "reply_time_minutes": reply_time_minutes
    }])


# -------------------------------
# 3. PREDICTION FUNCTION (FIXED)
# -------------------------------
def predict_importance(
    message_text,
    sender_role=None,
    mentions_count=None,
    message_length=None,
    is_question=None,
    contains_urgency=None,
    reply_time_minutes=None
):
    """
    Returns importance score between 0 and 1
    """
    X = build_input(
        message_text=message_text,
        sender_role=sender_role,
        mentions_count=mentions_count,
        message_length=message_length,
        is_question=is_question,
        contains_urgency=contains_urgency,
        reply_time_minutes=reply_time_minutes
    )

    score = model.predict_proba(X)[0][1]
    return float(score)


# -------------------------------
# 4. EXAMPLES (LOCAL TESTS)
# -------------------------------
if __name__ == "__main__":

    tests = [
        {"message_text": "ok", "sender_role": "member"},
        {"message_text": "@team prod server down asap!!!", "sender_role": "admin", "mentions_count": 1},
        {"message_text": "deploy kar diya", "sender_role": "member"},
        {"message_text": "can u review this?", "sender_role": "member"},
        {"message_text": None, "sender_role": None}
    ]

    for t in tests:
        score = predict_importance(**t)
        print(f"Message: {t.get('message_text')} → Importance: {score}")
