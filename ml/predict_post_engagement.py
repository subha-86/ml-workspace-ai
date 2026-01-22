import joblib
import pandas as pd
import os

# -------------------------------
# 1. Load trained model
# -------------------------------
MODEL_PATH = "ml/models/post_engagement_model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Post engagement model not found. Train it first.")

model = joblib.load(MODEL_PATH)


# -------------------------------
# 2. Prediction function
# -------------------------------
def predict_post_engagement(
    post_text,
    author_role="member",
    contains_media=0,
    posting_hour=12,
    days_since_post=1
):
    # -------- Text safety --------
    if post_text is None or str(post_text).strip() == "":
        post_text = "<EMPTY>"

    post_text = str(post_text)

    # -------- Role encoding --------
    author_role_encoded = 1 if author_role == "admin" else 0

    # -------- Numeric safety --------
    try:
        contains_media = int(contains_media)
    except Exception:
        contains_media = 0

    try:
        posting_hour = int(posting_hour)
    except Exception:
        posting_hour = 12

    try:
        days_since_post = int(days_since_post)
    except Exception:
        days_since_post = 1

    posting_hour = min(max(posting_hour, 0), 23)
    days_since_post = max(days_since_post, 0)

    # -------- Build input --------
    df = pd.DataFrame([{
        "post_text": post_text,
        "author_role_encoded": author_role_encoded,
        "post_length": len(post_text),
        "contains_question": int("?" in post_text),
        "contains_media": contains_media,
        "posting_hour": posting_hour,
        "days_since_post": days_since_post
    }])

    # -------- Predict --------
    score = model.predict(df)[0]
    return max(float(score), 0.0)


# -------------------------------
# 3. Local tests (safe)
# -------------------------------
if __name__ == "__main__":
    tests = [
        {"post_text": "Server incident resolved", "author_role": "admin"},
        {"post_text": "Team lunch pics 🎉", "contains_media": 1},
        {"post_text": "What do you think about async work?"},
        {"post_text": None}
    ]

    for t in tests:
        print(t.get("post_text"), "→", predict_post_engagement(**t))
