import joblib
import pandas as pd

model = joblib.load("ml/models/feed_ranking_model.pkl")


def predict_feed_rank(
    engagement_score,
    toxicity_score,
    author_role="member",
    posting_hour=12,
    days_since_post=0,
    manual_boost=0
):
    # ---------- Safety ----------
    engagement_score = float(engagement_score or 0)
    toxicity_score = float(toxicity_score or 0)

    posting_hour = int(posting_hour or 12)
    days_since_post = int(days_since_post or 0)
    manual_boost = int(manual_boost or 0)

    author_role_encoded = 1 if author_role == "admin" else 0

    # ---------- DataFrame ----------
    df = pd.DataFrame([{
        "engagement_score": engagement_score,
        "toxicity_score": toxicity_score,
        "author_role_encoded": author_role_encoded,
        "posting_hour": posting_hour,
        "days_since_post": days_since_post,
        "manual_boost": manual_boost
    }])

    # ---------- Prediction ----------
    score = model.predict(df)[0]
    return float(score)


# ---------- Local Test ----------
if __name__ == "__main__":
    posts = [
        {"engagement_score": 40, "toxicity_score": 0.02, "author_role": "admin"},
        {"engagement_score": 30, "toxicity_score": 0.7},
        {"engagement_score": 15, "toxicity_score": 0.1},
    ]

    for p in posts:
        print(p, "→ rank:", predict_feed_rank(**p))
