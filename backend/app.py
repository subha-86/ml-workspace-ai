from fastapi import FastAPI
from pydantic import BaseModel

# IMPORT YOUR ML FUNCTIONS
from ml.predict_importance import predict_importance
from ml.predict_urgency import predict_urgency
from ml.predict_toxicity import predict_toxicity
from ml.predict_post_engagement import predict_post_engagement
from ml.predict_feed_ranking import predict_feed_rank


app = FastAPI(title="ML Workspace Backend")


# =========================
# REQUEST SCHEMAS
# =========================

class MessageRequest(BaseModel):
    text: str
    sender_role: str = "member"


class PostRequest(BaseModel):
    post_text: str
    author_role: str = "member"


# =========================
# MESSAGE ANALYSIS ENDPOINT
# =========================

@app.post("/analyze-message")
def analyze_message(req: MessageRequest):
    importance = predict_importance(
        message_text=req.text,
        sender_role=req.sender_role
    )

    urgency = predict_urgency(
        message_text=req.text,
        sender_role=req.sender_role
    )

    toxicity = predict_toxicity(
        text=req.text,
        sender_role=req.sender_role
    )

    flags = []

    if urgency > 0.8:
        flags.append("urgent")

    if importance > 0.7:
        flags.append("important")

    if toxicity > 0.85:
        flags.append("high_toxicity")
    elif toxicity > 0.6:
        flags.append("warning")

    return {
        "text": req.text,
        "importance": round(importance, 3),
        "urgency": round(urgency, 3),
        "toxicity": round(toxicity, 3),
        "flags": flags
    }


# =========================
# POST ANALYSIS ENDPOINT
# =========================

@app.post("/analyze-post")
def analyze_post(req: PostRequest):
    engagement = predict_post_engagement(
        post_text=req.post_text,
        author_role=req.author_role
    )

    toxicity = predict_toxicity(req.post_text, req.author_role)

    feed_rank = predict_feed_rank(
        engagement_score=engagement,
        toxicity_score=toxicity,
        author_role=req.author_role
    )

    flags = []

    if toxicity > 0.85:
        flags.append("high_toxicity")
    elif toxicity > 0.6:
        flags.append("warning")

    return {
        "post_text": req.post_text,
        "engagement": round(float(engagement), 2),
        "toxicity": round(float(toxicity), 3),
        "feed_rank_score": round(float(feed_rank), 2),
        "flags": flags
    }


# =========================
# HEALTH CHECK
# =========================

@app.get("/")
def health():
    return {"status": "ML backend running ✅"}
