import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error


DATA_PATH = "ml/data/posts_engagement.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError("posts_engagement.csv not found")

data = pd.read_csv(DATA_PATH)
print(f"Loaded {len(data)} rows")

# -------------------------------
# CLEANING (EDGE-CASE SAFE)
# -------------------------------

data["post_text"] = (
    data["post_text"]
    .fillna("")
    .astype(str)
    .str.strip()
)
data.loc[data["post_text"] == "", "post_text"] = "<EMPTY>"

data["author_role"] = (
    data["author_role"]
    .fillna("member")
    .astype(str)
    .str.lower()
)

data["author_role_encoded"] = data["author_role"].map({
    "admin": 1,
    "member": 0
}).fillna(0)

NUM_COLS = [
    "post_length",
    "contains_question",
    "contains_media",
    "posting_hour",
    "days_since_post",
    "engagement_score"
]

for col in NUM_COLS:
    data[col] = pd.to_numeric(data[col], errors="coerce")

data["post_length"] = data["post_length"].fillna(data["post_text"].str.len())
data["contains_question"] = data["contains_question"].fillna(
    data["post_text"].str.contains(r"\?", regex=True).astype(int)
)
data["contains_media"] = data["contains_media"].fillna(0)
data["posting_hour"] = data["posting_hour"].fillna(12)
data["days_since_post"] = data["days_since_post"].fillna(1)

data["engagement_score"] = data["engagement_score"].fillna(0)
data["engagement_score"] = np.clip(data["engagement_score"], 0, None)

# -------------------------------
# FEATURES
# -------------------------------

TEXT_COL = "post_text"
NUM_FEATURES = [
    "author_role_encoded",
    "post_length",
    "contains_question",
    "contains_media",
    "posting_hour",
    "days_since_post"
]

X = data[[TEXT_COL] + NUM_FEATURES]
y = data["engagement_score"]

# -------------------------------
# PIPELINE
# -------------------------------

pipeline = Pipeline(steps=[
    ("preprocessor", ColumnTransformer([
        ("text", TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            max_features=8000
        ), TEXT_COL),
        ("num", StandardScaler(), NUM_FEATURES)
    ])),
    ("regressor", Ridge(alpha=1.0))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

pipeline.fit(X_train, y_train)

preds = pipeline.predict(X_test)
mae = mean_absolute_error(y_test, preds)

print(f"MAE: {mae:.2f}")

os.makedirs("ml/models", exist_ok=True)
joblib.dump(pipeline, "ml/models/post_engagement_model.pkl")

print("Post engagement model trained & saved ✅")
