#### #### message importance train service

import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score


# -------------------------------
# 1. Load data SAFELY
# -------------------------------
DATA_PATH = "ml/data/messages.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError("messages.csv not found")

data = pd.read_csv(DATA_PATH)

print(f"Loaded {len(data)} rows")


# -------------------------------
# 2. STANDARDIZE COLUMNS
# -------------------------------

EXPECTED_COLUMNS = [
    "message_text",
    "sender_role",
    "mentions_count",
    "message_length",
    "is_question",
    "contains_urgency",
    "reply_time_minutes",
    "label"
]

missing_cols = set(EXPECTED_COLUMNS) - set(data.columns)
if missing_cols:
    raise ValueError(f"Missing columns: {missing_cols}")


# -------------------------------
# 3. HANDLE MISSING & BAD VALUES
# -------------------------------

# Text: replace NaN / empty with placeholder
data["message_text"] = (
    data["message_text"]
    .fillna("")
    .astype(str)
    .str.strip()
)

# If message text is still empty, replace with neutral token
data.loc[data["message_text"] == "", "message_text"] = "<EMPTY>"

# Sender role: unknown roles handled
data["sender_role"] = (
    data["sender_role"]
    .fillna("unknown")
    .str.lower()
)

data["sender_role_encoded"] = data["sender_role"].map({
    "admin": 1,
    "member": 0
}).fillna(0)  # unknown → member-level importance

# Numeric columns: coerce + fill
NUMERIC_COLS = [
    "mentions_count",
    "message_length",
    "is_question",
    "contains_urgency",
    "reply_time_minutes"
]

for col in NUMERIC_COLS:
    data[col] = pd.to_numeric(data[col], errors="coerce")

    # Replace NaN with sensible defaults
    if col == "reply_time_minutes":
        data[col] = data[col].fillna(data[col].median())
    else:
        data[col] = data[col].fillna(0)

# Label: drop rows where label is missing
data = data.dropna(subset=["label"])
data["label"] = data["label"].astype(int)

print(f"After cleaning: {len(data)} rows")


# -------------------------------
# 4. OUTLIER PROTECTION
# -------------------------------

# Cap extreme reply times (real systems do this)
data["reply_time_minutes"] = np.clip(
    data["reply_time_minutes"],
    0,
    1440  # 24 hours
)

# Cap message length
data["message_length"] = np.clip(
    data["message_length"],
    0,
    500
)


# -------------------------------
# 5. DEFINE FEATURES
# -------------------------------

TEXT_COL = "message_text"

NUM_FEATURES = [
    "sender_role_encoded",
    "mentions_count",
    "message_length",
    "is_question",
    "contains_urgency",
    "reply_time_minutes"
]

X = data[[TEXT_COL] + NUM_FEATURES]
y = data["label"]


# -------------------------------
# 6. ROBUST TEXT VECTORIZER
# -------------------------------

text_vectorizer = TfidfVectorizer(
    analyzer="char",          # multilingual & typo-safe
    ngram_range=(3, 5),
    lowercase=True,
    min_df=2,                 # ignore ultra-rare noise
    max_features=8000
)


# -------------------------------
# 7. PREPROCESSOR
# -------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        ("text", text_vectorizer, TEXT_COL),
        ("num", StandardScaler(), NUM_FEATURES)
    ],
    remainder="drop"
)


# -------------------------------
# 8. MODEL PIPELINE
# -------------------------------

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced"  # handles class imbalance
    ))
])


# -------------------------------
# 9. TRAIN / TEST SPLIT
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)


# -------------------------------
# 10. TRAIN
# -------------------------------

pipeline.fit(X_train, y_train)


# -------------------------------
# 11. EVALUATE
# -------------------------------

preds = pipeline.predict(X_test)
acc = accuracy_score(y_test, preds)

print(f"Accuracy: {acc:.3f}")


# -------------------------------
# 12. SAVE MODEL
# -------------------------------

os.makedirs("ml/models", exist_ok=True)
joblib.dump(pipeline, "ml/models/importance_model.pkl")

print("Robust ML pipeline saved successfully ✅")
