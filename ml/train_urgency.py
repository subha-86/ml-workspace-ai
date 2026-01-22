import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


# -------------------------------
# 1. Load data safely
# -------------------------------
DATA_PATH = "ml/data/message_urgency.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError("message_urgency.csv not found")

data = pd.read_csv(DATA_PATH)
print(f"Loaded {len(data)} rows")


# -------------------------------
# 2. Validate columns
# -------------------------------
REQUIRED_COLS = [
    "message_text",
    "sender_role",
    "mentions_count",
    "message_length",
    "is_question",
    "contains_urgency",
    "urgent_label"
]

missing = set(REQUIRED_COLS) - set(data.columns)
if missing:
    raise ValueError(f"Missing columns: {missing}")


# -------------------------------
# 3. Clean & normalize
# -------------------------------

# Message text
data["message_text"] = (
    data["message_text"]
    .fillna("")
    .astype(str)
    .str.strip()
)
data.loc[data["message_text"] == "", "message_text"] = "<EMPTY>"

# Sender role
data["sender_role"] = (
    data["sender_role"]
    .fillna("member")
    .astype(str)
    .str.lower()
)

data["sender_role_encoded"] = data["sender_role"].map({
    "admin": 1,
    "member": 0
}).fillna(0)

# Numeric columns
NUM_COLS = [
    "mentions_count",
    "message_length",
    "is_question",
    "contains_urgency"
]

for col in NUM_COLS:
    data[col] = pd.to_numeric(data[col], errors="coerce").fillna(0)

# Cap message length
data["message_length"] = np.clip(data["message_length"], 0, 500)

# Label
data = data.dropna(subset=["urgent_label"])
data["urgent_label"] = data["urgent_label"].astype(int)

print(f"After cleaning: {len(data)} rows")


# -------------------------------
# 4. Features / target
# -------------------------------
TEXT_COL = "message_text"

NUM_FEATURES = [
    "sender_role_encoded",
    "mentions_count",
    "message_length",
    "is_question",
    "contains_urgency"
]

X = data[[TEXT_COL] + NUM_FEATURES]
y = data["urgent_label"]


# -------------------------------
# 5. Text vectorizer (urgency-friendly)
# -------------------------------
text_vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(2, 5),     # catches !!!, CAPS, emojis, short commands
    lowercase=True,
    min_df=2,
    max_features=6000
)


# -------------------------------
# 6. Preprocessor
# -------------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("text", text_vectorizer, TEXT_COL),
        ("num", StandardScaler(), NUM_FEATURES)
    ]
)


# -------------------------------
# 7. Pipeline
# -------------------------------
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    ))
])


# -------------------------------
# 8. Train / test split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)


# -------------------------------
# 9. Train
# -------------------------------
pipeline.fit(X_train, y_train)


# -------------------------------
# 10. Evaluate
# -------------------------------
preds = pipeline.predict(X_test)
acc = accuracy_score(y_test, preds)
print(f"Urgency model accuracy: {acc:.3f}")


# -------------------------------
# 11. Save model
# -------------------------------
os.makedirs("ml/models", exist_ok=True)
joblib.dump(pipeline, "ml/models/urgency_model.pkl")

print("Urgency model saved successfully ✅")
