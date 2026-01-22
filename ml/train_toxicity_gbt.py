import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

from xgboost import XGBClassifier


DATA_PATH = "ml/data/toxicity_messages.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError("toxicity_messages.csv not found")

data = pd.read_csv(DATA_PATH)
print(f"Loaded {len(data)} rows")

# -------------------------------
# CLEANING (EDGE-CASE SAFE)
# -------------------------------

data["text"] = (
    data["text"]
    .fillna("")
    .astype(str)
    .str.strip()
)
data.loc[data["text"] == "", "text"] = "<EMPTY>"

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

data["caps_ratio"] = pd.to_numeric(data["caps_ratio"], errors="coerce").fillna(0)
data["exclamation_count"] = pd.to_numeric(
    data["exclamation_count"], errors="coerce"
).fillna(0)

data["caps_ratio"] = np.clip(data["caps_ratio"], 0, 1)
data["exclamation_count"] = np.clip(data["exclamation_count"], 0, 10)

data["toxic_label"] = data["toxic_label"].astype(int)

# -------------------------------
# FEATURES
# -------------------------------

TEXT_COL = "text"

NUM_FEATURES = [
    "sender_role_encoded",
    "caps_ratio",
    "exclamation_count"
]

X = data[[TEXT_COL] + NUM_FEATURES]
y = data["toxic_label"]

# -------------------------------
# PIPELINE
# -------------------------------

pipeline = Pipeline(steps=[
    ("preprocessor", ColumnTransformer([
        ("text", TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            max_features=7000
        ), TEXT_COL),
        ("num", StandardScaler(), NUM_FEATURES)
    ])),
    ("classifier", XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        use_label_encoder=False
    ))
])

# -------------------------------
# TRAIN
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

pipeline.fit(X_train, y_train)

preds = pipeline.predict(X_test)

print("\nClassification Report:\n")
print(classification_report(y_test, preds))

# -------------------------------
# SAVE MODEL
# -------------------------------

os.makedirs("ml/models", exist_ok=True)
joblib.dump(pipeline, "ml/models/toxicity_gbt_model.pkl")

print("Toxicity GBT model trained & saved ✅")
