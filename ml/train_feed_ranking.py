import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

from xgboost import XGBRegressor


DATA_PATH = "ml/data/feed_ranking.csv"

data = pd.read_csv(DATA_PATH)
print(f"Loaded {len(data)} rows")

data["author_role_encoded"] = data["author_role"].map({
    "admin": 1,
    "member": 0
}).fillna(0)

NUM_FEATURES = [
    "engagement_score",
    "toxicity_score",
    "author_role_encoded",
    "posting_hour",
    "days_since_post",
    "manual_boost"
]

X = data[NUM_FEATURES]
y = data["feed_rank_score"]

pipeline = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("model", XGBRegressor(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9
    ))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

pipeline.fit(X_train, y_train)

preds = pipeline.predict(X_test)
mae = mean_absolute_error(y_test, preds)

print(f"Feed ranking MAE: {mae:.2f}")

os.makedirs("ml/models", exist_ok=True)
joblib.dump(pipeline, "ml/models/feed_ranking_model.pkl")

print("Feed ranking model trained & saved ✅")
