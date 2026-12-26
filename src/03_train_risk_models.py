import pandas as pd
import numpy as np
from pathlib import Path
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)
from xgboost import XGBClassifier

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
ML_DATA_PATH = BASE_DIR / "data" / "processed" / "ml_delivery_risk.csv"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

print("Loading leak-free ML dataset...")
df = pd.read_csv(ML_DATA_PATH)

# Separate target & features
TARGET = "Late_delivery_risk"
y = df[TARGET]
X = df.drop(columns=[TARGET])

# Keep high-signal categorical & numeric features (drop high-cardinality raw text/IDs for clean modeling)
drop_high_card = [
    "Customer City",
    "Customer State",
    "Order City",
    "Order State",
    "Order Country",
    "Product Name",
    "Product Card Id",
    "Product Category Id",
    "Order Item Cardprod Id",
    "Category Id",
    "Department Id",
    "Customer Zipcode",
]
X = X.drop(columns=[c for c in drop_high_card if c in X.columns])

# Identify numeric vs categorical columns
cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

print(f"Features used: {len(num_cols)} numeric, {len(cat_cols)} categorical")

# Stratified 80/20 train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ]
)

# Models to benchmark
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, max_depth=12, n_jobs=-1, random_state=42
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    ),
}

results = []
best_model_name = None
best_pr_auc = -1
best_pipeline = None

print("\nTraining & evaluating models (this takes ~1-2 minutes)...")
for name, model in models.items():
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred), 4),
        "Recall": round(recall_score(y_test, y_pred), 4),
        "F1": round(f1_score(y_test, y_pred), 4),
        "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),
        "PR-AUC": round(average_precision_score(y_test, y_prob), 4),
    }
    results.append(metrics)
    print(f"  Done: {name} -> F1: {metrics['F1']} | PR-AUC: {metrics['PR-AUC']}")

    if metrics["PR-AUC"] > best_pr_auc:
        best_pr_auc = metrics["PR-AUC"]
        best_model_name = name
        best_pipeline = pipe

# Save comparison table for your academic report
results_df = pd.DataFrame(results).sort_values(by="PR-AUC", ascending=False)
print("\n=== MODEL COMPARISON TABLE ===")
print(results_df.to_string(index=False))

results_path = BASE_DIR / "data" / "processed" / "model_comparison_results.csv"
results_df.to_csv(results_path, index=False)

# Save best model pipeline
model_path = MODELS_DIR / "best_risk_model.joblib"
joblib.dump(best_pipeline, model_path)

print(f"\nBest Model: {best_model_name} (PR-AUC: {best_pr_auc})")
print(f"Saved model to:   {model_path}")
print(f"Saved metrics to: {results_path}")