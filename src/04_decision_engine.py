import pandas as pd
import numpy as np
from pathlib import Path
import joblib

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_PATH = BASE_DIR / "data" / "processed" / "supply_chain_clean.csv"
ML_PATH = BASE_DIR / "data" / "processed" / "ml_delivery_risk.csv"
MODEL_PATH = BASE_DIR / "models" / "best_risk_model.joblib"
OUT_DIR = BASE_DIR / "data" / "processed"

print("Loading cleaned data and best trained model...")
df_clean = pd.read_csv(CLEAN_PATH)
df_ml = pd.read_csv(ML_PATH)
model_pipeline = joblib.load(MODEL_PATH)

# ---------------------------------------------------------
# 1. RISK-PROFIT DECISION MATRIX (Prescriptive Order Actions)
# ---------------------------------------------------------
TARGET = "Late_delivery_risk"
X = df_ml.drop(columns=[TARGET])

drop_high_card = [
    "Customer City", "Customer State", "Order City", "Order State",
    "Order Country", "Product Name", "Product Card Id", "Product Category Id",
    "Order Item Cardprod Id", "Category Id", "Department Id", "Customer Zipcode",
]
X = X.drop(columns=[c for c in drop_high_card if c in X.columns])

print("Scoring all orders for late delivery probability...")
df_clean["predicted_delay_prob"] = model_pipeline.predict_proba(X)[:, 1].round(4)

# Define Risk & Profit thresholds
risk_threshold = 0.50
profit_threshold = df_clean["Order Profit Per Order"].median()

def assign_action(row):
    high_risk = row["predicted_delay_prob"] >= risk_threshold
    high_profit = row["Order Profit Per Order"] >= profit_threshold
    if high_risk and high_profit:
        return "Expedite / Prioritize"
    elif high_risk and not high_profit:
        return "Re-route / Consolidate"
    elif not high_risk and high_profit:
        return "Standard Fast-Track"
    else:
        return "Automate Standard"

df_clean["recommended_action"] = df_clean.apply(assign_action, axis=1)

# Save enriched dataset for Power BI & Streamlit
decision_path = OUT_DIR / "order_decisions.csv"
df_clean.to_csv(decision_path, index=False)

print("\n=== RISK-PROFIT DECISION MATRIX SUMMARY ===")
print(df_clean["recommended_action"].value_counts().to_string())

# ---------------------------------------------------------
# 2. INVENTORY OPTIMIZATION (EOQ, Safety Stock, ROP)
# ---------------------------------------------------------
print("\nCalculating inventory optimization metrics by Category...")
df_clean["order_date"] = pd.to_datetime(df_clean["order_date"])
total_days = (df_clean["order_date"].max() - df_clean["order_date"].min()).days

# Daily demand per category
daily_demand = (
    df_clean.groupby(["Category Name", df_clean["order_date"].dt.date])["Order Item Quantity"]
    .sum()
    .reset_index()
)

cat_stats = daily_demand.groupby("Category Name")["Order Item Quantity"].agg(
    avg_daily_demand="mean",
    std_daily_demand="std",
    total_qty="sum",
).reset_index()

# Lead time stats (actual shipping days)
lead_stats = df_clean.groupby("Category Name")["Days for shipping (real)"].agg(
    avg_lead_time="mean",
    std_lead_time="std",
).reset_index()

# Avg unit price for holding cost estimate (20% annual holding rate)
price_stats = df_clean.groupby("Category Name")["Order Item Product Price"].mean().reset_index()
price_stats.rename(columns={"Order Item Product Price": "avg_unit_price"}, inplace=True)

inv = cat_stats.merge(lead_stats, on="Category Name").merge(price_stats, on="Category Name")

# Parameters
z_score = 1.645          # 95% target service level
ordering_cost = 50.0     # assumed fixed cost per replenishment order ($)
holding_rate = 0.20      # 20% of unit price per year

inv["annual_demand"] = (inv["avg_daily_demand"] * 365).round(1)
inv["holding_cost_per_unit"] = (inv["avg_unit_price"] * holding_rate).round(2)

# Safety Stock = Z * sqrt(L * sigma_d^2 + d^2 * sigma_L^2)
inv["safety_stock"] = np.ceil(
    z_score * np.sqrt(
        inv["avg_lead_time"] * (inv["std_daily_demand"].fillna(0) ** 2)
        + (inv["avg_daily_demand"] ** 2) * (inv["std_lead_time"].fillna(0) ** 2)
    )
).astype(int)

# Reorder Point (ROP) = (avg_daily_demand * avg_lead_time) + safety_stock
inv["reorder_point"] = np.ceil(
    (inv["avg_daily_demand"] * inv["avg_lead_time"]) + inv["safety_stock"]
).astype(int)

# Economic Order Quantity (EOQ) = sqrt((2 * D * S) / H)
inv["eoq"] = np.ceil(
    np.sqrt((2 * inv["annual_demand"] * ordering_cost) / inv["holding_cost_per_unit"].clip(lower=0.01))
).astype(int)

inv = inv.sort_values(by="annual_demand", ascending=False)
inv_path = OUT_DIR / "inventory_optimization.csv"
inv.to_csv(inv_path, index=False)

print("\n=== TOP 5 CATEGORIES: INVENTORY RECOMMENDATIONS ===")
print(
    inv[["Category Name", "annual_demand", "safety_stock", "reorder_point", "eoq"]]
    .head(5)
    .to_string(index=False)
)
print(f"\nSaved:\n  - {decision_path}\n  - {inv_path}")