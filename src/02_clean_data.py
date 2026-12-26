import pandas as pd
from pathlib import Path

# Define paths
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data" / "raw" / "DataCoSupplyChainDataset.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

print("Loading raw dataset...")
df = pd.read_csv(RAW_PATH, encoding="latin1")
initial_rows, initial_cols = df.shape

# 1. Remove exact duplicate rows if any
df = df.drop_duplicates()

# 2. Parse date columns properly
df["order_date"] = pd.to_datetime(df["order date (DateOrders)"], errors="coerce")
df["shipping_date"] = pd.to_datetime(df["shipping date (DateOrders)"], errors="coerce")

# 3. Extract pre-shipment time features (safe for ML & forecasting)
df["order_year"] = df["order_date"].dt.year
df["order_month"] = df["order_date"].dt.month
df["order_quarter"] = df["order_date"].dt.quarter
df["order_dayofweek"] = df["order_date"].dt.dayofweek  # 0=Mon, 6=Sun
df["order_hour"] = df["order_date"].dt.hour
df["is_weekend"] = df["order_dayofweek"].isin([5, 6]).astype(int)

# 4. Drop unusable / PII / mostly-empty columns
drop_unusable = [
    "Customer Email",
    "Customer Password",
    "Product Description",
    "Product Image",
    "Order Zipcode",
]
df = df.drop(columns=[c for c in drop_unusable if c in df.columns])

# Fill the 3 missing Customer Lname and 8 missing Customer Zipcode values
if "Customer Lname" in df.columns:
    df["Customer Lname"] = df["Customer Lname"].fillna("Unknown")
if "Customer Zipcode" in df.columns:
    df["Customer Zipcode"] = df["Customer Zipcode"].fillna(0).astype(int)

# 5. Save full cleaned dataset (for SQL & Power BI)
clean_path = PROCESSED_DIR / "supply_chain_clean.csv"
df.to_csv(clean_path, index=False)

# 6. Build strictly leak-free ML dataset for Delivery Risk prediction
# Remove post-shipment columns that are NOT known at the time an order is placed
leakage_cols = [
    "Days for shipping (real)",
    "Delivery Status",
    "shipping date (DateOrders)",
    "shipping_date",
    "order date (DateOrders)",
    "order_date",
    "Order Id",
    "Order Customer Id",
    "Order Item Id",
    "Customer Id",
    "Customer Fname",
    "Customer Lname",
    "Customer Street",
]
ml_df = df.drop(columns=[c for c in leakage_cols if c in df.columns])

ml_path = PROCESSED_DIR / "ml_delivery_risk.csv"
ml_df.to_csv(ml_path, index=False)

# 7. Summary report
print("\n=== CLEANING COMPLETE ===")
print(f"Raw shape:          {initial_rows:,} rows x {initial_cols} columns")
print(f"Clean shape (BI):   {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"ML shape (No leak): {ml_df.shape[0]:,} rows x {ml_df.shape[1]} columns")
print(f"Remaining nulls (clean): {df.isnull().sum().sum()}")
print(f"Remaining nulls (ML):    {ml_df.isnull().sum().sum()}")
print(f"\nSaved to:\n  - {clean_path}\n  - {ml_path}")