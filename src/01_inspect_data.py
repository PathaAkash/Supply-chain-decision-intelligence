import pandas as pd
from pathlib import Path

# Define paths
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data" / "raw" / "DataCoSupplyChainDataset.csv"
DESC_PATH = BASE_DIR / "data" / "raw" / "DescriptionDataCoSupplyChain.csv"

# 1. Load datasets (latin1 prevents UnicodeDecodeError on special city/customer names)
print("Loading DataCo Supply Chain dataset...")
df = pd.read_csv(RAW_PATH, encoding="latin1")
desc = pd.read_csv(DESC_PATH, encoding="latin1")

# 2. Basic sanity checks
print("\n=== DATASET OVERVIEW ===")
print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"Duplicate rows: {df.duplicated().sum()}")

# 3. Missing values summary
print("\n=== COLUMNS WITH MISSING VALUES ===")
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
if len(missing) == 0:
    print("No missing values found.")
else:
    for col, count in missing.items():
        print(f"  {col}: {count:,} ({count / len(df) * 100:.2f}%)")

# 4. Target variable distribution (Late_delivery_risk)
print("\n=== TARGET: Late_delivery_risk ===")
target_counts = df["Late_delivery_risk"].value_counts(normalize=True) * 100
for val, pct in target_counts.items():
    label = "Late" if val == 1 else "On Time"
    print(f"  {val} ({label}): {pct:.2f}%")

# 5. Date range check
order_dates = pd.to_datetime(df["order date (DateOrders)"], errors="coerce")
print("\n=== DATE RANGE ===")
print(f"Order dates: {order_dates.min()} to {order_dates.max()}")

# 6. Check key columns for forecasting, risk & profitability
must_have = [
    "Days for shipping (real)",
    "Days for shipment (scheduled)",
    "Delivery Status",
    "Late_delivery_risk",
    "Order Item Quantity",
    "Sales",
    "Order Profit Per Order",
    "Shipping Mode",
]
print("\n=== MUST-HAVE COLUMNS CHECK ===")
for col in must_have:
    status = "OK" if col in df.columns else "MISSING"
    print(f"  [{status}] {col}")

# 7. Flag post-shipment data leakage columns (MUST drop for Delivery Risk ML)
leakage_cols = [
    "Days for shipping (real)",
    "Delivery Status",
    "shipping date (DateOrders)",
]
print("\n=== DATA LEAKAGE WARNING (Drop before Delivery Risk ML) ===")
for col in leakage_cols:
    if col in df.columns:
        print(f"  - {col}")

print("\nDone! Inspection complete.")