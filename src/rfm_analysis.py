
from pathlib import Path
import pandas as pd

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "data" / "processed" / "cleaned_retail.csv"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "rfm_data.csv"

print("Loading cleaned dataset...")

df = pd.read_csv(INPUT_PATH)

df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
df["CustomerID"] = df["CustomerID"].astype(int)

# Set reference date one day after the latest transaction
reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

print("\nCalculating RFM metrics...")

rfm = df.groupby("CustomerID").agg(
    Recency=("InvoiceDate", lambda x: (reference_date - x.max()).days),
    Frequency=("InvoiceNo", "nunique"),
    Monetary=("TotalAmount", "sum")
).reset_index()

# Round monetary values
rfm["Monetary"] = rfm["Monetary"].round(2)

# Save RFM dataset
rfm.to_csv(OUTPUT_PATH, index=False)

print("\n========== RFM ANALYSIS ==========")
print("Total customers:", len(rfm))
print("\nRFM Dataset Preview:")
print(rfm.head(10))

print("\nRFM Statistics:")
print(rfm[["Recency", "Frequency", "Monetary"]].describe())

print("\nMissing values:")
print(rfm.isnull().sum())

print("\nSaved RFM dataset to:", OUTPUT_PATH)
print("\nRFM ANALYSIS COMPLETED SUCCESSFULLY!")
