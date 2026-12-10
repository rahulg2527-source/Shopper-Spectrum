
from pathlib import Path
import pandas as pd

from recommend_products import recommend_products

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_retail.csv"

df = pd.read_csv(DATA_PATH)

customer_id = 12347

# Products already purchased
purchased = set(
    df.loc[
        df["CustomerID"] == customer_id,
        "StockCode"
    ].astype(str)
)

# Generate recommendations
recommendations = recommend_products(customer_id, top_n=5)

recommended = set(recommendations["StockCode"])

print("\n========== RECOMMENDATION VALIDATION ==========")

print("Customer ID:", customer_id)
print("Products previously purchased:", len(purchased))
print("Recommendations generated:", len(recommendations))

# Check duplicate recommendations
print(
    "Duplicate recommendations:",
    recommendations["StockCode"].duplicated().sum()
)

# Check previously purchased products
overlap = purchased.intersection(recommended)

print("Previously purchased products recommended:", len(overlap))

# Similarity validation
if not recommendations.empty:
    print(
        "Minimum similarity:",
        recommendations["Similarity"].min()
    )
    print(
        "Maximum similarity:",
        recommendations["Similarity"].max()
    )

assert len(recommendations) <= 5
assert len(recommended) == len(recommendations)
assert len(overlap) == 0

print("\nAll recommendation validation checks passed!")
