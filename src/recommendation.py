
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix, save_npz
from sklearn.neighbors import NearestNeighbors

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_retail.csv"
MODEL_DIR = BASE_DIR / "models"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

MODEL_DIR.mkdir(exist_ok=True)
PROCESSED_DIR.mkdir(exist_ok=True)

print("Loading cleaned transaction data...")

df = pd.read_csv(DATA_PATH)

# Aggregate purchased quantity for each customer-product pair
print("\nCreating customer-product matrix...")

purchase_data = df.groupby(
    ["CustomerID", "StockCode"]
)["Quantity"].sum().reset_index()

# Convert IDs into matrix positions
customer_ids = sorted(purchase_data["CustomerID"].unique())
product_ids = sorted(purchase_data["StockCode"].unique())

customer_map = {
    customer_id: index
    for index, customer_id in enumerate(customer_ids)
}

product_map = {
    product_id: index
    for index, product_id in enumerate(product_ids)
}

rows = purchase_data["StockCode"].map(product_map).to_numpy()
cols = purchase_data["CustomerID"].map(customer_map).to_numpy()
values = purchase_data["Quantity"].to_numpy(dtype=float)

# Product x Customer sparse matrix
purchase_matrix = csr_matrix(
    (values, (rows, cols)),
    shape=(len(product_ids), len(customer_ids))
)

print("Matrix shape:", purchase_matrix.shape)
print("Number of customers:", len(customer_ids))
print("Number of products:", len(product_ids))
print("Non-zero purchase entries:", purchase_matrix.nnz)

# Train item-based nearest-neighbor model
print("\nTraining item-based recommendation model...")

model = NearestNeighbors(
    metric="cosine",
    algorithm="brute",
    n_neighbors=6,
    n_jobs=-1
)

model.fit(purchase_matrix)

# Save matrix and model
save_npz(
    MODEL_DIR / "product_customer_matrix.npz",
    purchase_matrix
)

joblib.dump(model, MODEL_DIR / "recommendation_model.pkl")

joblib.dump(
    {
        "customer_ids": customer_ids,
        "product_ids": product_ids,
        "customer_map": customer_map,
        "product_map": product_map
    },
    MODEL_DIR / "recommendation_mappings.pkl"
)

# Save product descriptions
product_info = (
    df.groupby("StockCode")["Description"]
    .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else "Unknown")
    .reset_index()
)

product_info.to_csv(
    PROCESSED_DIR / "product_info.csv",
    index=False
)

print("\nRECOMMENDATION MODEL TRAINED SUCCESSFULLY!")
print("Saved recommendation model.")
print("Saved product-customer matrix.")
print("Saved customer and product mappings.")
print("Saved product descriptions.")
