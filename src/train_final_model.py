
from pathlib import Path

import joblib
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

BASE_DIR = Path(__file__).resolve().parent.parent

RFM_PATH = BASE_DIR / "data" / "processed" / "rfm_data.csv"
SCALED_PATH = BASE_DIR / "data" / "processed" / "rfm_scaled.csv"

MODEL_PATH = BASE_DIR / "models" / "kmeans_model.pkl"
CUSTOMER_OUTPUT = BASE_DIR / "data" / "processed" / "customer_segments.csv"
PROFILE_OUTPUT = BASE_DIR / "reports" / "final_cluster_profiles.csv"

FEATURES = ["Recency", "Frequency", "Monetary"]

# Load datasets
print("Loading RFM datasets...")

rfm = pd.read_csv(RFM_PATH)
scaled = pd.read_csv(SCALED_PATH)

X = scaled[FEATURES]

# Train final model
print("\nTraining final K-Means model with K=3...")

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

labels = kmeans.fit_predict(X)

# Evaluate model
score = silhouette_score(X, labels)

print(f"Silhouette Score: {score:.4f}")

# Assign cluster labels
clustered = rfm.copy()
clustered["Cluster"] = labels

# Give clusters business-friendly names
segment_names = {
    0: "High-Value Active Customers",
    1: "At-Risk Low-Value Customers",
    2: "Regular Potential Customers"
}

clustered["Segment"] = clustered["Cluster"].map(segment_names)

# Save customer-level segmentation
clustered.to_csv(CUSTOMER_OUTPUT, index=False)

# Create cluster profiles
profiles = clustered.groupby(
    ["Cluster", "Segment"]
).agg(
    Customers=("CustomerID", "count"),
    Avg_Recency=("Recency", "mean"),
    Avg_Frequency=("Frequency", "mean"),
    Avg_Monetary=("Monetary", "mean"),
    Total_Revenue=("Monetary", "sum")
).round(2)

profiles["Customer_Percentage"] = (
    profiles["Customers"] / len(clustered) * 100
).round(2)

profiles = profiles.reset_index()

profiles.to_csv(PROFILE_OUTPUT, index=False)

# Save trained model
joblib.dump(kmeans, MODEL_PATH)

print("\n========== FINAL CLUSTER PROFILES ==========")
print(profiles.to_string(index=False))

print("\n========== MODEL SUMMARY ==========")
print("Total customers:", len(clustered))
print("Number of clusters:", kmeans.n_clusters)
print(f"Silhouette Score: {score:.4f}")

print("\nSaved model:", MODEL_PATH)
print("Saved customer segments:", CUSTOMER_OUTPUT)
print("Saved cluster profiles:", PROFILE_OUTPUT)

print("\nFINAL K-MEANS MODEL TRAINED SUCCESSFULLY!")
