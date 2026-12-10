
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans

BASE_DIR = Path(__file__).resolve().parent.parent

RFM_PATH = BASE_DIR / "data" / "processed" / "rfm_data.csv"
SCALED_PATH = BASE_DIR / "data" / "processed" / "rfm_scaled.csv"
OUTPUT_PATH = BASE_DIR / "reports" / "cluster_comparison.csv"

# Load original and scaled RFM data
rfm = pd.read_csv(RFM_PATH)
scaled = pd.read_csv(SCALED_PATH)

features = ["Recency", "Frequency", "Monetary"]

results = []

for k in [2, 3, 4]:

    print(f"\n{'=' * 45}")
    print(f"ANALYZING K = {k}")
    print("=" * 45)

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(scaled[features])

    # Attach cluster labels to original RFM data
    clustered = rfm.copy()
    clustered["Cluster"] = labels

    # Calculate cluster profiles
    summary = clustered.groupby("Cluster").agg(
        Customers=("CustomerID", "count"),
        Avg_Recency=("Recency", "mean"),
        Avg_Frequency=("Frequency", "mean"),
        Avg_Monetary=("Monetary", "mean")
    ).round(2)

    summary["Customer_Percentage"] = (
        summary["Customers"] / len(clustered) * 100
    ).round(2)

    print("\nCluster Summary:")
    print(summary)

    summary = summary.reset_index()
    summary["K"] = k
    results.append(summary)

# Combine all comparisons
comparison = pd.concat(results, ignore_index=True)

comparison.to_csv(OUTPUT_PATH, index=False)

print("\n" + "=" * 45)
print("CLUSTER COMPARISON COMPLETED")
print("=" * 45)

print("\nComparison saved to:", OUTPUT_PATH)
