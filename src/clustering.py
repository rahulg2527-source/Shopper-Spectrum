
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "data" / "processed" / "rfm_data.csv"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "rfm_scaled.csv"
SCALER_PATH = BASE_DIR / "models" / "rfm_scaler.pkl"

REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

print("Loading RFM dataset...")

rfm = pd.read_csv(INPUT_PATH)

features = ["Recency", "Frequency", "Monetary"]

# Check for invalid or non-positive values
if (rfm[features] < 0).any().any():
    raise ValueError("Negative RFM values found.")

# Reduce right-skewness
rfm_log = rfm[features].apply(np.log1p)

print("\nApplying log transformation...")
print(rfm_log.describe())

# Standardize features
scaler = StandardScaler()
scaled_features = scaler.fit_transform(rfm_log)

scaled_df = pd.DataFrame(
    scaled_features,
    columns=features
)

# Preserve CustomerID
scaled_df.insert(0, "CustomerID", rfm["CustomerID"])

scaled_df.to_csv(OUTPUT_PATH, index=False)
joblib.dump(scaler, SCALER_PATH)

print("\nScaling completed.")
print("\nScaled data preview:")
print(scaled_df.head())

# Evaluate different cluster counts
inertia = []
silhouette_scores = []
k_values = range(2, 11)

print("\nEvaluating cluster counts...")

for k in k_values:
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(scaled_features)

    inertia.append(model.inertia_)
    score = silhouette_score(scaled_features, labels)
    silhouette_scores.append(score)

    print(f"K={k} | Inertia={model.inertia_:.2f} | Silhouette={score:.4f}")

# Elbow plot
plt.figure(figsize=(8, 5))
plt.plot(list(k_values), inertia, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.xticks(list(k_values))
plt.grid(True)
plt.tight_layout()
plt.savefig(REPORTS_DIR / "elbow_method.png")
plt.close()

# Silhouette plot
plt.figure(figsize=(8, 5))
plt.plot(list(k_values), silhouette_scores, marker="o")
plt.title("Silhouette Score Analysis")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.xticks(list(k_values))
plt.grid(True)
plt.tight_layout()
plt.savefig(REPORTS_DIR / "silhouette_scores.png")
plt.close()

print("\nCLUSTER EVALUATION COMPLETED!")
print("Scaled data saved to:", OUTPUT_PATH)
print("Scaler saved to:", SCALER_PATH)
print("Charts saved in:", REPORTS_DIR)
