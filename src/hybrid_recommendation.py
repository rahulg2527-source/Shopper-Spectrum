
import pandas as pd
import numpy as np
import joblib

from scipy.sparse import load_npz
from collections import defaultdict


# --------------------------------------------------
# Load trained recommendation components
# --------------------------------------------------

print("Loading recommendation components...")

model = joblib.load("models/recommendation_model.pkl")

product_customer_matrix = load_npz(
    "models/product_customer_matrix.npz"
)

mappings = joblib.load(
    "models/recommendation_mappings.pkl"
)

product_info = pd.read_csv(
    "data/processed/product_info.csv"
)

df = pd.read_csv(
    "data/processed/cleaned_retail.csv"
)

df["CustomerID"] = df["CustomerID"].astype(int)
df["StockCode"] = df["StockCode"].astype(str)

product_ids = mappings["product_ids"]
customer_ids = mappings["customer_ids"]

product_to_index = {
    product: index
    for index, product in enumerate(product_ids)
}

# --------------------------------------------------
# Calculate product popularity
# --------------------------------------------------

popularity = (
    df.groupby("StockCode")["Quantity"]
    .sum()
)

popularity = popularity.reindex(
    product_ids,
    fill_value=0
)

max_popularity = popularity.max()

if max_popularity > 0:
    popularity_score = popularity / max_popularity
else:
    popularity_score = popularity * 0

# --------------------------------------------------
# Hybrid recommendation function
# --------------------------------------------------

def recommend_hybrid(customer_id, top_n=5):

    customer_id = int(customer_id)

    if customer_id not in customer_ids:
        print("Customer not found:", customer_id)
        return pd.DataFrame()

    purchased_products = set(
        df.loc[
            df["CustomerID"] == customer_id,
            "StockCode"
        ].unique()
    )

    candidate_scores = defaultdict(float)

    customer_products = [
        product
        for product in purchased_products
        if product in product_to_index
    ]

    # Collaborative filtering score
    for product in customer_products:

        product_index = product_to_index[product]

        distances, indices = model.kneighbors(
            product_customer_matrix[product_index],
            n_neighbors=6
        )

        for distance, neighbor_index in zip(
            distances[0],
            indices[0]
        ):

            recommended_product = str(
                product_ids[neighbor_index]
            )

            if recommended_product in purchased_products:
                continue

            if recommended_product == product:
                continue

            similarity = max(0, 1 - float(distance))

            candidate_scores[recommended_product] = max(
                candidate_scores[recommended_product],
                similarity
            )

    if not candidate_scores:
        return pd.DataFrame(
            columns=[
                "StockCode",
                "Description",
                "Similarity",
                "Popularity",
                "HybridScore"
            ]
        )

    # Rank candidates using collaborative filtering
    # and popularity
    results = []

    for product, similarity in candidate_scores.items():

        popularity_value = float(
            popularity_score.get(product, 0)
        )

        hybrid_score = (
            0.70 * similarity
            + 0.30 * popularity_value
        )

        results.append({
            "StockCode": product,
            "Similarity": similarity,
            "Popularity": popularity_value,
            "HybridScore": hybrid_score
        })

    recommendations = pd.DataFrame(results)

    recommendations = recommendations.merge(
        product_info[
            ["StockCode", "Description"]
        ].drop_duplicates("StockCode"),
        on="StockCode",
        how="left"
    )

    recommendations = recommendations.sort_values(
        "HybridScore",
        ascending=False
    )

    return recommendations[
        [
            "StockCode",
            "Description",
            "Similarity",
            "Popularity",
            "HybridScore"
        ]
    ].head(top_n)


# --------------------------------------------------
# Test the hybrid recommendation system
# --------------------------------------------------

if __name__ == "__main__":

    test_customer_id = 12347

    print("\n========== HYBRID RECOMMENDATIONS ==========")

    recommendations = recommend_hybrid(
        customer_id=test_customer_id,
        top_n=5
    )

    if recommendations.empty:
        print("No recommendations available.")
    else:
        print(
            recommendations.to_string(index=False)
        )

    print("\nHybrid recommendation test completed.")
