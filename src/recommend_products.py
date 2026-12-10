
from pathlib import Path

import joblib
import pandas as pd

from scipy.sparse import load_npz

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Load saved components
print("Loading recommendation components...")

model = joblib.load(MODEL_DIR / "recommendation_model.pkl")
matrix = load_npz(MODEL_DIR / "product_customer_matrix.npz")

mappings = joblib.load(MODEL_DIR / "recommendation_mappings.pkl")

customer_map = mappings["customer_map"]
product_ids = mappings["product_ids"]

product_info = pd.read_csv(PROCESSED_DIR / "product_info.csv")

product_info["StockCode"] = product_info["StockCode"].astype(str)

product_names = dict(
    zip(product_info["StockCode"], product_info["Description"])
)


def recommend_products(customer_id, top_n=5):

    # Check customer
    if customer_id not in customer_map:
        return pd.DataFrame(
            columns=["StockCode", "Description", "Similarity"]
        )

    customer_index = customer_map[customer_id]

    # Find products already purchased
    purchased_indices = set(
        matrix[:, customer_index].nonzero()[0]
    )

    if not purchased_indices:
        return pd.DataFrame(
            columns=["StockCode", "Description", "Similarity"]
        )

    recommendations = {}

    # Find similar products for each purchased product
    for product_index in purchased_indices:

        product_vector = matrix[product_index]

        distances, indices = model.kneighbors(
            product_vector,
            n_neighbors=6
        )

        for distance, similar_index in zip(
            distances[0],
            indices[0]
        ):

            # Exclude the original product
            if similar_index == product_index:
                continue

            # Exclude products already purchased
            if similar_index in purchased_indices:
                continue

            similarity = 1 - distance

            if similar_index not in recommendations:
                recommendations[similar_index] = similarity
            else:
                recommendations[similar_index] = max(
                    recommendations[similar_index],
                    similarity
                )

    # Rank by similarity
    ranked = sorted(
        recommendations.items(),
        key=lambda x: x[1],
        reverse=True
    )[:top_n]

    results = []

    for product_index, similarity in ranked:

        stock_code = str(product_ids[product_index])

        results.append({
            "StockCode": stock_code,
            "Description": product_names.get(
                stock_code,
                "Unknown Product"
            ),
            "Similarity": round(float(similarity), 4)
        })

    return pd.DataFrame(results)


if __name__ == "__main__":

    # Test using an existing customer
    test_customer = 12347

    print(f"\nRecommendations for Customer {test_customer}:")

    recommendations = recommend_products(test_customer)

    if recommendations.empty:
        print("No recommendations available.")
    else:
        print(recommendations.to_string(index=False))

    print("\nRecommendation testing completed.")
