
import pandas as pd
import numpy as np

from collections import defaultdict
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


def main():

    print("Loading transaction data...")

    df = pd.read_csv(
        "data/processed/cleaned_retail.csv"
    )

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["CustomerID"] = df["CustomerID"].astype(int)
    df["StockCode"] = df["StockCode"].astype(str)

    # Same chronological 80/20 split
    split_date = df["InvoiceDate"].quantile(0.80)

    train_df = df[df["InvoiceDate"] <= split_date].copy()
    test_df = df[df["InvoiceDate"] > split_date].copy()

    print("Training cutoff:", split_date)
    print("Training transactions:", len(train_df))
    print("Testing transactions:", len(test_df))

    # Build product-customer matrix
    product_ids = sorted(train_df["StockCode"].unique())
    customer_ids = sorted(train_df["CustomerID"].unique())

    product_to_index = {
        product: index
        for index, product in enumerate(product_ids)
    }

    customer_to_index = {
        customer: index
        for index, customer in enumerate(customer_ids)
    }

    grouped = (
        train_df.groupby(
            ["StockCode", "CustomerID"]
        )["Quantity"]
        .sum()
        .reset_index()
    )

    grouped["ProductIndex"] = (
        grouped["StockCode"].map(product_to_index)
    )

    grouped["CustomerIndex"] = (
        grouped["CustomerID"].map(customer_to_index)
    )

    matrix = csr_matrix(
        (
            grouped["Quantity"].values,
            (
                grouped["ProductIndex"].values,
                grouped["CustomerIndex"].values
            )
        ),
        shape=(len(product_ids), len(customer_ids))
    )

    print("Matrix shape:", matrix.shape)

    # Train nearest-neighbor model once
    print("\nTraining collaborative filtering model...")

    n_neighbors = min(6, len(product_ids))

    model = NearestNeighbors(
        metric="cosine",
        algorithm="brute",
        n_neighbors=n_neighbors,
        n_jobs=1
    )

    model.fit(matrix)

    # Precompute product similarities
    print("Calculating product similarities...")

    distances, indices = model.kneighbors(
        matrix,
        n_neighbors=n_neighbors
    )

    print("Similarities calculated.")

    # Calculate popularity using TRAINING DATA ONLY
    popularity = (
        train_df.groupby("StockCode")["Quantity"]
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

    # Evaluation
    precisions = []
    recalls = []

    popularity_precisions = []
    popularity_recalls = []

    collaborative_precisions = []
    collaborative_recalls = []

    hybrid_hits = 0
    popularity_hits = 0
    collaborative_hits = 0

    evaluated = 0

    test_customers = sorted(
        set(test_df["CustomerID"].unique())
    )

    print("\nEvaluating all three recommendation methods...")

    for customer_id in test_customers:

        if customer_id not in customer_to_index:
            continue

        customer_train = train_df[
            train_df["CustomerID"] == customer_id
        ]

        customer_test = test_df[
            test_df["CustomerID"] == customer_id
        ]

        purchased = set(
            customer_train["StockCode"].unique()
        )

        actual = (
            set(customer_test["StockCode"].unique())
            - purchased
        )

        if not actual:
            continue

        # ------------------------------------------
        # Popularity recommendations
        # ------------------------------------------

        popularity_recommendations = [
            product
            for product in product_ids
            if product not in purchased
        ]

        popularity_recommendations.sort(
            key=lambda p: popularity_score[p],
            reverse=True
        )

        popularity_recommendations = (
            popularity_recommendations[:5]
        )

        # ------------------------------------------
        # Collaborative filtering recommendations
        # ------------------------------------------

        candidate_scores = defaultdict(float)

        for product in purchased:

            product_index = product_to_index[product]

            for distance, neighbor_index in zip(
                distances[product_index],
                indices[product_index]
            ):

                recommended = product_ids[neighbor_index]

                if recommended in purchased:
                    continue

                similarity = max(0, 1 - float(distance))

                candidate_scores[recommended] = max(
                    candidate_scores[recommended],
                    similarity
                )

        collaborative_recommendations = sorted(
            candidate_scores,
            key=candidate_scores.get,
            reverse=True
        )[:5]

        # ------------------------------------------
        # Hybrid recommendations
        # ------------------------------------------

        hybrid_scores = {}

        for product, similarity in candidate_scores.items():

            pop_score = float(
                popularity_score.get(product, 0)
            )

            hybrid_scores[product] = (
                0.70 * similarity
                + 0.30 * pop_score
            )

        hybrid_recommendations = sorted(
            hybrid_scores,
            key=hybrid_scores.get,
            reverse=True
        )[:5]

        # ------------------------------------------
        # Evaluate all three approaches
        # ------------------------------------------

        methods = [
            (
                hybrid_recommendations,
                precisions,
                recalls,
                "hybrid"
            ),
            (
                popularity_recommendations,
                popularity_precisions,
                popularity_recalls,
                "popularity"
            ),
            (
                collaborative_recommendations,
                collaborative_precisions,
                collaborative_recalls,
                "collaborative"
            )
        ]

        for recommendations, precision_list, recall_list, name in methods:

            relevant = (
                set(recommendations).intersection(actual)
            )

            precision_list.append(
                len(relevant) / 5
            )

            recall_list.append(
                len(relevant) / len(actual)
            )

            if relevant:
                if name == "hybrid":
                    hybrid_hits += 1
                elif name == "popularity":
                    popularity_hits += 1
                else:
                    collaborative_hits += 1

        evaluated += 1

    # Final results
    print("\n========== MODEL COMPARISON ==========")

    if evaluated == 0:
        print("No eligible customers found.")
        return

    results = pd.DataFrame([
        {
            "Model": "Hybrid",
            "Hit Rate": hybrid_hits / evaluated,
            "Precision@5": np.mean(precisions),
            "Recall@5": np.mean(recalls)
        },
        {
            "Model": "Popularity",
            "Hit Rate": popularity_hits / evaluated,
            "Precision@5": np.mean(popularity_precisions),
            "Recall@5": np.mean(popularity_recalls)
        },
        {
            "Model": "Collaborative Filtering",
            "Hit Rate": collaborative_hits / evaluated,
            "Precision@5": np.mean(collaborative_precisions),
            "Recall@5": np.mean(collaborative_recalls)
        }
    ])

    print("Customers evaluated:", evaluated)

    print(
        results.to_string(
            index=False,
            formatters={
                "Hit Rate": "{:.4f}".format,
                "Precision@5": "{:.4f}".format,
                "Recall@5": "{:.4f}".format
            }
        )
    )

    # Save comparison
    results.to_csv(
        "reports/recommendation_model_comparison.csv",
        index=False
    )

    print("\nComparison saved to:")
    print("reports/recommendation_model_comparison.csv")


if __name__ == "__main__":
    main()
