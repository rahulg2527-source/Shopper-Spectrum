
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

    # --------------------------------------------------
    # 1. Chronological 80/20 split
    # --------------------------------------------------

    date_80 = df["InvoiceDate"].quantile(0.80)

    train_df = df[
        df["InvoiceDate"] <= date_80
    ].copy()

    test_df = df[
        df["InvoiceDate"] > date_80
    ].copy()

    print("Training cutoff:", date_80)
    print("Training rows:", len(train_df))
    print("Testing rows:", len(test_df))

    # --------------------------------------------------
    # 2. Build product-customer matrix
    # --------------------------------------------------

    product_ids = sorted(
        train_df["StockCode"].unique()
    )

    customer_ids = sorted(
        train_df["CustomerID"].unique()
    )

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
        shape=(
            len(product_ids),
            len(customer_ids)
        )
    )

    print("Product-customer matrix:", matrix.shape)

    # --------------------------------------------------
    # 3. Train collaborative filtering model
    # --------------------------------------------------

    print("\nTraining recommendation model...")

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

    print("Product similarities calculated.")

    # --------------------------------------------------
    # 4. Calculate popularity from training data only
    # --------------------------------------------------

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

    # Fixed weights selected on validation data
    SIMILARITY_WEIGHT = 0.10
    POPULARITY_WEIGHT = 0.90

    # --------------------------------------------------
    # 5. Evaluation variables
    # --------------------------------------------------

    methods = {
        "Hybrid": {"hits": 0, "precision": [], "recall": []},
        "Popularity": {"hits": 0, "precision": [], "recall": []},
        "Collaborative Filtering": {
            "hits": 0,
            "precision": [],
            "recall": []
        }
    }

    evaluated = 0

    test_customers = sorted(
        set(test_df["CustomerID"].unique())
    )

    print("\nEvaluating final test customers...")

    # --------------------------------------------------
    # 6. Generate and evaluate recommendations
    # --------------------------------------------------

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

        # ----------------------------------------------
        # Popularity recommendations
        # ----------------------------------------------

        popularity_recommendations = [
            product
            for product in product_ids
            if product not in purchased
        ]

        popularity_recommendations.sort(
            key=lambda product: popularity_score[product],
            reverse=True
        )

        popularity_recommendations = (
            popularity_recommendations[:5]
        )

        # ----------------------------------------------
        # Collaborative filtering recommendations
        # ----------------------------------------------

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

                similarity = max(
                    0,
                    1 - float(distance)
                )

                candidate_scores[recommended] = max(
                    candidate_scores[recommended],
                    similarity
                )

        collaborative_recommendations = sorted(
            candidate_scores,
            key=candidate_scores.get,
            reverse=True
        )[:5]

        # ----------------------------------------------
        # Hybrid recommendations
        # ----------------------------------------------

        hybrid_scores = {}

        for product, similarity in candidate_scores.items():

            pop_score = float(
                popularity_score.get(product, 0)
            )

            hybrid_scores[product] = (
                SIMILARITY_WEIGHT * similarity
                + POPULARITY_WEIGHT * pop_score
            )

        hybrid_recommendations = sorted(
            hybrid_scores,
            key=hybrid_scores.get,
            reverse=True
        )[:5]

        # ----------------------------------------------
        # Evaluate each method
        # ----------------------------------------------

        recommendations_by_method = {
            "Hybrid": hybrid_recommendations,
            "Popularity": popularity_recommendations,
            "Collaborative Filtering": collaborative_recommendations
        }

        for method_name, recommendations in (
            recommendations_by_method.items()
        ):

            relevant = (
                set(recommendations).intersection(actual)
            )

            methods[method_name]["precision"].append(
                len(relevant) / 5
            )

            methods[method_name]["recall"].append(
                len(relevant) / len(actual)
            )

            if relevant:
                methods[method_name]["hits"] += 1

        evaluated += 1

    # --------------------------------------------------
    # 7. Display final results
    # --------------------------------------------------

    print("\n========== FINAL TEST RESULTS ==========")

    if evaluated == 0:
        print("No eligible customers found.")
        return

    results = []

    for method_name, values in methods.items():

        results.append({
            "Model": method_name,
            "Hit Rate": values["hits"] / evaluated,
            "Precision@5": np.mean(values["precision"]),
            "Recall@5": np.mean(values["recall"])
        })

    results_df = pd.DataFrame(results)

    print("Customers evaluated:", evaluated)

    print(
        results_df.to_string(
            index=False,
            formatters={
                "Hit Rate": "{:.4f}".format,
                "Precision@5": "{:.4f}".format,
                "Recall@5": "{:.4f}".format
            }
        )
    )

    # --------------------------------------------------
    # 8. Save final comparison
    # --------------------------------------------------

    results_df.to_csv(
        "reports/final_recommendation_results.csv",
        index=False
    )

    print("\nFinal results saved to:")
    print("reports/final_recommendation_results.csv")

    print("\nSelected hybrid weights:")
    print("Similarity:", SIMILARITY_WEIGHT)
    print("Popularity:", POPULARITY_WEIGHT)


if __name__ == "__main__":
    main()
