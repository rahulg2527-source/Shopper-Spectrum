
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

    # Chronological 70/10/20 split
    date_70 = df["InvoiceDate"].quantile(0.70)
    date_80 = df["InvoiceDate"].quantile(0.80)

    train_df = df[df["InvoiceDate"] <= date_70].copy()

    validation_df = df[
        (df["InvoiceDate"] > date_70) &
        (df["InvoiceDate"] <= date_80)
    ].copy()

    print("Training cutoff:", date_70)
    print("Validation cutoff:", date_80)
    print("Training rows:", len(train_df))
    print("Validation rows:", len(validation_df))

    # Build product-customer matrix using training data only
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
        train_df.groupby(["StockCode", "CustomerID"])["Quantity"]
        .sum()
        .reset_index()
    )

    grouped["ProductIndex"] = grouped["StockCode"].map(
        product_to_index
    )

    grouped["CustomerIndex"] = grouped["CustomerID"].map(
        customer_to_index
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

    # Train nearest-neighbor model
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

    # Calculate popularity from training data only
    popularity = (
        train_df.groupby("StockCode")["Quantity"].sum()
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

    # Different hybrid weights
    weights = [0.90, 0.70, 0.50, 0.30, 0.10]

    results = []

    validation_customers = sorted(
        validation_df["CustomerID"].unique()
    )

    print("\nTesting hybrid weight combinations...")

    for similarity_weight in weights:

        popularity_weight = 1 - similarity_weight

        precisions = []
        recalls = []
        hits = 0
        evaluated = 0

        for customer_id in validation_customers:

            if customer_id not in customer_to_index:
                continue

            customer_train = train_df[
                train_df["CustomerID"] == customer_id
            ]

            customer_validation = validation_df[
                validation_df["CustomerID"] == customer_id
            ]

            purchased = set(
                customer_train["StockCode"].unique()
            )

            actual = (
                set(customer_validation["StockCode"].unique())
                - purchased
            )

            if not actual:
                continue

            candidate_scores = defaultdict(float)

            # Generate collaborative filtering candidates
            for product in purchased:

                product_index = product_to_index.get(product)

                if product_index is None:
                    continue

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

            # Calculate hybrid scores
            hybrid_scores = {}

            for product, similarity in candidate_scores.items():

                pop_score = float(
                    popularity_score.get(product, 0)
                )

                hybrid_scores[product] = (
                    similarity_weight * similarity
                    + popularity_weight * pop_score
                )

            recommendations = sorted(
                hybrid_scores,
                key=hybrid_scores.get,
                reverse=True
            )[:5]

            relevant = set(recommendations).intersection(actual)

            precisions.append(len(relevant) / 5)
            recalls.append(len(relevant) / len(actual))

            if relevant:
                hits += 1

            evaluated += 1

        if evaluated == 0:
            continue

        results.append({
            "Similarity Weight": similarity_weight,
            "Popularity Weight": popularity_weight,
            "Hit Rate": hits / evaluated,
            "Precision@5": np.mean(precisions),
            "Recall@5": np.mean(recalls)
        })

    # Display results
    results_df = pd.DataFrame(results)

    if results_df.empty:
        print("No eligible validation customers found.")
        return

    results_df = results_df.sort_values(
        ["Precision@5", "Hit Rate", "Recall@5"],
        ascending=False
    )

    print("\n========== HYBRID WEIGHT RESULTS ==========")
    print("Validation customers:", evaluated)

    print(
        results_df.to_string(
            index=False,
            formatters={
                "Similarity Weight": "{:.2f}".format,
                "Popularity Weight": "{:.2f}".format,
                "Hit Rate": "{:.4f}".format,
                "Precision@5": "{:.4f}".format,
                "Recall@5": "{:.4f}".format
            }
        )
    )

    # Save results
    results_df.to_csv(
        "reports/hybrid_weight_results.csv",
        index=False
    )

    best = results_df.iloc[0]

    print("\n========== BEST VALIDATION CONFIGURATION ==========")
    print("Similarity weight:", best["Similarity Weight"])
    print("Popularity weight:", best["Popularity Weight"])
    print("Precision@5:", round(best["Precision@5"], 4))

    print("\nResults saved to reports/hybrid_weight_results.csv")


if __name__ == "__main__":
    main()
