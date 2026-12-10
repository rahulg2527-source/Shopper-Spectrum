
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

    # Chronological 80/20 split
    split_date = df["InvoiceDate"].quantile(0.80)

    train_df = df[df["InvoiceDate"] <= split_date].copy()
    test_df = df[df["InvoiceDate"] > split_date].copy()

    print("Training cutoff:", split_date)

    # Build training matrix
    product_ids = sorted(train_df["StockCode"].unique())
    customer_ids = sorted(train_df["CustomerID"].unique())

    product_to_index = {
        p: i for i, p in enumerate(product_ids)
    }

    customer_to_index = {
        c: i for i, c in enumerate(customer_ids)
    }

    grouped = (
        train_df.groupby(["StockCode", "CustomerID"])["Quantity"]
        .sum()
        .reset_index()
    )

    grouped["ProductIndex"] = grouped["StockCode"].map(product_to_index)
    grouped["CustomerIndex"] = grouped["CustomerID"].map(customer_to_index)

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

    # Train model once
    print("Training nearest-neighbor model...")

    n_neighbors = min(6, len(product_ids))

    model = NearestNeighbors(
        metric="cosine",
        algorithm="brute",
        n_neighbors=n_neighbors,
        n_jobs=1
    )

    model.fit(matrix)

    # Calculate nearest neighbors ONCE for all products
    print("Calculating product similarities once...")

    distances, indices = model.kneighbors(
        matrix,
        n_neighbors=n_neighbors
    )

    print("Product similarities calculated.")

    # Prepare evaluation
    test_customers = set(test_df["CustomerID"].unique())

    precisions = []
    recalls = []

    hits = 0
    evaluated = 0

    print("Evaluating customers...")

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

        candidate_scores = defaultdict(float)

        # Reuse precomputed similarities
        for product in purchased:

            product_index = product_to_index[product]

            for distance, neighbor_index in zip(
                distances[product_index],
                indices[product_index]
            ):

                recommended = product_ids[neighbor_index]

                if recommended in purchased:
                    continue

                if recommended == product:
                    continue

                similarity = 1 - distance

                candidate_scores[recommended] = max(
                    candidate_scores[recommended],
                    similarity
                )

        recommendations = sorted(
            candidate_scores,
            key=candidate_scores.get,
            reverse=True
        )[:5]

        relevant = set(recommendations).intersection(actual)

        precisions.append(len(relevant) / 5)
        recalls.append(len(relevant) / len(actual))

        if relevant:
            hits += 1

        evaluated += 1

    # Results
    print("\n========== EVALUATION RESULTS ==========")

    if evaluated == 0:
        print("No eligible customers found.")
        return

    print("Customers evaluated:", evaluated)
    print("Customers with hits:", hits)
    print("Hit Rate:", round(hits / evaluated, 4))
    print("Precision@5:", round(np.mean(precisions), 4))
    print("Recall@5:", round(np.mean(recalls), 4))

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
