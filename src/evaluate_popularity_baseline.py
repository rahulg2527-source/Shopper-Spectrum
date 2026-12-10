
import pandas as pd
import numpy as np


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

    # Calculate product popularity using training data only
    popularity = (
        train_df.groupby("StockCode")["Quantity"]
        .sum()
        .sort_values(ascending=False)
    )

    popular_products = popularity.index.tolist()

    print("Popular products identified:", len(popular_products))

    precisions = []
    recalls = []

    hits = 0
    evaluated = 0

    print("\nEvaluating popularity-based recommendations...")

    test_customers = test_df["CustomerID"].unique()

    for customer_id in test_customers:

        customer_train = train_df[
            train_df["CustomerID"] == customer_id
        ]

        customer_test = test_df[
            test_df["CustomerID"] == customer_id
        ]

        # Customer must exist in training data
        if customer_train.empty:
            continue

        # Products already purchased
        purchased = set(
            customer_train["StockCode"].unique()
        )

        # New products purchased during testing
        actual = (
            set(customer_test["StockCode"].unique())
            - purchased
        )

        if not actual:
            continue

        # Recommend five globally popular products
        recommendations = []

        for product in popular_products:

            if product not in purchased:
                recommendations.append(product)

            if len(recommendations) == 5:
                break

        relevant = set(recommendations).intersection(actual)

        precision = len(relevant) / 5
        recall = len(relevant) / len(actual)

        precisions.append(precision)
        recalls.append(recall)

        if relevant:
            hits += 1

        evaluated += 1

    # Display results
    print("\n========== POPULARITY BASELINE RESULTS ==========")

    if evaluated == 0:
        print("No eligible customers found.")
        return

    print("Customers evaluated:", evaluated)
    print("Customers with hits:", hits)
    print("Hit Rate:", round(hits / evaluated, 4))
    print("Precision@5:", round(np.mean(precisions), 4))
    print("Recall@5:", round(np.mean(recalls), 4))

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
