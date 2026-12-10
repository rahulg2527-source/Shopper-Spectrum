
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# -----------------------------------
# 1. Project paths
# -----------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "processed", "cleaned_retail.csv"
)

REPORT_DIR = os.path.join(BASE_DIR, "reports")

os.makedirs(REPORT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")


# -----------------------------------
# 2. Load dataset
# -----------------------------------

def load_data():

    print("Loading cleaned dataset...")

    df = pd.read_csv(DATA_PATH)

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    print("Dataset loaded successfully!")

    return df


# -----------------------------------
# 3. Basic business statistics
# -----------------------------------

def basic_analysis(df):

    print("\n========== BUSINESS OVERVIEW ==========")

    print("Total Transactions:", df["InvoiceNo"].nunique())

    print("Total Customers:", df["CustomerID"].nunique())

    print("Total Products:", df["StockCode"].nunique())

    print("Total Revenue:", round(df["TotalAmount"].sum(), 2))

    print("Total Quantity Sold:", df["Quantity"].sum())

    print(
        "Average Order Value:",
        round(
            df.groupby("InvoiceNo")["TotalAmount"].sum().mean(),
            2
        )
    )

    print(
        "Date Range:",
        df["InvoiceDate"].min(),
        "to",
        df["InvoiceDate"].max()
    )


# -----------------------------------
# 4. Monthly Sales Analysis
# -----------------------------------

def monthly_sales(df):

    df["YearMonth"] = df["InvoiceDate"].dt.to_period("M").astype(str)

    monthly_revenue = (
        df.groupby("YearMonth")["TotalAmount"]
        .sum()
        .reset_index()
    )

    plt.figure(figsize=(12, 6))

    sns.lineplot(
        data=monthly_revenue,
        x="YearMonth",
        y="TotalAmount",
        marker="o"
    )

    plt.title("Monthly Revenue Trend")
    plt.xlabel("Month")
    plt.ylabel("Revenue")
    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(
        os.path.join(REPORT_DIR, "monthly_sales.png")
    )

    plt.close()

    print("\nMonthly sales analysis completed.")


# -----------------------------------
# 5. Top 10 Countries by Revenue
# -----------------------------------

def country_analysis(df):

    country_sales = (
        df.groupby("Country")["TotalAmount"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )

    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=country_sales,
        x="TotalAmount",
        y="Country"
    )

    plt.title("Top 10 Countries by Revenue")
    plt.xlabel("Revenue")
    plt.ylabel("Country")

    plt.tight_layout()

    plt.savefig(
        os.path.join(REPORT_DIR, "country_revenue.png")
    )

    plt.close()

    print("\nTop countries by revenue:")

    print(country_sales)


# -----------------------------------
# 6. Top 10 Products
# -----------------------------------

def product_analysis(df):

    products = (
        df.groupby("Description")["Quantity"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )

    plt.figure(figsize=(12, 7))

    sns.barplot(
        data=products,
        x="Quantity",
        y="Description"
    )

    plt.title("Top 10 Best Selling Products")
    plt.xlabel("Quantity Sold")
    plt.ylabel("Product")

    plt.tight_layout()

    plt.savefig(
        os.path.join(REPORT_DIR, "top_products.png")
    )

    plt.close()

    print("\nTop 10 products:")

    print(products)


# -----------------------------------
# 7. Customer Spending Analysis
# -----------------------------------

def customer_analysis(df):

    customers = (
        df.groupby("CustomerID")["TotalAmount"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )

    customers["CustomerID"] = (
        customers["CustomerID"].astype(str)
    )

    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=customers,
        x="CustomerID",
        y="TotalAmount"
    )

    plt.title("Top 10 Customers by Spending")
    plt.xlabel("Customer ID")
    plt.ylabel("Total Spending")

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(
        os.path.join(REPORT_DIR, "top_customers.png")
    )

    plt.close()

    print("\nTop 10 customers:")

    print(customers)


# -----------------------------------
# 8. Run complete EDA
# -----------------------------------

def main():

    df = load_data()

    basic_analysis(df)

    monthly_sales(df)

    country_analysis(df)

    product_analysis(df)

    customer_analysis(df)

    print("\n===================================")
    print("EDA COMPLETED SUCCESSFULLY!")
    print("Visualizations saved in reports/")
    print("===================================")


if __name__ == "__main__":
    main()
