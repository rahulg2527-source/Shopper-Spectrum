
import pandas as pd
import os

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_PATH = os.path.join(
    BASE_DIR, "data", "raw", "online_retail.csv"
)

PROCESSED_DIR = os.path.join(
    BASE_DIR, "data", "processed"
)

OUTPUT_PATH = os.path.join(
    PROCESSED_DIR, "cleaned_retail.csv"
)

# Create processed directory
os.makedirs(PROCESSED_DIR, exist_ok=True)


def load_data(path):
    """Load the original retail dataset."""
    print("\nLoading dataset...")

    df = pd.read_csv(path, encoding="latin1")

    print("Dataset loaded successfully!")
    return df


def clean_data(df):
    """Clean transaction data."""

    print("\nInitial dataset shape:", df.shape)

    # Remove duplicate records
    df = df.drop_duplicates()

    # Remove rows with missing CustomerID
    df = df.dropna(subset=["CustomerID"])

    # Remove cancelled invoices
    df = df[
        ~df["InvoiceNo"].astype(str).str.startswith("C")
    ]

    # Remove invalid quantities and prices
    df = df[
        (df["Quantity"] > 0) &
        (df["UnitPrice"] > 0)
    ]

    # Remove missing product descriptions
    df = df.dropna(subset=["Description"])

    # Convert data types
    df["CustomerID"] = df["CustomerID"].astype(int)

    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"], errors="coerce"
    )

    df = df.dropna(subset=["InvoiceDate"])

    # Create total transaction amount
    df["TotalAmount"] = (
        df["Quantity"] * df["UnitPrice"]
    )

    print("\nCleaning completed!")
    print("Final dataset shape:", df.shape)

    return df


def main():

    # Load original dataset
    df = load_data(RAW_PATH)

    # Clean dataset
    cleaned_df = clean_data(df)

    # Save processed dataset
    cleaned_df.to_csv(OUTPUT_PATH, index=False)

    print("\nCleaned dataset saved successfully!")
    print("Output:", OUTPUT_PATH)

    print("\nFinal Data Information:")
    print(cleaned_df.info())

    print("\nMissing Values:")
    print(cleaned_df.isnull().sum())

    print("\nFirst Five Records:")
    print(cleaned_df.head())


if __name__ == "__main__":
    main()
