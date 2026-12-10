
from pathlib import Path
from collections import defaultdict

import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

from scipy.sparse import load_npz


# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports"

SIMILARITY_WEIGHT = 0.10
POPULARITY_WEIGHT = 0.90

st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f4f6fb;
}

.block-container {
    max-width: 1500px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background: #111827;
}

[data-testid="stSidebar"] * {
    color: #f8fafc;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e5e7eb;
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
}

[data-testid="stMetricLabel"] {
    color: #64748b !important;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: #1d4ed8 !important;
    font-weight: 800;
}

h1, h2, h3 {
    color: #172554;
    font-weight: 800;
}

.stButton > button,
.stDownloadButton > button {
    border-radius: 9px;
    font-weight: 600;
    min-height: 40px;
}

.stButton > button[kind="primary"] {
    background: #2563eb;
    border: none;
}

.section-card {
    background: white;
    border: 1px solid #e5e7eb;
    border-radius: 14px;
    padding: 18px;
    margin-bottom: 12px;
}

.product-card {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 18px;
    min-height: 190px;
    box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
}

.product-rank {
    color: #2563eb;
    font-size: 13px;
    font-weight: 700;
}

.product-name {
    color: #172554;
    font-size: 16px;
    font-weight: 700;
    min-height: 48px;
}

.product-code {
    color: #64748b;
    font-size: 12px;
}

.small-muted {
    color: #64748b;
    font-size: 13px;
}

hr {
    border-color: #e2e8f0;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD MODELS AND DATA
# =========================================================

@st.cache_resource
def load_components():
    model = joblib.load(MODEL_DIR / "recommendation_model.pkl")
    matrix = load_npz(MODEL_DIR / "product_customer_matrix.npz")
    mappings = joblib.load(MODEL_DIR / "recommendation_mappings.pkl")
    kmeans = joblib.load(MODEL_DIR / "kmeans_model.pkl")
    return model, matrix, mappings, kmeans


@st.cache_data
def load_data():
    transactions = pd.read_csv(DATA_DIR / "cleaned_retail.csv")
    transactions["CustomerID"] = transactions["CustomerID"].astype(int)
    transactions["StockCode"] = transactions["StockCode"].astype(str)
    transactions["InvoiceDate"] = pd.to_datetime(transactions["InvoiceDate"])

    product_info = pd.read_csv(DATA_DIR / "product_info.csv")
    product_info["StockCode"] = product_info["StockCode"].astype(str)

    segments = pd.read_csv(DATA_DIR / "customer_segments.csv")
    segments["CustomerID"] = segments["CustomerID"].astype(int)

    return transactions, product_info, segments


try:
    model, matrix, mappings, kmeans = load_components()
    transactions, product_info, segments = load_data()
except Exception as error:
    st.error(f"Could not load project files: {error}")
    st.stop()


# =========================================================
# MAPPINGS AND SHARED DATA
# =========================================================

customer_map = mappings["customer_map"]
product_ids = [str(p) for p in mappings["product_ids"]]

product_names = (
    product_info.drop_duplicates("StockCode")
    .set_index("StockCode")["Description"]
    .to_dict()
)

customer_ids = sorted(customer_map.keys())

min_date = transactions["InvoiceDate"].min().date()
max_date = transactions["InvoiceDate"].max().date()


# =========================================================
# POPULARITY SCORES
# =========================================================

popularity = (
    transactions.groupby("StockCode")["Quantity"]
    .sum()
    .reindex(product_ids, fill_value=0)
)

max_popularity = popularity.max()

if max_popularity > 0:
    popularity_score = popularity / max_popularity
else:
    popularity_score = popularity * 0


# =========================================================
# RECOMMENDATION ENGINE
# =========================================================

def recommend_hybrid(customer_id, top_n=5):
    customer_id = int(customer_id)

    if customer_id not in customer_map:
        return pd.DataFrame()

    customer_index = customer_map[customer_id]

    purchased_indices = set(
        matrix[:, customer_index].nonzero()[0]
    )

    if not purchased_indices:
        return pd.DataFrame()

    candidate_scores = defaultdict(float)

    for product_index in purchased_indices:
        distances, indices = model.kneighbors(
            matrix[product_index],
            n_neighbors=6
        )

        for distance, neighbor_index in zip(distances[0], indices[0]):
            if neighbor_index in purchased_indices:
                continue

            product = product_ids[neighbor_index]
            similarity = max(0.0, 1.0 - float(distance))

            candidate_scores[product] = max(
                candidate_scores[product],
                similarity
            )

    results = []

    for product, similarity in candidate_scores.items():
        pop_score = float(popularity_score.get(product, 0))

        hybrid_score = (
            SIMILARITY_WEIGHT * similarity
            + POPULARITY_WEIGHT * pop_score
        )

        results.append({
            "StockCode": product,
            "Description": product_names.get(product, "Unknown Product"),
            "Similarity": similarity,
            "Popularity": pop_score,
            "HybridScore": hybrid_score
        })

    if not results:
        return pd.DataFrame()

    return (
        pd.DataFrame(results)
        .sort_values("HybridScore", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def get_customer_segment(customer_id):
    result = segments[segments["CustomerID"] == int(customer_id)]
    return None if result.empty else result.iloc[0]


# =========================================================
# REUSABLE CHART SETTINGS
# =========================================================

CHART_LAYOUT = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
    "font": {"color": "#334155", "family": "Inter"},
    "margin": {"l": 15, "r": 15, "t": 35, "b": 15},
    "legend": {"orientation": "h", "y": 1.12}
}


# =========================================================
# HEADER
# =========================================================

header_left, header_right = st.columns([4, 1])

with header_left:
    st.title("🛍️ Shopper Spectrum")
    st.caption(
        "Customer intelligence • Segmentation • Product recommendations"
    )

with header_right:
    st.markdown(
        "<div style='text-align:right;padding-top:22px;color:#64748b;'>"
        "E-COMMERCE ANALYTICS"
        "</div>",
        unsafe_allow_html=True
    )

st.divider()


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

st.sidebar.markdown("# 🛍️ Shopper Spectrum")
st.sidebar.caption("CUSTOMER INTELLIGENCE PLATFORM")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Customer Analysis",
        "Product Recommendations",
        "About Project"
    ],
    label_visibility="collapsed"
)

st.sidebar.divider()

st.sidebar.markdown("### Model information")
st.sidebar.caption("Recommendation strategy")
st.sidebar.markdown("**10%** Similarity")
st.sidebar.progress(0.10)
st.sidebar.markdown("**90%** Popularity")
st.sidebar.progress(0.90)

st.sidebar.divider()
st.sidebar.caption("Shopper Spectrum | Built with Python & Streamlit")


# =========================================================
# DASHBOARD
# =========================================================

if page == "Dashboard":

    st.subheader("Business Overview")
    st.caption("Explore business performance using interactive filters.")

    filter_col1, filter_col2 = st.columns([2, 2])

    with filter_col1:
        selected_dates = st.date_input(
            "Transaction date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date
        )

    with filter_col2:
        segment_options = ["All Segments"] + sorted(
            segments["Segment"].dropna().unique().tolist()
        )
        selected_segment = st.selectbox(
            "Customer segment",
            segment_options
        )

    if not isinstance(selected_dates, (tuple, list)) or len(selected_dates) != 2:
        st.info("Select both a start date and an end date.")
        st.stop()

    start_date, end_date = selected_dates

    filtered = transactions[
        transactions["InvoiceDate"].dt.date.between(start_date, end_date)
    ].copy()

    if selected_segment != "All Segments":
        selected_customers = segments.loc[
            segments["Segment"] == selected_segment,
            "CustomerID"
        ]
        filtered = filtered[
            filtered["CustomerID"].isin(selected_customers)
        ]

    if filtered.empty:
        st.warning("No transactions match the selected filters.")
        st.stop()

    total_revenue = filtered["TotalAmount"].sum()
    total_orders = filtered["InvoiceNo"].nunique()
    total_customers = filtered["CustomerID"].nunique()
    total_items = filtered["Quantity"].sum()
    avg_order_value = total_revenue / total_orders if total_orders else 0

    st.divider()

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Revenue", f"£{total_revenue:,.0f}")
    k2.metric("Orders", f"{total_orders:,}")
    k3.metric("Customers", f"{total_customers:,}")
    k4.metric("Items Sold", f"{total_items:,.0f}")
    k5.metric("Average Order", f"£{avg_order_value:,.2f}")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.markdown("### Revenue over time")

        monthly = (
            filtered.set_index("InvoiceDate")
            .resample("ME")["TotalAmount"]
            .sum()
            .reset_index()
        )

        fig = px.line(
            monthly,
            x="InvoiceDate",
            y="TotalAmount",
            markers=True,
            labels={
                "InvoiceDate": "Month",
                "TotalAmount": "Revenue (£)"
            }
        )
        fig.update_traces(line={"width": 3})
        fig.update_layout(**CHART_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("### Revenue by country")

        country = (
            filtered.groupby("Country")["TotalAmount"]
            .sum()
            .nlargest(10)
            .sort_values()
            .reset_index()
        )

        fig = px.bar(
            country,
            x="TotalAmount",
            y="Country",
            orientation="h",
            labels={"TotalAmount": "Revenue (£)", "Country": "Country"}
        )
        fig.update_layout(**CHART_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    left, right = st.columns(2)

    with left:
        st.markdown("### Customer segment distribution")

        segment_view = segments[
            segments["CustomerID"].isin(filtered["CustomerID"].unique())
        ]

        segment_counts = (
            segment_view["Segment"]
            .value_counts()
            .rename_axis("Segment")
            .reset_index(name="Customers")
        )

        fig = px.pie(
            segment_counts,
            names="Segment",
            values="Customers",
            hole=0.55
        )
        fig.update_layout(**CHART_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("### Best-selling products")

        top_products = (
            filtered.groupby("StockCode")["Quantity"]
            .sum()
            .nlargest(10)
            .sort_values()
            .reset_index()
        )
        top_products["Product"] = top_products["StockCode"].map(product_names)

        fig = px.bar(
            top_products,
            x="Quantity",
            y="Product",
            orientation="h",
            labels={"Quantity": "Units sold", "Product": "Product"}
        )
        fig.update_layout(**CHART_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.markdown("### Transaction details")

    with st.expander("View filtered transaction data"):
        st.dataframe(
            filtered.sort_values("InvoiceDate", ascending=False),
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download filtered transactions",
            filtered.to_csv(index=False).encode("utf-8"),
            file_name="shopper_spectrum_filtered_transactions.csv",
            mime="text/csv"
        )


# =========================================================
# CUSTOMER ANALYSIS
# =========================================================

elif page == "Customer Analysis":

    st.subheader("Customer Analysis")
    st.caption("Inspect customer value, buying behavior, and segment membership.")

    customer_id = st.selectbox(
        "Search or select Customer ID",
        customer_ids,
        index=customer_ids.index(12347) if 12347 in customer_ids else 0
    )

    customer_transactions = transactions[
        transactions["CustomerID"] == int(customer_id)
    ].copy()

    if customer_transactions.empty:
        st.warning("No transaction history found for this customer.")
        st.stop()

    segment = get_customer_segment(customer_id)

    total_spent = customer_transactions["TotalAmount"].sum()
    order_count = customer_transactions["InvoiceNo"].nunique()
    item_count = customer_transactions["Quantity"].sum()
    unique_products = customer_transactions["StockCode"].nunique()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Spending", f"£{total_spent:,.2f}")
    m2.metric("Total Orders", f"{order_count:,}")
    m3.metric("Items Purchased", f"{item_count:,.0f}")
    m4.metric("Unique Products", f"{unique_products:,}")

    st.divider()

    if segment is not None:
        st.markdown("### Customer segment")

        st.success(str(segment["Segment"]))

        r1, r2, r3 = st.columns(3)
        r1.metric("Recency", f"{segment['Recency']:.0f} days")
        r2.metric("Frequency", f"{segment['Frequency']:.0f}")
        r3.metric("Monetary", f"£{segment['Monetary']:,.2f}")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.markdown("### Spending over time")

        spending = (
            customer_transactions.set_index("InvoiceDate")
            .resample("ME")["TotalAmount"]
            .sum()
            .reset_index()
        )

        fig = px.area(
            spending,
            x="InvoiceDate",
            y="TotalAmount",
            labels={
                "InvoiceDate": "Month",
                "TotalAmount": "Spending (£)"
            }
        )
        fig.update_layout(**CHART_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("### Most purchased products")

        history = (
            customer_transactions.groupby("StockCode")
            .agg(
                Quantity=("Quantity", "sum"),
                Spending=("TotalAmount", "sum")
            )
            .reset_index()
        )

        history["Description"] = history["StockCode"].map(product_names)

        top_history = (
            history.nlargest(10, "Quantity")
            .sort_values("Quantity")
        )

        fig = px.bar(
            top_history,
            x="Quantity",
            y="Description",
            orientation="h",
            labels={"Quantity": "Units", "Description": "Product"}
        )
        fig.update_layout(**CHART_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.markdown("### Purchase history")

    history = history.sort_values("Spending", ascending=False)

    st.dataframe(
        history[
            ["StockCode", "Description", "Quantity", "Spending"]
        ],
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download customer purchase history",
        history.to_csv(index=False).encode("utf-8"),
        file_name=f"customer_{customer_id}_purchase_history.csv",
        mime="text/csv"
    )


# =========================================================
# PRODUCT RECOMMENDATIONS
# =========================================================

elif page == "Product Recommendations":

    st.subheader("Personalized Product Recommendations")
    st.caption("Generate product suggestions using the hybrid recommendation model.")

    c1, c2 = st.columns([3, 1])

    with c1:
        recommendation_customer = st.selectbox(
            "Select Customer ID",
            customer_ids,
            index=customer_ids.index(12347) if 12347 in customer_ids else 0,
            key="recommendation_customer"
        )

    with c2:
        top_n = st.select_slider(
            "Number of products",
            options=[3, 5, 7, 10],
            value=5
        )

    generate = st.button(
        "✨ Generate Recommendations",
        type="primary",
        use_container_width=False
    )

    if generate:
        with st.spinner("Finding relevant products..."):
            recommendations = recommend_hybrid(
                recommendation_customer,
                top_n
            )

        if recommendations.empty:
            st.warning("No recommendations available for this customer.")
        else:
            st.session_state["recommendations"] = recommendations
            st.session_state["recommendation_customer_id"] = recommendation_customer

    if "recommendations" in st.session_state:
        recommendations = st.session_state["recommendations"]
        displayed_customer = st.session_state["recommendation_customer_id"]

        if displayed_customer != recommendation_customer:
            st.info("Generate recommendations for the newly selected customer.")
        else:
            st.success(f"Recommendations generated for Customer {displayed_customer}")

            st.caption(
                "Hybrid score = 10% item similarity + 90% product popularity. "
                "Scores are ranking signals, not purchase probabilities."
            )

            st.divider()

            for start in range(0, len(recommendations), 2):
                cols = st.columns(2)

                for offset, col in enumerate(cols):
                    idx = start + offset

                    if idx >= len(recommendations):
                        continue

                    row = recommendations.iloc[idx]

                    with col:
                        st.markdown(
                            f"""
                            <div class="product-card">
                                <div class="product-rank">RECOMMENDATION #{idx + 1}</div>
                                <br>
                                <div class="product-name">{row['Description']}</div>
                                <div class="product-code">Product ID: {row['StockCode']}</div>
                                <br>
                                <div><b>Hybrid score:</b> {row['HybridScore'] * 100:.2f}%</div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                        st.progress(
                            min(1.0, max(0.0, float(row["HybridScore"])))
                        )

                        st.caption(
                            f"Similarity: {row['Similarity'] * 100:.1f}%  |  "
                            f"Popularity: {row['Popularity'] * 100:.1f}%"
                        )

            st.divider()
            st.markdown("### Recommendation score details")

            display_df = recommendations.copy()
            for col in ["Similarity", "Popularity", "HybridScore"]:
                display_df[col] = (display_df[col] * 100).round(2)

            display_df = display_df.rename(columns={
                "Similarity": "Similarity (%)",
                "Popularity": "Popularity (%)",
                "HybridScore": "Hybrid Score (%)"
            })

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "⬇️ Download recommendations",
                display_df.to_csv(index=False).encode("utf-8"),
                file_name=f"customer_{displayed_customer}_recommendations.csv",
                mime="text/csv"
            )


# =========================================================
# ABOUT PROJECT AND EVALUATION
# =========================================================

elif page == "About Project":

    st.subheader("About Shopper Spectrum")

    st.write(
        "Shopper Spectrum is an e-commerce analytics application "
        "that segments customers using RFM analysis and K-Means "
        "clustering, and recommends products using a hybrid approach."
    )

    st.divider()

    st.markdown("### Technology stack")

    tech = [
        ("Python", "Core programming language"),
        ("Pandas & NumPy", "Data preparation and analysis"),
        ("Scikit-learn", "Clustering and collaborative filtering"),
        ("RFM Analysis", "Customer value and behavior analysis"),
        ("K-Means", "Customer segmentation"),
        ("Streamlit", "Interactive application"),
        ("Plotly", "Interactive charts")
    ]

    tech_cols = st.columns(3)

    for i, (name, description) in enumerate(tech):
        with tech_cols[i % 3]:
            st.markdown(
                f"""
                <div class="section-card">
                    <b>{name}</b><br>
                    <span class="small-muted">{description}</span>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.divider()

    st.markdown("### Recommendation model")

    a, b = st.columns(2)

    with a:
        st.metric("Similarity weight", "10%")
        st.progress(SIMILARITY_WEIGHT)

    with b:
        st.metric("Popularity weight", "90%")
        st.progress(POPULARITY_WEIGHT)

    st.caption(
        "The deployed hybrid score combines item-based collaborative "
        "filtering similarity with product popularity."
    )

    st.divider()

    st.markdown("### Final recommendation evaluation")

    result_path = REPORT_DIR / "final_recommendation_results.csv"

    if result_path.exists():
        final_results = pd.read_csv(result_path)

        st.dataframe(
            final_results,
            use_container_width=True,
            hide_index=True
        )

        metric_columns = [
            col for col in ["Hit Rate", "Precision@5", "Recall@5"]
            if col in final_results.columns
        ]

        if "Model" in final_results.columns and metric_columns:
            metric_choice = st.selectbox(
                "Compare models using",
                metric_columns
            )

            fig = px.bar(
                final_results,
                x="Model",
                y=metric_choice,
                color="Model",
                text_auto=".4f",
                title=f"Model comparison — {metric_choice}"
            )
            fig.update_layout(**CHART_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)

        st.info(
            "These are offline test-set metrics. They measure historical "
            "recommendation performance and do not guarantee future purchases."
        )
    else:
        st.warning("Final evaluation report was not found.")

    st.divider()

    st.markdown("### Customer segments")

    segment_profiles = (
        segments.groupby("Segment")
        .agg(
            Customers=("CustomerID", "count"),
            Avg_Recency=("Recency", "mean"),
            Avg_Frequency=("Frequency", "mean"),
            Avg_Monetary=("Monetary", "mean")
        )
        .reset_index()
    )

    st.dataframe(
        segment_profiles.round(2),
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

footer_left, footer_right = st.columns(2)

with footer_left:
    st.caption("🛍️ Shopper Spectrum | Customer Segmentation & Recommendations")

with footer_right:
    st.caption("Built with Python • Pandas • Scikit-learn • Streamlit • Plotly")
