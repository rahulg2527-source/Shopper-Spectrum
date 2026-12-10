# Shopper Spectrum



### Customer Segmentation and Product Recommendations in E-Commerce



Shopper Spectrum is an interactive e-commerce analytics application that helps businesses understand customer purchasing behavior, segment customers based on their value, and generate product recommendations.



The project combines **RFM analysis, K-Means clustering, collaborative filtering, and product popularity** to provide customer insights and product recommendations through a Streamlit dashboard.



## Key Features



- **Business Dashboard:** Track revenue, orders, customers, items sold, and average order value.

- **Customer Segmentation:** Group customers using Recency, Frequency, and Monetary (RFM) analysis.

- **Customer Analysis:** Explore individual customer spending and purchasing patterns.

- **Product Recommendations:** Generate recommendations using a hybrid recommendation approach.

- **Model Evaluation:** Compare Hybrid, Popularity-Based, and Collaborative Filtering models.

- **Interactive Visualizations:** Explore sales trends, customer segments, and product performance.



## Machine Learning Approach



### 1. Data Preprocessing

- Remove duplicate and invalid transactions.

- Handle missing customer information.

- Remove cancelled invoices and invalid quantities or prices.

- Calculate transaction-level revenue.



### 2. Exploratory Data Analysis

- Analyze revenue trends over time.

- Identify top-selling products and customers.

- Examine country-wise revenue distribution.



### 3. RFM Analysis



| Metric | Description |

|---|---|

| Recency | How recently a customer purchased |

| Frequency | How often a customer purchased |

| Monetary | How much a customer spent |



### 4. Customer Segmentation



K-Means clustering is applied to transformed and scaled RFM features.



Three customer segments are identified:



- **High-Value Active Customers**

- **Regular Potential Customers**

- **At-Risk Low-Value Customers**



### 5. Product Recommendation



The recommendation system combines item-based collaborative filtering similarity with product popularity.



**Hybrid scoring formula:**



`Hybrid Score = (0.10 × Similarity) + (0.90 × Popularity)`



The weights were selected using a separate validation process.



## Final Recommendation Evaluation



The models were compared using a chronological offline test set.



| Model | Hit Rate | Precision@5 | Recall@5 |

|---|---:|---:|---:|

| Hybrid | **0.1217** | **0.0303** | **0.0084** |

| Popularity | 0.1175 | 0.0267 | 0.0072 |

| Collaborative Filtering | 0.0563 | 0.0125 | 0.0053 |



The hybrid model achieved the best results across all three reported metrics. Its improvement over popularity alone was modest.



*Note: These are offline historical evaluation results. They do not guarantee future customer purchases.*



## Technology Stack



| Technology | Purpose |

|---|---|

| Python | Core programming |

| Pandas and NumPy | Data processing |

| Matplotlib and Seaborn | Data visualization |

| Scikit-learn | Clustering and recommendation algorithms |

| SciPy | Sparse matrix operations |

| Streamlit | Interactive web application |

| Plotly | Interactive charts |

| Joblib | Model serialization |



## Project Structure



```text

Shopper-Spectrum/

├── app.py

├── requirements.txt

├── README.md

├── .gitignore

├── data/

│   ├── raw/

│   └── processed/

├── models/

│   ├── kmeans_model.pkl

│   ├── rfm_scaler.pkl

│   ├── product_customer_matrix.npz

│   ├── recommendation_mappings.pkl

│   └── recommendation_model.pkl

├── reports/

│   ├── monthly_sales.png

│   ├── country_revenue.png

│   ├── top_products.png

│   ├── top_customers.png

│   ├── elbow_method.png

│   ├── silhouette_scores.png

│   ├── final_cluster_profiles.csv

│   └── final_recommendation_results.csv

└── src/

&#x20;   ├── data_preprocessing.py

&#x20;   ├── eda.py

&#x20;   ├── rfm_analysis.py

&#x20;   ├── clustering.py

&#x20;   ├── compare_clusters.py

&#x20;   ├── train_final_model.py

&#x20;   ├── recommendation.py

&#x20;   ├── recommend_products.py

&#x20;   ├── hybrid_recommendation.py

&#x20;   ├── tune_hybrid_weights.py

&#x20;   ├── evaluate_final_recommendations.py

&#x20;   ├── evaluate_hybrid.py

&#x20;   ├── evaluate_popularity_baseline.py

&#x20;   ├── evaluate_recommendations.py

&#x20;   └── test_recommendations.py

```



## Installation and Setup



### 1. Clone the repository



```bash

git clone YOUR_GITHUB_REPOSITORY_URL

cd Shopper-Spectrum

```



### 2. Create a virtual environment



```bash

python -m venv .venv

```



### 3. Activate the environment



Windows PowerShell:



```powershell

.venv\\Scripts\\Activate.ps1

```



### 4. Install dependencies



```bash

pip install -r requirements.txt

```



### 5. Prepare the dataset



The raw and processed datasets are excluded from this repository.



Place the original Online Retail dataset at:



```text

data/raw/online_retail.csv

```



Create the required directories if they do not exist:



```powershell

New-Item -ItemType Directory -Force data/raw, data/processed, models, reports

```



### 6. Generate processed data and train models



Run these commands from the project root in the following order:



```powershell

python src/data_preprocessing.py

python src/eda.py

python src/rfm_analysis.py

python src/clustering.py

python src/train_final_model.py

python src/recommendation.py

```



These scripts generate the processed datasets, customer segments, recommendation artifacts, and analytical reports required by the application.



The repository includes trained model artifacts in the `models/` directory. Running the training scripts again regenerates them.



### 7. Launch the application



```powershell

streamlit run app.py

```



Open the local URL displayed in your terminal.



## Important Notes



- Raw and processed datasets are not included in this repository.

- Provide the original dataset and run the preparation pipeline before launching the application.

- Model files are included in the repository.

- Evaluation metrics are based on historical offline testing.



## Future Improvements



- Deploy the dashboard to Streamlit Community Cloud.

- Improve recommendation relevance with additional ranking techniques.

- Add customer lifetime value prediction.

- Implement real-time recommendation updates.

- Add model monitoring and retraining.



## Author



**Rahul Gupta**



- GitHub: https://github.com/rahulg2527

- LinkedIn: https://linkedin.com/in/rahul-gupta-65a763220


