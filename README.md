# End-to-End Sales Forecasting & Demand Intelligence System

An end-to-end retail analytics project: data cleaning, time-series aggregation, business analysis, sales forecasting with three models, anomaly detection, product demand segmentation, and an interactive **Streamlit** dashboard.

**Author:** Vaibhav Sharma (B.E. ECE, CS Minor, Thapar Institute of Engineering & Technology)

---

## Highlights

- Cleaned and aggregated **9,800 retail orders (2015–2018)** into weekly and monthly sales series.
- Compared **SARIMA**, **Prophet** and **XGBoost** forecasts. XGBoost was the most accurate, with **14.45% MAPE**.
- Forecasts sales up to 3 months ahead by **product category** and **region**.
- Detected unusual sales periods with **Isolation Forest** and **Z-score** methods.
- Grouped sub-categories into demand segments with **K-Means** (volume, growth, volatility, average order value).
- Deployed everything in a **4-page Streamlit dashboard**.

---

## Data

`train.csv`: retail superstore orders with order and ship dates, ship mode, customer segment, location (city, state, region), product category and sub-category, and sales value.

---

## Workflow

| Task | Description |
|------|-------------|
| 1. Data loading and cleaning | Parse mixed-format order and ship dates, remove duplicates, add year, month and season fields |
| 2. Time-series aggregation | Resample sales to weekly and month-end totals |
| 3. Business EDA | Top category by revenue, most consistent region, average shipping time by region, monthly seasonality; ADF stationarity test |
| 4. Forecasting | SARIMA, Prophet and XGBoost compared on MAE, RMSE and MAPE |
| 5. Category and region forecasting | Segment-level 3-month forecasts |
| 6. Anomaly detection | Isolation Forest and Z-score methods, with business explanations of the outliers |
| 7. Demand segmentation | K-Means clustering (elbow method) on sub-category volume, growth rate, volatility and average order value |
| 8. Deployment | Streamlit dashboard |

---

## Results

| Model | MAE | RMSE | MAPE |
|-------|-----|------|------|
| SARIMA | 19,244.49 | 19,950.07 | 20.53% |
| Prophet | 20,250.79 | 22,318.41 | 21.86% |
| **XGBoost** | **14,443.00** | **17,067.17** | **14.45%** |

The ADF test (statistic −4.42, p-value 0.0003) confirmed the monthly sales series is stationary.

---

## Dashboard Pages

1. **Sales Overview:** total sales by year and monthly trend, filterable by region and category
2. **Forecast Explorer:** XGBoost forecasts by category or region, 1–3 months ahead
3. **Anomaly Report:** weekly sales spikes and lulls detected with Isolation Forest
4. **Product Demand Segments:** sub-categories grouped into 4 K-Means clusters

---

## Tech Stack

Python · pandas · NumPy · statsmodels (SARIMA, ADF test) · Prophet · XGBoost · scikit-learn (Isolation Forest, K-Means, PCA, StandardScaler) · Matplotlib · Plotly · Streamlit

---

## Repository Structure

The project files are inside `SalesForecasting_VaibhavSharma.zip`:

| File | Purpose |
|------|---------|
| `analysis.ipynb` | Full analysis: cleaning, EDA, forecasting, anomaly detection and clustering |
| `app.py` | Streamlit dashboard |
| `train.csv` | Retail orders dataset |
| `charts/` | Saved charts (forecasts, seasonality, anomalies, segments) |
| `Dashboard.png` | Dashboard screenshot |
| `summary.docx` | Written project summary |

---

## Getting Started

```bash
git clone https://github.com/VENOMDANGER2004/End-to-End-Sales-Forecasting-Demand-Intelligence-System.git
cd End-to-End-Sales-Forecasting-Demand-Intelligence-System
pip install -r requirements.txt
unzip SalesForecasting_VaibhavSharma.zip
cd SalesForecasting_VaibhavSharma
streamlit run app.py
```

The dashboard opens at `http://localhost:8501`. To reproduce the analysis, open `analysis.ipynb` in Jupyter or Google Colab.

---

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
