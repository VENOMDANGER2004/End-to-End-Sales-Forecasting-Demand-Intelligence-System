# End-to-End Sales Forecasting & Demand Intelligence System

Four years of retail orders turned into answers a business can act on: what sells, where sales are growing, what the next three months look like, which weeks were unusual, and how each product group should be stocked. The project covers the full path from raw data to a working **Streamlit** dashboard.

**Author:** Vaibhav Sharma, B.E. Electronics & Communication Engineering (Minor in Computer Science), Thapar Institute of Engineering & Technology · [LinkedIn](https://www.linkedin.com/in/vaibhav-sharma-59598a286) · [GitHub](https://github.com/VENOMDANGER2004)

![Sales Overview page of the Streamlit dashboard](images/dashboard.png)

---

## At a Glance

| | |
|---|---|
| **Data** | 9,800 order lines (4,922 orders), Jan 2015 to Dec 2018, $2.26M in sales |
| **Best model** | XGBoost, **14.45% MAPE** on a 3-month holdout |
| **Gain over baselines** | About **30% lower error** than SARIMA and **34% lower** than Prophet |
| **Forecast horizon** | 1 to 3 months, by product category and by region |
| **Anomalies** | **11 unusual weeks** found with Isolation Forest |
| **Segments** | 17 sub-categories grouped into **4 demand segments**, each with a stocking strategy |
| **Deliverable** | 4-page Streamlit dashboard |

---

## Business Questions and Findings

| Question | Finding |
|---|---|
| Which category earns the most? | **Technology** at $827K, ahead of Furniture ($729K) and Office Supplies ($705K) |
| Which region grows most consistently? | **East** is the only region that grew every year: +20.0% (2016), +16.5% (2017), +17.7% (2018) |
| How long does shipping take? | 3.96 days on average; fastest in East (3.91), slowest in Central (4.07) |
| Is the business growing? | Yearly sales rose from $480K (2015) to $722K (2018), a 50% increase |
| Is the monthly series stable enough to model? | Yes. The ADF test (statistic −4.42, p-value 0.0003) shows it is stationary |

![Monthly sales trend, 2015 to 2018](images/monthly_sales_trend.png)

---

## Forecasting

Monthly sales were split into training data and a **3-month holdout (Oct to Dec 2018)**. Three models were trained and scored on the holdout.

| Model | MAE | RMSE | MAPE |
|-------|-----|------|------|
| SARIMA (1,1,1)(1,1,1,12) | 19,244.49 | 19,950.07 | 20.53% |
| Prophet | 20,250.79 | 22,318.41 | 21.86% |
| **XGBoost** (lag 1–3, 3-month rolling mean, month, quarter, season) | **14,443.00** | **17,067.17** | **14.45%** |

**Recommendation:** use XGBoost in production. It had the lowest error on all three measures, making it the safest choice for avoiding overstock and stockouts.

![XGBoost actual vs forecast](images/xgboost_actual_vs_forecast.png)

The same XGBoost setup was then trained for each category and region to forecast the next 3 months:

![Next 3 months forecast for categories and regions](images/segment_forecast_next_3_months.png)

---

## Anomaly Detection

Two methods were compared on weekly sales.

- **Isolation Forest** flagged **11 weeks**: holiday-season peaks in Nov and Dec 2017–2018, one-off spikes in Mar and Sep 2015, and lulls in Jan–Feb 2015–2016 and Jul 2015.
- **Z-score** (4-week rolling window, ±2 standard deviations) flagged **none**. As sales climb through November, the rolling average climbs with them, so the peak never looks unusual against it.

**Takeaway:** for sales with strong seasonality, a method that compares each week with the whole history catches more than one that only looks at the last few weeks.

![Weekly anomalies found by Isolation Forest](images/anomalies_isolation_forest.png)

---

## Demand Segmentation

Each of the 17 sub-categories was described by total sales, growth (2015 to 2018), month-to-month volatility and average order value. K-Means was then run on these, with 4 clusters chosen by the elbow method.

| Segment | Examples | Profile | Stocking strategy |
|---|---|---|---|
| High volume, steady demand | Phones, Chairs, Storage, Binders | Highest sales, +56% growth | Keep stock high all year, with automatic reorder points |
| High-ticket, fast growth | Copiers | Highest order value ($2,216), +479% growth | Scale stock up gradually and watch supplier lead times |
| Low value, low volatility | Paper, Labels, Fasteners, Art | Lowest sales and volatility | Order in bulk, less often, to cut handling costs |
| High-ticket, declining | Machines | Highest volatility, −30% growth | Order just in time and avoid holding stock |

![Sub-category clusters (PCA view)](images/subcategory_clusters_pca.png)

---

## Dashboard

| Page | What it shows |
|---|---|
| 1. Sales Overview | Sales by year and monthly trend, filterable by region and category |
| 2. Forecast Explorer | XGBoost forecasts by category or region, 1 to 3 months ahead |
| 3. Anomaly Report | Weekly spikes and lulls found by Isolation Forest |
| 4. Product Demand Segments | Sub-categories grouped into the 4 K-Means clusters |

---

## Repository Structure

| Path | Purpose |
|------|---------|
| `analysis.ipynb` | Full analysis: cleaning, business questions, forecasting, anomaly detection and clustering |
| `app.py` | Streamlit dashboard |
| `train.csv` | Retail orders dataset (order and ship dates, ship mode, segment, region, category, sub-category, sales) |
| `images/` | Dashboard screenshot and the charts used in this README |
| `docs/summary.docx` | Written project summary |
| `requirements.txt` | Python packages |

---

## Getting Started

```bash
git clone https://github.com/VENOMDANGER2004/End-to-End-Sales-Forecasting-Demand-Intelligence-System.git
cd End-to-End-Sales-Forecasting-Demand-Intelligence-System
pip install -r requirements.txt
streamlit run app.py
```

The dashboard opens at `http://localhost:8501`. To rerun the analysis, open `analysis.ipynb` in Jupyter or Google Colab with `train.csv` in the same folder.

---

## Tech Stack

Python · pandas · NumPy · statsmodels (SARIMA, ADF test, seasonal decomposition) · Prophet · XGBoost · scikit-learn (Isolation Forest, K-Means, PCA, StandardScaler) · Matplotlib · Plotly · Streamlit

---

## Limitations and Next Steps

- The models were scored on one 3-month holdout. Rolling backtests over several periods would give a steadier accuracy estimate.
- Adding holiday and promotion flags as features could help the forecasts on November and December peaks.

---

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
