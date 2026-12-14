import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import plotly.express as px

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Demand Intelligence System", layout="wide")

# --- DATA LOADING & CACHING ---
@st.cache_data
def load_data():
    df = pd.read_csv('train.csv')
    df['Order Date'] = pd.to_datetime(df['Order Date'], format='mixed', dayfirst=True)
    df['Year'] = df['Order Date'].dt.year
    df['Month'] = df['Order Date'].dt.month
    
    # Helper to get season
    def get_season(month):
        if month in [12, 1, 2]: return 'Winter'
        elif month in [3, 4, 5]: return 'Spring'
        elif month in [6, 7, 8]: return 'Summer'
        else: return 'Fall'
        
    df['Season'] = df['Month'].apply(get_season)
    df = df.sort_values('Order Date')
    return df

df = load_data()

# --- SIDEBAR NAVIGATION ---
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to:", [
    "1. Sales Overview", 
    "2. Forecast Explorer", 
    "3. Anomaly Report", 
    "4. Product Demand Segments"
])

# ==========================================
# PAGE 1: SALES OVERVIEW DASHBOARD
# ==========================================
if page == "1. Sales Overview":
    st.title("Sales Overview Dashboard")
    
    # Interactive Filters
    col1, col2 = st.columns(2)
    with col1:
        region_filter = st.selectbox("Select Region (Optional)", ["All"] + list(df['Region'].unique()))
    with col2:
        category_filter = st.selectbox("Select Category (Optional)", ["All"] + list(df['Category'].unique()))
        
    # Apply filters
    filtered_df = df.copy()
    if region_filter != "All":
        filtered_df = filtered_df[filtered_df['Region'] == region_filter]
    if category_filter != "All":
        filtered_df = filtered_df[filtered_df['Category'] == category_filter]

    # Total Sales by Year (Bar Chart)
    st.subheader("Total Sales by Year")
    yearly_sales = filtered_df.groupby('Year')['Sales'].sum().reset_index()
    fig_year = px.bar(yearly_sales, x='Year', y='Sales', text_auto='.2s', color='Year')
    st.plotly_chart(fig_year, use_container_width=True)

    # Monthly Sales Trend (Line Chart)
    st.subheader("Monthly Sales Trend")
    monthly_trend = filtered_df.set_index('Order Date')['Sales'].resample('ME').sum().reset_index()
    fig_month = px.line(monthly_trend, x='Order Date', y='Sales', markers=True)
    st.plotly_chart(fig_month, use_container_width=True)


# ==========================================
# PAGE 2: FORECAST EXPLORER
# ==========================================
elif page == "2. Forecast Explorer":
    st.title("XGBoost Forecast Explorer")
    
    st.sidebar.markdown("### Forecast Settings")
    forecast_type = st.sidebar.selectbox("Filter By", ["Category", "Region"])
    
    if forecast_type == "Category":
        selected_val = st.sidebar.selectbox("Select Category", df['Category'].unique())
    else:
        selected_val = st.sidebar.selectbox("Select Region", df['Region'].unique())
        
    horizon = st.sidebar.slider("Forecast Horizon (Months Ahead)", 1, 3, 3)
    
    st.subheader(f"Sales Forecast for {forecast_type}: {selected_val}")
    
    # Run dynamic XGBoost forecast
    segment_df = df[df[forecast_type] == selected_val].copy()
    monthly_seg = segment_df.set_index('Order Date')['Sales'].resample('ME').sum().to_frame()
    
    # Feature Engineering
    monthly_seg['Lag_1'] = monthly_seg['Sales'].shift(1)
    monthly_seg['Lag_2'] = monthly_seg['Sales'].shift(2)
    monthly_seg['Lag_3'] = monthly_seg['Sales'].shift(3)
    monthly_seg['Rolling_Mean'] = monthly_seg['Sales'].rolling(window=3).mean()
    monthly_seg['Month'] = monthly_seg.index.month
    monthly_seg['Quarter'] = monthly_seg.index.quarter
    
    season_map = {'Winter': 1, 'Spring': 2, 'Summer': 3, 'Fall': 4}
    # Redefine season logic for the index
    monthly_seg['Season'] = monthly_seg['Month'].apply(
        lambda m: 'Winter' if m in [12,1,2] else 'Spring' if m in [3,4,5] else 'Summer' if m in [6,7,8] else 'Fall'
    ).map(season_map)
    
    train_data = monthly_seg.dropna()
    X = train_data.drop('Sales', axis=1)
    y = train_data['Sales']
    
    # Train
    model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100, random_state=42)
    model.fit(X, y)
    
    # Predict
    future_dates = pd.date_range(start=monthly_seg.index[-1], periods=horizon + 1, freq='ME')[1:]
    last_known_data = monthly_seg['Sales'].values[-3:].tolist()
    forecasts = []
    
    for date in future_dates:
        lag_1, lag_2, lag_3 = last_known_data[-1], last_known_data[-2], last_known_data[-3]
        roll_mean = sum(last_known_data[-3:]) / 3
        season = season_map['Winter' if date.month in [12,1,2] else 'Spring' if date.month in [3,4,5] else 'Summer' if date.month in [6,7,8] else 'Fall']
        
        X_future = pd.DataFrame([[lag_1, lag_2, lag_3, roll_mean, date.month, date.quarter, season]], columns=X.columns)
        pred = model.predict(X_future)[0]
        forecasts.append(pred)
        last_known_data.append(pred)
        
    forecast_df = pd.DataFrame({'Date': future_dates, 'Forecasted Sales': forecasts})
    
    # Plot Historical + Forecast
    fig = px.line(monthly_seg.reset_index(), x='Order Date', y='Sales', title="Historical Data")
    fig.add_scatter(x=forecast_df['Date'], y=forecast_df['Forecasted Sales'], mode='lines+markers', name='Forecast', line=dict(dash='dash', color='red'))
    st.plotly_chart(fig, use_container_width=True)
    
    st.write("**Forecast Output:**")
    st.dataframe(forecast_df.set_index('Date'))
    
    # Hardcoded metrics from Task 3 comparison table as requested
    st.info("Model Performance Metrics (Global): MAE = 14443.00 | RMSE = 17067.17")


# ==========================================
# PAGE 3: ANOMALY REPORT
# ==========================================
elif page == "3. Anomaly Report":
    st.title("Sales Anomaly Detection")
    st.write("Using Isolation Forest to detect unusual weekly sales spikes and lulls.")
    
    weekly_df = df.set_index('Order Date')['Sales'].resample('W').sum().to_frame()
    iso_forest = IsolationForest(contamination=0.05, random_state=42)
    weekly_df['Anomaly'] = iso_forest.fit_predict(weekly_df[['Sales']])
    
    anomalies = weekly_df[weekly_df['Anomaly'] == -1]
    
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(weekly_df.index, weekly_df['Sales'], label='Normal Weekly Sales', color='blue', alpha=0.6)
    ax.scatter(anomalies.index, anomalies['Sales'], color='red', label='Anomalies', zorder=5)
    ax.set_title('Weekly Sales Anomalies')
    ax.legend()
    st.pyplot(fig)
    
    st.subheader("Detected Anomalies")
    st.dataframe(anomalies[['Sales']].sort_values(by='Sales', ascending=False))


# ==========================================
# PAGE 4: PRODUCT DEMAND SEGMENTS
# ==========================================
elif page == "4. Product Demand Segments":
    st.title("Product Segmentation via Clustering")
    
    total_sales = df.groupby('Sub-Category')['Sales'].sum()
    aov = df.groupby('Sub-Category')['Sales'].sum() / df.groupby('Sub-Category')['Order ID'].nunique()
    volatility = df.groupby(['Sub-Category', 'Year', 'Month'])['Sales'].sum().reset_index().groupby('Sub-Category')['Sales'].std()
    
    yearly_sales = df.groupby(['Sub-Category', 'Year'])['Sales'].sum().unstack()
    growth_rate = (yearly_sales.iloc[:, -1] - yearly_sales.iloc[:, 0]) / yearly_sales.iloc[:, 0]
    
    cluster_df = pd.DataFrame({'Volume': total_sales, 'Growth': growth_rate, 'Volatility': volatility, 'AOV': aov}).fillna(0)
    
    scaler = StandardScaler()
    scaled = scaler.fit_transform(cluster_df)
    
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    cluster_df['Cluster'] = kmeans.fit_predict(scaled)
    
    pca = PCA(n_components=2)
    pca_features = pca.fit_transform(scaled)
    cluster_df['PCA1'] = pca_features[:, 0]
    cluster_df['PCA2'] = pca_features[:, 1]
    
    # Map friendly names based on Task 6 analysis
    cluster_names = {
        0: "High Volume, Steady Demand",
        1: "High-Ticket, Explosive Growth",
        2: "Low Value, Low Volatility",
        3: "High-Ticket, Declining Demand"
    }
    cluster_df['Segment Name'] = cluster_df['Cluster'].map(cluster_names)
    
    fig = px.scatter(cluster_df.reset_index(), x='PCA1', y='PCA2', color='Segment Name', 
                     hover_data=['Sub-Category', 'Volume', 'Growth'], title="2D PCA Demand Clusters")
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Sub-Category Assignments")
    st.dataframe(cluster_df[['Segment Name', 'Volume', 'Growth', 'Volatility', 'AOV']].sort_values('Segment Name'))
