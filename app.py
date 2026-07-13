import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings

warnings.filterwarnings('ignore')

st.set_page_config(page_title="Demand Intelligence System", layout="wide")


@st.cache_data
def load_data():
    df = pd.read_csv('train.csv')
    df['Postal Code'] = df['Postal Code'].fillna(5401) # Burlington Fix
    df['Order Date'] = pd.to_datetime(df['Order Date'], format='%d/%m/%Y')
    df['Year'] = df['Order Date'].dt.year
    df['Month_Year'] = df['Order Date'].dt.to_period('M').astype(str)
    return df

df = load_data()


st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to:", [
    "Sales Overview Dashboard", 
    "Forecast Explorer", 
    "Anomaly Report", 
    "Product Demand Segments"
])


if page == "Sales Overview Dashboard":
    st.title("📊 Sales Overview Dashboard")
    
    # Filters
    col1, col2 = st.columns(2)
    regions = df['Region'].unique().tolist()
    categories = df['Category'].unique().tolist()
    
    sel_region = col1.multiselect("Select Region", regions, default=regions)
    sel_category = col2.multiselect("Select Category", categories, default=categories)
    
    filtered_df = df[(df['Region'].isin(sel_region)) & (df['Category'].isin(sel_category))]
    
    # Yearly Sales Bar Chart
    st.subheader("Total Sales by Year")
    yearly_sales = filtered_df.groupby('Year')['Sales'].sum().reset_index()
    fig_year = px.bar(yearly_sales, x='Year', y='Sales', text_auto='.2s', color='Sales', color_continuous_scale='Blues')
    st.plotly_chart(fig_year, use_container_width=True)
    
    # Monthly Trend Line Chart
    st.subheader("Monthly Sales Trend")
    monthly_sales = filtered_df.groupby('Month_Year')['Sales'].sum().reset_index()
    fig_month = px.line(monthly_sales, x='Month_Year', y='Sales', markers=True)
    st.plotly_chart(fig_month, use_container_width=True)


elif page == "Forecast Explorer":
    st.title("📈 Forecast Explorer (SARIMA)")
    
    col1, col2 = st.columns(2)
    segment_type = col1.selectbox("Select Segment Type", ["Category", "Region"])
    
    if segment_type == "Category":
        segment = col1.selectbox("Select Segment", df['Category'].unique())
        segment_data = df[df['Category'] == segment]
    else:
        segment = col1.selectbox("Select Segment", df['Region'].unique())
        segment_data = df[df['Region'] == segment]
        
    horizon = col2.slider("Forecast Horizon (Months Ahead)", 1, 3, 3)
    
    # Prepare Data
    monthly_seg = segment_data.groupby(segment_data['Order Date'].dt.to_period('M'))['Sales'].sum().reset_index()
    monthly_seg['Order Date'] = monthly_seg['Order Date'].dt.to_timestamp()
    monthly_seg.set_index('Order Date', inplace=True)
    
    st.write(f"Generating forecast for **{segment}** for the next **{horizon} months**...")
    
    # Model Training (Cached)
    @st.cache_data
    def run_forecast(data, steps):
        model = SARIMAX(data['Sales'], order=(1, 0, 1), seasonal_order=(1, 1, 1, 12),
                        enforce_stationarity=False, enforce_invertibility=False)
        results = model.fit(disp=False)
        forecast_obj = results.get_forecast(steps=steps)
        return forecast_obj.predicted_mean, forecast_obj.conf_int()
    
    forecast_mean, forecast_ci = run_forecast(monthly_seg, horizon)
    forecast_idx = pd.date_range(start=monthly_seg.index[-1] + pd.DateOffset(months=1), periods=horizon, freq='MS')
    
    # Plotly Chart
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=monthly_seg.index[-24:], y=monthly_seg['Sales'].iloc[-24:], mode='lines+markers', name='Actual Sales (Last 24m)'))
    fig.add_trace(go.Scatter(x=forecast_idx, y=forecast_mean, mode='lines+markers', name='Forecast', line=dict(dash='dash', color='red')))
    st.plotly_chart(fig, use_container_width=True)
    
    # Static global metrics from Task 3 for display
    st.info("**Model Accuracy Metrics (SARIMA Global)**  \nMean Absolute Error (MAE): 20,580.71  \nRoot Mean Squared Error (RMSE): 22,190.93")


elif page == "Anomaly Report":
    st.title("🚨 Anomaly Report")
    
    # Weekly Data
    weekly_sales = df.groupby(df['Order Date'].dt.to_period('W'))['Sales'].sum().reset_index()
    weekly_sales['Order Date'] = weekly_sales['Order Date'].dt.to_timestamp()
    
    # Isolation Forest
    iso_forest = IsolationForest(contamination=0.05, random_state=42)
    weekly_sales['Anomaly_Flag'] = iso_forest.fit_predict(weekly_sales[['Sales']])
    anomalies = weekly_sales[weekly_sales['Anomaly_Flag'] == -1]
    normals = weekly_sales[weekly_sales['Anomaly_Flag'] == 1]
    
    # Plotly Chart
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=normals['Order Date'], y=normals['Sales'], mode='lines', name='Normal Sales', line=dict(color='blue')))
    fig.add_trace(go.Scatter(x=anomalies['Order Date'], y=anomalies['Sales'], mode='markers', name='Anomaly', marker=dict(color='red', size=10, symbol='x')))
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Detected Anomalies")
    st.dataframe(anomalies[['Order Date', 'Sales']].sort_values('Sales', ascending=False).reset_index(drop=True))


elif page == "Product Demand Segments":
    st.title("📦 Product Demand Segments")
    
    # Feature Engineering
    subcat_metrics = df.groupby('Sub-Category').agg(Total_Sales=('Sales', 'sum')).reset_index()
    monthly_subcat = df.groupby(['Sub-Category', df['Order Date'].dt.to_period('M')])['Sales'].sum().reset_index()
    volatility = monthly_subcat.groupby('Sub-Category')['Sales'].std().reset_index().rename(columns={'Sales': 'Volatility'})
    
    sales_2017 = df[df['Year'] == 2017].groupby('Sub-Category')['Sales'].sum().reset_index()
    sales_2018 = df[df['Year'] == 2018].groupby('Sub-Category')['Sales'].sum().reset_index()
    growth = pd.merge(sales_2017, sales_2018, on='Sub-Category', how='outer', suffixes=('_17', '_18')).fillna(0)
    growth['YoY_Growth'] = ((growth['Sales_18'] - growth['Sales_17']) / (growth['Sales_17'] + 1e-5)) * 100
    
    cluster_df = subcat_metrics.merge(volatility, on='Sub-Category').merge(growth[['Sub-Category', 'YoY_Growth']], on='Sub-Category').fillna(0)
    
    # Clustering
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(cluster_df[['Total_Sales', 'Volatility', 'YoY_Growth']])
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    cluster_df['Cluster'] = kmeans.fit_predict(X_scaled)
    
    # PCA
    pca = PCA(n_components=2)
    pca_comp = pca.fit_transform(X_scaled)
    cluster_df['PCA1'] = pca_comp[:, 0]
    cluster_df['PCA2'] = pca_comp[:, 1]
    
    # Map clusters to names
    cluster_names = {0: "Everyday Essentials", 1: "Core Office Gear", 2: "Big Ticket Items", 3: "Slow Movers"}
    cluster_df['Demand Profile'] = cluster_df['Cluster'].map(cluster_names)
    
    # Plotly Scatter
    fig = px.scatter(cluster_df, x='PCA1', y='PCA2', color='Demand Profile', text='Sub-Category', size='Total_Sales')
    fig.update_traces(textposition='top center')
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Sub-Category Assignments")
    st.dataframe(cluster_df[['Sub-Category', 'Demand Profile', 'Total_Sales', 'YoY_Growth']].sort_values('Cluster').reset_index(drop=True))