import streamlit as st
import pandas as pd
import numpy as np
import sys
import os

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_processor import DataProcessor
from ml_models import MLModels
from visualizations import Visualizations

st.set_page_config(page_title="Dashboard", page_icon="📊", layout="wide")

def main():
    st.title("📊 Analytics Dashboard")
    
    if st.session_state.data is None:
        st.warning("⚠️ Please upload a dataset first using the main page.")
        st.stop()
    
    data = st.session_state.data
    processor = DataProcessor()
    viz = Visualizations()
    
    # Get column mappings
    column_mapping = processor.identify_columns(data)
    
    st.sidebar.header("Dashboard Controls")
    
    # Dashboard sections
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Sales Overview", "🎯 Product Performance", "👥 Customer Insights", "📅 Seasonal Analysis"])
    
    with tab1:
        st.header("Sales Overview")
        
        col1, col2, col3 = st.columns(3)
        
        # Key metrics
        if column_mapping['amount_col']:
            total_revenue = data[column_mapping['amount_col']].sum()
            avg_order_value = data[column_mapping['amount_col']].mean()
            total_orders = len(data)
            
            with col1:
                st.metric("Total Revenue", f"${total_revenue:,.2f}")
            with col2:
                st.metric("Average Order Value", f"${avg_order_value:.2f}")
            with col3:
                st.metric("Total Orders", f"{total_orders:,}")
        
        # Sales trend chart
        if column_mapping['date_col'] and column_mapping['amount_col']:
            st.subheader("Sales Trend")
            sales_chart = viz.create_sales_trend_chart(
                data, 
                column_mapping['date_col'], 
                column_mapping['amount_col']
            )
            if sales_chart:
                st.plotly_chart(sales_chart, use_container_width=True)
            
            # Revenue heatmap
            st.subheader("Revenue Heatmap")
            heatmap = viz.create_revenue_heatmap(
                data, 
                column_mapping['date_col'], 
                column_mapping['amount_col']
            )
            if heatmap:
                st.plotly_chart(heatmap, use_container_width=True)
        else:
            st.info("Date and amount columns required for time-based analysis.")
    
    with tab2:
        st.header("Product Performance")
        
        if column_mapping['product_col'] and column_mapping['amount_col']:
            # Top products
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Top Products by Revenue")
                product_chart = viz.create_product_performance_chart(
                    data, 
                    column_mapping['product_col'], 
                    column_mapping['amount_col']
                )
                if product_chart:
                    st.plotly_chart(product_chart, use_container_width=True)
            
            with col2:
                st.subheader("Product Statistics")
                product_stats = data.groupby(column_mapping['product_col'])[column_mapping['amount_col']].agg([
                    'sum', 'mean', 'count'
                ]).round(2)
                product_stats.columns = ['Total Revenue', 'Avg Revenue', 'Order Count']
                product_stats = product_stats.sort_values('Total Revenue', ascending=False).head(10)
                st.dataframe(product_stats, use_container_width=True)
            
            # Category analysis if available
            if column_mapping['category_col']:
                st.subheader("Category Performance")
                category_revenue = data.groupby(column_mapping['category_col'])[column_mapping['amount_col']].sum().sort_values(ascending=True)
                
                import plotly.express as px
                category_fig = px.bar(
                    x=category_revenue.values,
                    y=category_revenue.index,
                    orientation='h',
                    title='Revenue by Category'
                )
                st.plotly_chart(category_fig, use_container_width=True)
        else:
            st.info("Product and amount columns required for product analysis.")
    
    with tab3:
        st.header("Customer Insights")
        
        if column_mapping['customer_col'] and column_mapping['amount_col']:
            # Customer metrics
            col1, col2, col3 = st.columns(3)
            
            total_customers = data[column_mapping['customer_col']].nunique()
            avg_customer_value = data.groupby(column_mapping['customer_col'])[column_mapping['amount_col']].sum().mean()
            repeat_customers = data[column_mapping['customer_col']].value_counts()
            repeat_rate = (repeat_customers > 1).sum() / len(repeat_customers) * 100
            
            with col1:
                st.metric("Total Customers", f"{total_customers:,}")
            with col2:
                st.metric("Avg Customer Value", f"${avg_customer_value:.2f}")
            with col3:
                st.metric("Repeat Customer Rate", f"{repeat_rate:.1f}%")
            
            # Customer distribution
            st.subheader("Customer Revenue Distribution")
            customer_dist_chart = viz.create_customer_distribution_chart(
                data, 
                column_mapping['customer_col'], 
                column_mapping['amount_col']
            )
            if customer_dist_chart:
                st.plotly_chart(customer_dist_chart, use_container_width=True)
            
            # Top customers
            st.subheader("Top Customers")
            top_customers = data.groupby(column_mapping['customer_col'])[column_mapping['amount_col']].agg([
                'sum', 'count', 'mean'
            ]).round(2)
            top_customers.columns = ['Total Spent', 'Order Count', 'Avg Order Value']
            top_customers = top_customers.sort_values('Total Spent', ascending=False).head(10)
            st.dataframe(top_customers, use_container_width=True)
            
        else:
            st.info("Customer and amount columns required for customer analysis.")
    
    with tab4:
        st.header("Seasonal Analysis")
        
        if column_mapping['date_col'] and column_mapping['amount_col']:
            seasonal_chart = viz.create_seasonal_analysis_chart(
                data, 
                column_mapping['date_col'], 
                column_mapping['amount_col']
            )
            if seasonal_chart:
                st.plotly_chart(seasonal_chart, use_container_width=True)
            
            # Seasonal insights
            data_copy = data.copy()
            data_copy['month'] = pd.to_datetime(data_copy[column_mapping['date_col']]).dt.month
            data_copy['weekday'] = pd.to_datetime(data_copy[column_mapping['date_col']]).dt.day_name()
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Peak Sales Month")
                monthly_sales = data_copy.groupby('month')[column_mapping['amount_col']].sum()
                peak_month = monthly_sales.idxmax()
                month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                              'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
                st.metric("Best Month", month_names[peak_month-1])
                st.metric("Peak Sales", f"${monthly_sales.max():,.2f}")
            
            with col2:
                st.subheader("Peak Sales Day")
                weekday_sales = data_copy.groupby('weekday')[column_mapping['amount_col']].sum()
                peak_day = weekday_sales.idxmax()
                st.metric("Best Day", peak_day)
                st.metric("Peak Sales", f"${weekday_sales.max():,.2f}")
        else:
            st.info("Date and amount columns required for seasonal analysis.")

if __name__ == "__main__":
    main()
