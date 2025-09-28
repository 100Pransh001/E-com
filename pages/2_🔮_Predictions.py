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

st.set_page_config(page_title="Predictions", page_icon="🔮", layout="wide")

def main():
    st.title("🔮 Sales Predictions & Forecasting")
    
    if st.session_state.data is None:
        st.warning("⚠️ Please upload a dataset first using the main page.")
        st.stop()
    
    data = st.session_state.data
    processor = DataProcessor()
    ml_models = MLModels()
    viz = Visualizations()
    
    # Get column mappings
    column_mapping = processor.identify_columns(data)
    
    st.sidebar.header("Prediction Controls")
    
    # Prediction options
    prediction_type = st.sidebar.selectbox(
        "Select Prediction Type",
        ["Sales Forecasting", "Revenue Prediction", "Trend Analysis"]
    )
    
    if prediction_type == "Sales Forecasting":
        st.header("📈 Sales Forecasting")
        
        if column_mapping['date_col'] and column_mapping['amount_col']:
            # Prepare time series data
            ts_data = processor.create_time_series_data(
                data, 
                column_mapping['date_col'], 
                column_mapping['amount_col'], 
                freq='D'
            )
            
            if ts_data is not None and len(ts_data) > 10:
                col1, col2 = st.columns(2)
                
                with col1:
                    forecast_days = st.number_input("Forecast Days", min_value=1, max_value=365, value=30)
                    method = st.selectbox("Forecasting Method", ["ARIMA", "Linear Regression"])
                
                with col2:
                    st.subheader("Time Series Summary")
                    st.write(f"**Data Points:** {len(ts_data)}")
                    st.write(f"**Date Range:** {ts_data.index.min().date()} to {ts_data.index.max().date()}")
                    st.write(f"**Average Daily Sales:** ${ts_data[ts_data.columns[0]].mean():.2f}")
                
                if st.button("Generate Forecast", type="primary"):
                    with st.spinner("Generating forecast..."):
                        if method == "ARIMA":
                            forecast_results = ml_models.arima_forecast(
                                ts_data[ts_data.columns[0]], 
                                periods=forecast_days
                            )
                        else:
                            forecast_results = ml_models.linear_regression_forecast(
                                ts_data[ts_data.columns[0]], 
                                periods=forecast_days
                            )
                        
                        if 'error' not in forecast_results:
                            # Display forecast chart
                            st.subheader(f"{method} Forecast Results")
                            forecast_chart = viz.create_forecast_chart(
                                ts_data[ts_data.columns[0]], 
                                forecast_results, 
                                method=method
                            )
                            if forecast_chart:
                                st.plotly_chart(forecast_chart, use_container_width=True)
                            
                            # Forecast summary
                            col1, col2, col3 = st.columns(3)
                            
                            forecast_values = forecast_results['forecast']
                            
                            with col1:
                                st.metric("Forecast Total", f"${np.sum(forecast_values):,.2f}")
                            with col2:
                                st.metric("Daily Average", f"${np.mean(forecast_values):.2f}")
                            with col3:
                                growth_rate = ((forecast_values[-1] - ts_data[ts_data.columns[0]].iloc[-1]) / ts_data[ts_data.columns[0]].iloc[-1]) * 100
                                st.metric("Growth Rate", f"{growth_rate:.1f}%")
                            
                            # Model performance metrics
                            if method == "ARIMA":
                                st.subheader("Model Performance")
                                col1, col2 = st.columns(2)
                                with col1:
                                    st.metric("AIC Score", f"{forecast_results['aic']:.2f}")
                                with col2:
                                    st.metric("BIC Score", f"{forecast_results['bic']:.2f}")
                            else:
                                st.subheader("Model Performance")
                                st.metric("R² Score", f"{forecast_results['r2_score']:.3f}")
                            
                            # Forecast table
                            st.subheader("Forecast Details")
                            forecast_df = pd.DataFrame({
                                'Date': forecast_results['forecast_dates'],
                                'Predicted Sales': forecast_values
                            })
                            st.dataframe(forecast_df, use_container_width=True)
                            
                        else:
                            st.error(f"Forecasting failed: {forecast_results['error']}")
            else:
                st.error("Insufficient data for time series forecasting. Need at least 10 data points.")
        else:
            st.error("Date and amount columns are required for sales forecasting.")
    
    elif prediction_type == "Revenue Prediction":
        st.header("💰 Revenue Prediction")
        
        # Interactive prediction interface
        st.subheader("Predict Revenue for Custom Inputs")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Input fields based on available columns
            numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()
            
            if column_mapping['quantity_col']:
                quantity = st.number_input("Quantity", min_value=1, value=1)
            
            if column_mapping['customer_col']:
                customers = data[column_mapping['customer_col']].unique()
                if len(customers) <= 50:  # Only show dropdown if not too many customers
                    selected_customer = st.selectbox("Customer", ['New Customer'] + list(customers))
            
            if column_mapping['product_col']:
                products = data[column_mapping['product_col']].unique()
                if len(products) <= 100:  # Only show dropdown if not too many products
                    selected_product = st.selectbox("Product", list(products))
        
        with col2:
            st.subheader("Prediction Factors")
            st.info("This prediction is based on historical patterns in your data.")
            
            if column_mapping['amount_col']:
                avg_amount = data[column_mapping['amount_col']].mean()
                st.write(f"Average Historical Amount: ${avg_amount:.2f}")
                
                price_factor = st.slider("Price Adjustment Factor", 0.5, 2.0, 1.0, 0.1)
                
                predicted_amount = avg_amount * price_factor
                if 'quantity' in locals():
                    predicted_amount *= quantity
                
                st.metric("Predicted Revenue", f"${predicted_amount:.2f}")
        
        # Bulk prediction
        st.subheader("Bulk Revenue Prediction")
        
        if st.button("Generate Predictions for All Products"):
            if column_mapping['product_col'] and column_mapping['amount_col']:
                product_predictions = []
                
                for product in data[column_mapping['product_col']].unique()[:20]:  # Limit to 20 products
                    product_data = data[data[column_mapping['product_col']] == product]
                    avg_revenue = product_data[column_mapping['amount_col']].mean()
                    total_sales = len(product_data)
                    
                    # Simple prediction based on historical average
                    predicted_next_month = avg_revenue * max(1, total_sales / 30)  # Approximate monthly sales
                    
                    product_predictions.append({
                        'Product': product,
                        'Historical Avg': avg_revenue,
                        'Total Sales': total_sales,
                        'Predicted Monthly Revenue': predicted_next_month
                    })
                
                predictions_df = pd.DataFrame(product_predictions)
                predictions_df = predictions_df.sort_values('Predicted Monthly Revenue', ascending=False)
                
                st.dataframe(predictions_df, use_container_width=True)
                
                # Chart of predictions
                import plotly.express as px
                
                fig = px.bar(
                    predictions_df.head(10), 
                    x='Product', 
                    y='Predicted Monthly Revenue',
                    title='Top 10 Products - Predicted Monthly Revenue'
                )
                fig.update_xaxes(tickangle=45)
                st.plotly_chart(fig, use_container_width=True)
    
    elif prediction_type == "Trend Analysis":
        st.header("📊 Trend Analysis")
        
        if column_mapping['date_col'] and column_mapping['amount_col']:
            # Calculate trends
            data_copy = data.copy()
            data_copy[column_mapping['date_col']] = pd.to_datetime(data_copy[column_mapping['date_col']])
            
            # Monthly trend
            monthly_data = data_copy.groupby(data_copy[column_mapping['date_col']].dt.to_period('M'))[column_mapping['amount_col']].sum()
            
            if len(monthly_data) >= 3:
                # Calculate trend direction
                recent_months = monthly_data.tail(3)
                trend_direction = "Increasing" if recent_months.iloc[-1] > recent_months.iloc[0] else "Decreasing"
                trend_percentage = ((recent_months.iloc[-1] - recent_months.iloc[0]) / recent_months.iloc[0]) * 100
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Trend Direction", trend_direction)
                with col2:
                    st.metric("Trend Percentage", f"{trend_percentage:.1f}%")
                with col3:
                    st.metric("Recent Month Sales", f"${recent_months.iloc[-1]:,.2f}")
                
                # Trend visualization
                import plotly.graph_objects as go
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=[str(date) for date in monthly_data.index],
                    y=monthly_data.values,
                    mode='lines+markers',
                    name='Monthly Sales',
                    line=dict(color='blue', width=3)
                ))
                
                # Add trend line
                x_numeric = range(len(monthly_data))
                z = np.polyfit(x_numeric, monthly_data.values, 1)
                p = np.poly1d(z)
                
                fig.add_trace(go.Scatter(
                    x=[str(date) for date in monthly_data.index],
                    y=p(x_numeric),
                    mode='lines',
                    name='Trend Line',
                    line=dict(color='red', dash='dash')
                ))
                
                fig.update_layout(
                    title='Monthly Sales Trend Analysis',
                    xaxis_title='Month',
                    yaxis_title='Sales',
                    height=500
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Trend insights
                st.subheader("Trend Insights")
                
                if trend_percentage > 10:
                    st.success("🚀 Strong positive growth trend detected!")
                elif trend_percentage > 0:
                    st.info("📈 Positive growth trend detected.")
                elif trend_percentage > -10:
                    st.warning("📉 Slight decline in sales trend.")
                else:
                    st.error("⚠️ Significant decline in sales trend.")
                
                # Seasonal patterns
                st.subheader("Seasonal Patterns")
                
                data_copy['month'] = data_copy[column_mapping['date_col']].dt.month
                seasonal_pattern = data_copy.groupby('month')[column_mapping['amount_col']].mean()
                
                peak_month = seasonal_pattern.idxmax()
                low_month = seasonal_pattern.idxmin()
                
                month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                              'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
                
                st.write(f"**Peak Season:** {month_names[peak_month-1]} (${seasonal_pattern[peak_month]:,.2f})")
                st.write(f"**Low Season:** {month_names[low_month-1]} (${seasonal_pattern[low_month]:,.2f})")
                
            else:
                st.warning("Need at least 3 months of data for trend analysis.")
        else:
            st.error("Date and amount columns are required for trend analysis.")

if __name__ == "__main__":
    main()
