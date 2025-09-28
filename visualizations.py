import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st

class Visualizations:
    def __init__(self):
        self.color_palette = px.colors.qualitative.Set3
        
    def create_sales_trend_chart(self, data, date_col, amount_col):
        """Create sales trend visualization"""
        try:
            # Aggregate sales by date
            daily_sales = data.groupby(date_col)[amount_col].sum().reset_index()
            
            fig = px.line(
                daily_sales, 
                x=date_col, 
                y=amount_col,
                title='Sales Trend Over Time',
                labels={amount_col: 'Total Sales', date_col: 'Date'}
            )
            
            fig.update_layout(
                xaxis_title="Date",
                yaxis_title="Sales Amount",
                showlegend=False,
                height=400
            )
            
            return fig
            
        except Exception as e:
            st.error(f"Error creating sales trend chart: {str(e)}")
            return None
    
    def create_revenue_heatmap(self, data, date_col, amount_col):
        """Create revenue heatmap by month and day"""
        try:
            # Extract date components
            data_copy = data.copy()
            data_copy['month'] = pd.to_datetime(data_copy[date_col]).dt.month
            data_copy['day'] = pd.to_datetime(data_copy[date_col]).dt.day
            
            # Aggregate revenue
            heatmap_data = data_copy.groupby(['month', 'day'])[amount_col].sum().reset_index()
            heatmap_pivot = heatmap_data.pivot(index='month', columns='day', values=amount_col)
            
            fig = px.imshow(
                heatmap_pivot,
                title='Revenue Heatmap (Month vs Day)',
                labels=dict(x="Day of Month", y="Month", color="Revenue"),
                aspect="auto"
            )
            
            return fig
            
        except Exception as e:
            st.error(f"Error creating revenue heatmap: {str(e)}")
            return None
    
    def create_customer_segmentation_plot(self, clustering_results, features):
        """Create customer segmentation visualization"""
        try:
            data = clustering_results['data']
            
            if len(features) >= 2:
                fig = px.scatter(
                    data,
                    x=features[0],
                    y=features[1],
                    color='cluster',
                    title='Customer Segmentation',
                    labels={'cluster': 'Cluster'},
                    color_discrete_sequence=self.color_palette
                )
                
                fig.update_layout(height=500)
                return fig
            else:
                st.warning("Need at least 2 features for 2D visualization")
                return None
                
        except Exception as e:
            st.error(f"Error creating segmentation plot: {str(e)}")
            return None
    
    def create_forecast_chart(self, historical_data, forecast_results, method='ARIMA'):
        """Create forecasting visualization"""
        try:
            fig = go.Figure()
            
            # Historical data
            fig.add_trace(go.Scatter(
                x=historical_data.index,
                y=historical_data.values,
                mode='lines',
                name='Historical Data',
                line=dict(color='blue')
            ))
            
            # Forecast
            if 'error' not in forecast_results:
                forecast_dates = forecast_results['forecast_dates']
                forecast_values = forecast_results['forecast']
                
                fig.add_trace(go.Scatter(
                    x=forecast_dates,
                    y=forecast_values,
                    mode='lines',
                    name=f'{method} Forecast',
                    line=dict(color='red', dash='dash')
                ))
                
                # Confidence intervals for ARIMA
                if method == 'ARIMA' and 'confidence_intervals' in forecast_results:
                    conf_int = forecast_results['confidence_intervals']
                    
                    fig.add_trace(go.Scatter(
                        x=forecast_dates,
                        y=conf_int.iloc[:, 0],
                        mode='lines',
                        line=dict(width=0),
                        showlegend=False
                    ))
                    
                    fig.add_trace(go.Scatter(
                        x=forecast_dates,
                        y=conf_int.iloc[:, 1],
                        mode='lines',
                        fill='tonexty',
                        fillcolor='rgba(255,0,0,0.2)',
                        line=dict(width=0),
                        name='Confidence Interval'
                    ))
            
            fig.update_layout(
                title=f'{method} Sales Forecast',
                xaxis_title='Date',
                yaxis_title='Sales',
                height=500
            )
            
            return fig
            
        except Exception as e:
            st.error(f"Error creating forecast chart: {str(e)}")
            return None
    
    def create_product_performance_chart(self, data, product_col, amount_col, top_n=10):
        """Create product performance visualization"""
        try:
            # Top products by revenue
            product_revenue = data.groupby(product_col)[amount_col].sum().sort_values(ascending=False).head(top_n)
            
            fig = px.bar(
                x=product_revenue.values,
                y=product_revenue.index,
                orientation='h',
                title=f'Top {top_n} Products by Revenue',
                labels={'x': 'Total Revenue', 'y': 'Product'}
            )
            
            fig.update_layout(height=500)
            return fig
            
        except Exception as e:
            st.error(f"Error creating product performance chart: {str(e)}")
            return None
    
    def create_customer_distribution_chart(self, data, customer_col, amount_col):
        """Create customer distribution visualization"""
        try:
            # Customer revenue distribution
            customer_revenue = data.groupby(customer_col)[amount_col].sum()
            
            fig = px.histogram(
                x=customer_revenue.values,
                nbins=50,
                title='Customer Revenue Distribution',
                labels={'x': 'Revenue per Customer', 'y': 'Number of Customers'}
            )
            
            fig.update_layout(height=400)
            return fig
            
        except Exception as e:
            st.error(f"Error creating customer distribution chart: {str(e)}")
            return None
    
    def create_seasonal_analysis_chart(self, data, date_col, amount_col):
        """Create seasonal analysis visualization"""
        try:
            data_copy = data.copy()
            data_copy['month'] = pd.to_datetime(data_copy[date_col]).dt.month
            data_copy['quarter'] = pd.to_datetime(data_copy[date_col]).dt.quarter
            data_copy['weekday'] = pd.to_datetime(data_copy[date_col]).dt.day_name()
            
            # Create subplots
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=['Monthly Sales', 'Quarterly Sales', 'Weekday Sales', 'Daily Trend'],
                specs=[[{"type": "bar"}, {"type": "bar"}],
                       [{"type": "bar"}, {"type": "scatter"}]]
            )
            
            # Monthly sales
            monthly_sales = data_copy.groupby('month')[amount_col].sum()
            fig.add_trace(
                go.Bar(x=monthly_sales.index, y=monthly_sales.values, name='Monthly'),
                row=1, col=1
            )
            
            # Quarterly sales
            quarterly_sales = data_copy.groupby('quarter')[amount_col].sum()
            fig.add_trace(
                go.Bar(x=quarterly_sales.index, y=quarterly_sales.values, name='Quarterly'),
                row=1, col=2
            )
            
            # Weekday sales
            weekday_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            weekday_sales = data_copy.groupby('weekday')[amount_col].sum().reindex(weekday_order)
            fig.add_trace(
                go.Bar(x=weekday_sales.index, y=weekday_sales.values, name='Weekday'),
                row=2, col=1
            )
            
            # Daily trend
            daily_sales = data_copy.groupby(date_col)[amount_col].sum()
            fig.add_trace(
                go.Scatter(x=daily_sales.index, y=daily_sales.values, mode='lines', name='Daily'),
                row=2, col=2
            )
            
            fig.update_layout(height=700, title_text="Seasonal Sales Analysis", showlegend=False)
            return fig
            
        except Exception as e:
            st.error(f"Error creating seasonal analysis chart: {str(e)}")
            return None
    
    def create_churn_analysis_chart(self, churn_results):
        """Create churn analysis visualization"""
        try:
            if 'error' in churn_results:
                st.error(churn_results['error'])
                return None
            
            results = churn_results['results']
            
            # Model comparison
            model_names = list(results.keys())
            accuracies = [results[model]['accuracy'] for model in model_names]
            
            fig = px.bar(
                x=model_names,
                y=accuracies,
                title='Churn Prediction Model Comparison',
                labels={'x': 'Model', 'y': 'Accuracy'},
                text=accuracies
            )
            
            fig.update_traces(texttemplate='%{text:.3f}', textposition='outside')
            fig.update_layout(height=400)
            
            return fig
            
        except Exception as e:
            st.error(f"Error creating churn analysis chart: {str(e)}")
            return None
    
    def create_clv_distribution_chart(self, clv_data):
        """Create Customer Lifetime Value distribution chart"""
        try:
            if 'error' in clv_data:
                st.error(clv_data['error'])
                return None
            
            fig = px.histogram(
                x=clv_data['clv'],
                nbins=50,
                title='Customer Lifetime Value Distribution',
                labels={'x': 'Customer Lifetime Value', 'y': 'Number of Customers'}
            )
            
            # Add mean line
            mean_clv = clv_data['clv'].mean()
            fig.add_vline(x=mean_clv, line_dash="dash", line_color="red", 
                         annotation_text=f"Mean CLV: ${mean_clv:.2f}")
            
            fig.update_layout(height=400)
            return fig
            
        except Exception as e:
            st.error(f"Error creating CLV distribution chart: {str(e)}")
            return None
