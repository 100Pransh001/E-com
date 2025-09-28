import streamlit as st
import pandas as pd
import numpy as np
import sys
import os
from datetime import datetime, timedelta
import plotly.graph_objects as go
import plotly.express as px

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_processor import DataProcessor
from ml_models import MLModels
from visualizations import Visualizations
from prediction_engine import PredictionEngine

st.set_page_config(page_title="Live Forecasting", page_icon="📈", layout="wide")

def main():
    st.title("📈 Live Forecasting & Real-time Predictions")
    
    if st.session_state.data is None:
        st.warning("⚠️ Please upload a dataset first using the main page.")
        st.stop()
    
    data = st.session_state.data
    processor = DataProcessor()
    ml_models = MLModels()
    viz = Visualizations()
    prediction_engine = PredictionEngine()
    
    # Get column mappings
    column_mapping = processor.identify_columns(data)
    
    st.sidebar.header("Live Forecasting Controls")
    
    # Forecasting options
    forecast_type = st.sidebar.selectbox(
        "Select Forecasting Type",
        ["Sales Prediction", "Demand Forecasting", "Revenue Estimation", "Customer Behavior", "Product Performance"]
    )
    
    if forecast_type == "Sales Prediction":
        st.header("💰 Real-time Sales Prediction")
        
        st.subheader("📊 Input Parameters for Prediction")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Time-based Inputs:**")
            
            prediction_date = st.date_input(
                "Prediction Date",
                value=datetime.now().date(),
                min_value=datetime.now().date()
            )
            
            # Extract date features
            prediction_datetime = pd.to_datetime(prediction_date)
            month = prediction_datetime.month
            day = prediction_datetime.day
            weekday = prediction_datetime.weekday()
            quarter = prediction_datetime.quarter
            
            st.write(f"**Extracted Features:**")
            st.write(f"• Month: {month}")
            st.write(f"• Day: {day}")
            st.write(f"• Weekday: {weekday} ({'Mon,Tue,Wed,Thu,Fri,Sat,Sun'.split(',')[weekday]})")
            st.write(f"• Quarter: Q{quarter}")
            
            # Seasonal adjustments
            seasonal_factor = st.slider("Seasonal Adjustment Factor", 0.5, 2.0, 1.0, 0.1)
            
        with col2:
            st.write("**Business Inputs:**")
            
            # Marketing spend
            marketing_spend = st.number_input("Marketing Spend ($)", min_value=0.0, value=1000.0, step=100.0)
            
            # Promotion factor
            promotion_active = st.checkbox("Active Promotion")
            promotion_discount = st.slider("Promotion Discount (%)", 0, 50, 10) if promotion_active else 0
            
            # External factors
            external_factor = st.selectbox("External Market Condition", ["Normal", "High Demand", "Low Demand", "Holiday Season"])
            
            external_multiplier = {
                "Normal": 1.0,
                "High Demand": 1.3,
                "Low Demand": 0.7,
                "Holiday Season": 1.5
            }[external_factor]
            
            # Product category if available
            if column_mapping['category_col']:
                categories = data[column_mapping['category_col']].unique()
                selected_category = st.selectbox("Product Category", categories)
            
        # Real-time prediction
        if st.button("🔮 Generate Live Prediction", type="primary"):
            with st.spinner("Generating real-time prediction..."):
                
                # Calculate base prediction using historical data
                if column_mapping['date_col'] and column_mapping['amount_col']:
                    # Get historical average for the same period
                    data_copy = data.copy()
                    data_copy[column_mapping['date_col']] = pd.to_datetime(data_copy[column_mapping['date_col']])
                    
                    # Same month/day historical average
                    same_month_data = data_copy[data_copy[column_mapping['date_col']].dt.month == month]
                    same_weekday_data = data_copy[data_copy[column_mapping['date_col']].dt.weekday == weekday]
                    
                    base_prediction = same_month_data[column_mapping['amount_col']].mean()
                    weekday_avg = same_weekday_data[column_mapping['amount_col']].mean()
                    
                    if pd.isna(base_prediction):
                        base_prediction = data[column_mapping['amount_col']].mean()
                    if pd.isna(weekday_avg):
                        weekday_avg = data[column_mapping['amount_col']].mean()
                    
                    # Apply adjustments
                    adjusted_prediction = base_prediction
                    
                    # Seasonal adjustment
                    adjusted_prediction *= seasonal_factor
                    
                    # Marketing impact (assume 0.1% increase per $100 spent)
                    marketing_impact = 1 + (marketing_spend * 0.001)
                    adjusted_prediction *= marketing_impact
                    
                    # Promotion impact
                    if promotion_active:
                        promotion_impact = 1 + (promotion_discount * 0.02)  # 2% increase per 1% discount
                        adjusted_prediction *= promotion_impact
                    
                    # External factor impact
                    adjusted_prediction *= external_multiplier
                    
                    # Weekday adjustment
                    weekday_factor = weekday_avg / base_prediction if base_prediction > 0 else 1
                    adjusted_prediction *= weekday_factor
                    
                    # Display results
                    st.success("✅ Prediction Generated!")
                    
                    # Main prediction display
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric(
                            "Predicted Sales",
                            f"${adjusted_prediction:,.2f}",
                            delta=f"${adjusted_prediction - base_prediction:,.2f}"
                        )
                    
                    with col2:
                        confidence_level = "High" if abs(adjusted_prediction - base_prediction) / base_prediction < 0.2 else "Medium"
                        st.metric("Confidence Level", confidence_level)
                    
                    with col3:
                        vs_historical = ((adjusted_prediction - base_prediction) / base_prediction) * 100
                        st.metric("vs Historical Avg", f"{vs_historical:+.1f}%")
                    
                    # Prediction breakdown
                    st.subheader("🔍 Prediction Breakdown")
                    
                    breakdown_data = {
                        "Factor": ["Base Historical", "Seasonal Adjustment", "Marketing Impact", 
                                 "Promotion Effect", "External Conditions", "Day-of-Week"],
                        "Value": [base_prediction, base_prediction * seasonal_factor, 
                                base_prediction * marketing_impact, 
                                base_prediction * (promotion_impact if promotion_active else 1),
                                base_prediction * external_multiplier, 
                                base_prediction * weekday_factor],
                        "Impact": [0, (seasonal_factor - 1) * 100, (marketing_impact - 1) * 100,
                                 (promotion_impact - 1) * 100 if promotion_active else 0,
                                 (external_multiplier - 1) * 100, (weekday_factor - 1) * 100]
                    }
                    
                    breakdown_df = pd.DataFrame(breakdown_data)
                    breakdown_df["Impact"] = breakdown_df["Impact"].round(1)
                    breakdown_df["Value"] = breakdown_df["Value"].round(2)
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.dataframe(breakdown_df, use_container_width=True)
                    
                    with col2:
                        # Impact visualization
                        fig = px.bar(
                            breakdown_df[1:],  # Exclude base historical
                            x="Factor",
                            y="Impact",
                            title="Impact of Each Factor (%)",
                            color="Impact",
                            color_continuous_scale="RdYlGn"
                        )
                        fig.update_xaxes(tickangle=45)
                        st.plotly_chart(fig, use_container_width=True)
                    
                    # Scenario analysis
                    st.subheader("📈 Scenario Analysis")
                    
                    scenarios = {
                        "Conservative": adjusted_prediction * 0.85,
                        "Most Likely": adjusted_prediction,
                        "Optimistic": adjusted_prediction * 1.15
                    }
                    
                    scenario_col1, scenario_col2, scenario_col3 = st.columns(3)
                    
                    with scenario_col1:
                        st.metric("Conservative Scenario", f"${scenarios['Conservative']:,.2f}", "15% lower")
                    with scenario_col2:
                        st.metric("Most Likely Scenario", f"${scenarios['Most Likely']:,.2f}", "Base prediction")
                    with scenario_col3:
                        st.metric("Optimistic Scenario", f"${scenarios['Optimistic']:,.2f}", "15% higher")
                    
                else:
                    st.error("Date and amount columns required for sales prediction.")
    
    elif forecast_type == "Demand Forecasting":
        st.header("📦 Product Demand Forecasting")
        
        if column_mapping['product_col']:
            col1, col2 = st.columns(2)
            
            with col1:
                # Product selection
                products = data[column_mapping['product_col']].unique()
                if len(products) <= 100:
                    selected_product = st.selectbox("Select Product", products)
                else:
                    # Search functionality for large product lists
                    search_term = st.text_input("Search Product (type to filter)")
                    if search_term:
                        filtered_products = [p for p in products if search_term.lower() in str(p).lower()]
                        selected_product = st.selectbox("Select Product", filtered_products) if filtered_products else None
                    else:
                        selected_product = st.selectbox("Select Product", products[:50])  # Show first 50
                
                forecast_period = st.selectbox("Forecast Period", ["Next 7 days", "Next 30 days", "Next 90 days"])
                
                days_map = {"Next 7 days": 7, "Next 30 days": 30, "Next 90 days": 90}
                forecast_days = days_map[forecast_period]
            
            with col2:
                st.write("**Demand Factors:**")
                
                inventory_level = st.number_input("Current Inventory Level", min_value=0, value=100)
                lead_time = st.number_input("Lead Time (days)", min_value=1, value=7)
                
                price_change = st.slider("Price Change (%)", -50, 50, 0)
                competitor_factor = st.selectbox("Competitor Activity", ["Low", "Normal", "High"])
                
                competitor_impact = {"Low": 1.1, "Normal": 1.0, "High": 0.9}[competitor_factor]
            
            if selected_product and st.button("🔮 Forecast Demand", type="primary"):
                with st.spinner("Forecasting product demand..."):
                    
                    # Get historical demand for the product
                    product_data = data[data[column_mapping['product_col']] == selected_product]
                    
                    if len(product_data) > 0:
                        # Calculate historical demand patterns
                        if column_mapping['date_col']:
                            daily_demand = product_data.groupby(
                                pd.to_datetime(product_data[column_mapping['date_col']]).dt.date
                            ).size()
                            
                            avg_daily_demand = daily_demand.mean()
                            demand_std = daily_demand.std()
                            
                            if pd.isna(avg_daily_demand):
                                avg_daily_demand = len(product_data) / 30  # Rough estimate
                            if pd.isna(demand_std):
                                demand_std = avg_daily_demand * 0.3
                        else:
                            avg_daily_demand = len(product_data) / 30
                            demand_std = avg_daily_demand * 0.3
                        
                        # Apply adjustments
                        adjusted_demand = avg_daily_demand
                        
                        # Price elasticity (simple model)
                        if price_change != 0:
                            price_elasticity = -1.5  # Assume elastic demand
                            demand_change = price_elasticity * (price_change / 100)
                            adjusted_demand *= (1 + demand_change)
                        
                        # Competitor impact
                        adjusted_demand *= competitor_impact
                        
                        # Generate forecast
                        forecast_dates = [datetime.now().date() + timedelta(days=i) for i in range(1, forecast_days + 1)]
                        
                        # Add some randomness for realistic forecasting
                        np.random.seed(42)
                        daily_forecasts = []
                        
                        for i in range(forecast_days):
                            # Add trend and seasonality
                            trend_factor = 1 + (i * 0.001)  # Slight upward trend
                            seasonal_factor = 1 + 0.1 * np.sin(2 * np.pi * i / 7)  # Weekly seasonality
                            random_factor = np.random.normal(1, 0.1)  # Random variation
                            
                            daily_forecast = adjusted_demand * trend_factor * seasonal_factor * random_factor
                            daily_forecasts.append(max(0, daily_forecast))  # Ensure non-negative
                        
                        # Display results
                        st.success("✅ Demand Forecast Generated!")
                        
                        # Key metrics
                        total_forecast = sum(daily_forecasts)
                        
                        col1, col2, col3, col4 = st.columns(4)
                        
                        with col1:
                            st.metric("Total Forecasted Demand", f"{total_forecast:.0f} units")
                        with col2:
                            st.metric("Average Daily Demand", f"{np.mean(daily_forecasts):.1f} units")
                        with col3:
                            st.metric("Peak Day Demand", f"{max(daily_forecasts):.0f} units")
                        with col4:
                            reorder_point = lead_time * np.mean(daily_forecasts) + 2 * demand_std
                            st.metric("Suggested Reorder Point", f"{reorder_point:.0f} units")
                        
                        # Forecast visualization
                        st.subheader("📊 Demand Forecast Chart")
                        
                        fig = go.Figure()
                        
                        # Forecast line
                        fig.add_trace(go.Scatter(
                            x=forecast_dates,
                            y=daily_forecasts,
                            mode='lines+markers',
                            name='Forecasted Demand',
                            line=dict(color='blue', width=2)
                        ))
                        
                        # Add confidence bands
                        upper_bound = [d + demand_std for d in daily_forecasts]
                        lower_bound = [max(0, d - demand_std) for d in daily_forecasts]
                        
                        fig.add_trace(go.Scatter(
                            x=forecast_dates,
                            y=upper_bound,
                            mode='lines',
                            line=dict(width=0),
                            showlegend=False
                        ))
                        
                        fig.add_trace(go.Scatter(
                            x=forecast_dates,
                            y=lower_bound,
                            mode='lines',
                            fill='tonexty',
                            fillcolor='rgba(0,100,80,0.2)',
                            line=dict(width=0),
                            name='Confidence Interval'
                        ))
                        
                        # Add current inventory level line
                        fig.add_hline(
                            y=inventory_level,
                            line_dash="dash",
                            line_color="red",
                            annotation_text=f"Current Inventory: {inventory_level}"
                        )
                        
                        fig.update_layout(
                            title=f"Demand Forecast for {selected_product}",
                            xaxis_title="Date",
                            yaxis_title="Demand (units)",
                            height=500
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Inventory insights
                        st.subheader("📦 Inventory Insights")
                        
                        cumulative_demand = np.cumsum(daily_forecasts)
                        stockout_day = None
                        
                        for i, cum_demand in enumerate(cumulative_demand):
                            if cum_demand > inventory_level:
                                stockout_day = i + 1
                                break
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            if stockout_day:
                                st.warning(f"⚠️ Potential stockout in {stockout_day} days")
                                st.write(f"Recommended reorder date: {(datetime.now() + timedelta(days=max(1, stockout_day - lead_time))).date()}")
                            else:
                                st.success("✅ Inventory sufficient for forecast period")
                            
                            st.write(f"**Total demand over {forecast_days} days:** {total_forecast:.0f} units")
                            st.write(f"**Current inventory covers:** {inventory_level / np.mean(daily_forecasts):.1f} days")
                        
                        with col2:
                            # Detailed forecast table
                            forecast_df = pd.DataFrame({
                                'Date': forecast_dates,
                                'Forecasted Demand': [f"{d:.1f}" for d in daily_forecasts],
                                'Cumulative Demand': [f"{d:.1f}" for d in cumulative_demand],
                                'Remaining Inventory': [f"{max(0, inventory_level - d):.1f}" for d in cumulative_demand]
                            })
                            
                            st.write("**Detailed Forecast:**")
                            st.dataframe(forecast_df.head(14), use_container_width=True)  # Show first 2 weeks
                    
                    else:
                        st.error("No historical data found for the selected product.")
        else:
            st.error("Product column required for demand forecasting.")
    
    elif forecast_type == "Revenue Estimation":
        st.header("💵 Real-time Revenue Estimation")
        
        st.subheader("🎯 Revenue Projection Parameters")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Business Metrics:**")
            
            target_customers = st.number_input("Target Customer Reach", min_value=1, value=1000)
            conversion_rate = st.slider("Expected Conversion Rate (%)", 1.0, 20.0, 5.0, 0.5)
            
            if column_mapping['amount_col']:
                historical_aov = data[column_mapping['amount_col']].mean()
                avg_order_value = st.number_input(
                    "Average Order Value ($)", 
                    min_value=1.0, 
                    value=float(historical_aov) if not pd.isna(historical_aov) else 50.0,
                    step=1.0
                )
            else:
                avg_order_value = st.number_input("Average Order Value ($)", min_value=1.0, value=50.0, step=1.0)
            
            repeat_purchase_rate = st.slider("Repeat Purchase Rate (%)", 0.0, 50.0, 20.0, 1.0)
        
        with col2:
            st.write("**Time & Campaign Settings:**")
            
            campaign_duration = st.selectbox("Campaign Duration", ["1 week", "1 month", "3 months", "6 months", "1 year"])
            
            duration_days = {
                "1 week": 7, "1 month": 30, "3 months": 90, 
                "6 months": 180, "1 year": 365
            }[campaign_duration]
            
            customer_acquisition_cost = st.number_input("Customer Acquisition Cost ($)", min_value=0.0, value=25.0, step=1.0)
            operational_cost_rate = st.slider("Operational Cost Rate (%)", 5.0, 50.0, 20.0, 1.0)
            
            growth_rate = st.slider("Weekly Growth Rate (%)", -10.0, 20.0, 2.0, 0.5)
        
        if st.button("💰 Calculate Revenue Projection", type="primary"):
            with st.spinner("Calculating revenue projections..."):
                
                # Calculate weekly projections
                weeks = max(1, duration_days // 7)
                weekly_projections = []
                
                current_customers = target_customers
                
                for week in range(weeks):
                    # Apply growth
                    if week > 0:
                        current_customers *= (1 + growth_rate / 100)
                    
                    # Calculate conversions
                    new_customers = current_customers * (conversion_rate / 100)
                    repeat_customers = new_customers * (repeat_purchase_rate / 100) if week > 0 else 0
                    
                    total_customers = new_customers + repeat_customers
                    
                    # Calculate revenue
                    gross_revenue = total_customers * avg_order_value
                    acquisition_costs = new_customers * customer_acquisition_cost
                    operational_costs = gross_revenue * (operational_cost_rate / 100)
                    
                    net_revenue = gross_revenue - acquisition_costs - operational_costs
                    
                    weekly_projections.append({
                        'Week': week + 1,
                        'New Customers': new_customers,
                        'Repeat Customers': repeat_customers,
                        'Total Customers': total_customers,
                        'Gross Revenue': gross_revenue,
                        'Acquisition Costs': acquisition_costs,
                        'Operational Costs': operational_costs,
                        'Net Revenue': net_revenue
                    })
                
                # Display results
                st.success("✅ Revenue Projection Complete!")
                
                # Summary metrics
                total_gross_revenue = sum([w['Gross Revenue'] for w in weekly_projections])
                total_net_revenue = sum([w['Net Revenue'] for w in weekly_projections])
                total_customers_acquired = sum([w['New Customers'] for w in weekly_projections])
                total_costs = sum([w['Acquisition Costs'] + w['Operational Costs'] for w in weekly_projections])
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Total Gross Revenue", f"${total_gross_revenue:,.2f}")
                with col2:
                    st.metric("Total Net Revenue", f"${total_net_revenue:,.2f}")
                with col3:
                    st.metric("Total Customers", f"{total_customers_acquired:,.0f}")
                with col4:
                    roi = ((total_net_revenue / total_costs) * 100) if total_costs > 0 else 0
                    st.metric("ROI", f"{roi:.1f}%")
                
                # Revenue trend chart
                st.subheader("📈 Revenue Projection Over Time")
                
                projection_df = pd.DataFrame(weekly_projections)
                
                fig = go.Figure()
                
                fig.add_trace(go.Scatter(
                    x=projection_df['Week'],
                    y=projection_df['Gross Revenue'],
                    mode='lines+markers',
                    name='Gross Revenue',
                    line=dict(color='green', width=3)
                ))
                
                fig.add_trace(go.Scatter(
                    x=projection_df['Week'],
                    y=projection_df['Net Revenue'],
                    mode='lines+markers',
                    name='Net Revenue',
                    line=dict(color='blue', width=3)
                ))
                
                fig.add_trace(go.Scatter(
                    x=projection_df['Week'],
                    y=projection_df['Acquisition Costs'] + projection_df['Operational Costs'],
                    mode='lines+markers',
                    name='Total Costs',
                    line=dict(color='red', width=2, dash='dash')
                ))
                
                fig.update_layout(
                    title="Revenue and Cost Projections by Week",
                    xaxis_title="Week",
                    yaxis_title="Amount ($)",
                    height=500
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Detailed breakdown
                st.subheader("📊 Weekly Breakdown")
                
                # Format the dataframe for display
                display_df = projection_df.copy()
                for col in ['New Customers', 'Repeat Customers', 'Total Customers']:
                    display_df[col] = display_df[col].round(0).astype(int)
                
                for col in ['Gross Revenue', 'Acquisition Costs', 'Operational Costs', 'Net Revenue']:
                    display_df[col] = display_df[col].round(2)
                
                st.dataframe(display_df, use_container_width=True)
                
                # Break-even analysis
                st.subheader("⚖️ Break-even Analysis")
                
                cumulative_revenue = np.cumsum(projection_df['Net Revenue'])
                break_even_week = None
                
                for i, cum_rev in enumerate(cumulative_revenue):
                    if cum_rev > 0:
                        break_even_week = i + 1
                        break
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if break_even_week:
                        st.success(f"✅ Break-even achieved in Week {break_even_week}")
                    else:
                        st.warning("⚠️ Break-even not achieved in projection period")
                    
                    st.write(f"**Customer Lifetime Value:** ${avg_order_value * (1 + repeat_purchase_rate/100):.2f}")
                    st.write(f"**Customer Acquisition Cost:** ${customer_acquisition_cost:.2f}")
                    
                    ltv_cac_ratio = (avg_order_value * (1 + repeat_purchase_rate/100)) / customer_acquisition_cost
                    st.write(f"**LTV:CAC Ratio:** {ltv_cac_ratio:.2f}")
                
                with col2:
                    # Sensitivity analysis
                    st.write("**Sensitivity Analysis:**")
                    
                    # Show impact of 10% changes
                    base_net = total_net_revenue
                    
                    scenarios = {
                        "Conversion Rate +10%": base_net * 1.1,
                        "Conversion Rate -10%": base_net * 0.9,
                        "AOV +10%": base_net * 1.1,
                        "AOV -10%": base_net * 0.9,
                        "CAC +10%": base_net - (total_customers_acquired * customer_acquisition_cost * 0.1),
                        "CAC -10%": base_net + (total_customers_acquired * customer_acquisition_cost * 0.1)
                    }
                    
                    for scenario, value in scenarios.items():
                        change = ((value - base_net) / base_net) * 100
                        st.write(f"• {scenario}: {change:+.1f}%")
    
    elif forecast_type == "Customer Behavior":
        st.header("👤 Customer Behavior Prediction")
        
        if column_mapping['customer_col']:
            st.subheader("🎯 Customer Behavior Analysis")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Customer Segmentation Prediction:**")
                
                # Input customer characteristics
                recency_days = st.number_input("Days Since Last Purchase", min_value=0, value=30)
                frequency = st.number_input("Purchase Frequency (last 12 months)", min_value=0, value=5)
                
                if column_mapping['amount_col']:
                    historical_avg = data[column_mapping['amount_col']].mean()
                    monetary_value = st.number_input(
                        "Total Monetary Value ($)", 
                        min_value=0.0, 
                        value=float(historical_avg * 5) if not pd.isna(historical_avg) else 250.0
                    )
                else:
                    monetary_value = st.number_input("Total Monetary Value ($)", min_value=0.0, value=250.0)
                
                customer_age_days = st.number_input("Customer Age (days since first purchase)", min_value=1, value=365)
            
            with col2:
                st.write("**Behavioral Indicators:**")
                
                email_engagement = st.slider("Email Engagement Rate (%)", 0, 100, 25)
                website_visits = st.number_input("Website Visits (last 30 days)", min_value=0, value=5)
                support_tickets = st.number_input("Support Tickets (last 6 months)", min_value=0, value=1)
                social_engagement = st.slider("Social Media Engagement Level", 1, 5, 3)
            
            if st.button("🔮 Predict Customer Behavior", type="primary"):
                with st.spinner("Analyzing customer behavior..."):
                    
                    # Calculate behavior scores
                    
                    # Churn Risk Score (0-100, higher = more risk)
                    churn_score = 0
                    
                    # Recency impact (higher recency = higher churn risk)
                    if recency_days > 90:
                        churn_score += 40
                    elif recency_days > 60:
                        churn_score += 25
                    elif recency_days > 30:
                        churn_score += 15
                    
                    # Frequency impact (lower frequency = higher churn risk)
                    if frequency < 2:
                        churn_score += 30
                    elif frequency < 5:
                        churn_score += 15
                    
                    # Engagement impact
                    if email_engagement < 10:
                        churn_score += 20
                    elif email_engagement < 25:
                        churn_score += 10
                    
                    if website_visits < 2:
                        churn_score += 15
                    
                    if support_tickets > 3:
                        churn_score += 10
                    
                    churn_score = min(100, churn_score)  # Cap at 100
                    
                    # Customer Value Score (0-100, higher = more valuable)
                    value_score = 0
                    
                    # Monetary value (normalized)
                    if monetary_value > 1000:
                        value_score += 40
                    elif monetary_value > 500:
                        value_score += 25
                    elif monetary_value > 200:
                        value_score += 15
                    
                    # Frequency value
                    if frequency > 10:
                        value_score += 30
                    elif frequency > 5:
                        value_score += 20
                    elif frequency > 2:
                        value_score += 10
                    
                    # Engagement value
                    if email_engagement > 50:
                        value_score += 20
                    elif email_engagement > 25:
                        value_score += 10
                    
                    if social_engagement >= 4:
                        value_score += 10
                    
                    value_score = min(100, value_score)  # Cap at 100
                    
                    # Customer Segment Prediction
                    if churn_score < 30 and value_score > 60:
                        segment = "Champions"
                        segment_color = "🏆"
                    elif churn_score < 40 and value_score > 40:
                        segment = "Loyal Customers"
                        segment_color = "❤️"
                    elif churn_score < 50 and value_score > 30:
                        segment = "Potential Loyalists"
                        segment_color = "🌟"
                    elif churn_score > 70:
                        segment = "At Risk"
                        segment_color = "⚠️"
                    elif churn_score > 50:
                        segment = "Need Attention"
                        segment_color = "🔔"
                    else:
                        segment = "New/Developing"
                        segment_color = "🌱"
                    
                    # Display results
                    st.success("✅ Customer Behavior Analysis Complete!")
                    
                    # Main metrics
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Churn Risk Score", f"{churn_score}/100", 
                                delta="High Risk" if churn_score > 60 else "Low Risk")
                    with col2:
                        st.metric("Customer Value Score", f"{value_score}/100",
                                delta="High Value" if value_score > 60 else "Standard")
                    with col3:
                        st.metric("Predicted Segment", f"{segment_color} {segment}")
                    
                    # Detailed analysis
                    st.subheader("📊 Detailed Behavior Analysis")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Churn risk breakdown
                        st.write("**Churn Risk Factors:**")
                        
                        risk_factors = []
                        if recency_days > 60:
                            risk_factors.append(f"• Long recency: {recency_days} days")
                        if frequency < 3:
                            risk_factors.append(f"• Low frequency: {frequency} purchases")
                        if email_engagement < 25:
                            risk_factors.append(f"• Low email engagement: {email_engagement}%")
                        if website_visits < 3:
                            risk_factors.append(f"• Low website activity: {website_visits} visits")
                        if support_tickets > 2:
                            risk_factors.append(f"• High support needs: {support_tickets} tickets")
                        
                        if risk_factors:
                            for factor in risk_factors:
                                st.write(factor)
                        else:
                            st.write("• No major risk factors identified")
                    
                    with col2:
                        # Value drivers
                        st.write("**Value Drivers:**")
                        
                        value_drivers = []
                        if monetary_value > 500:
                            value_drivers.append(f"• High spending: ${monetary_value:,.2f}")
                        if frequency > 5:
                            value_drivers.append(f"• High frequency: {frequency} purchases")
                        if email_engagement > 40:
                            value_drivers.append(f"• High engagement: {email_engagement}%")
                        if social_engagement >= 4:
                            value_drivers.append(f"• Active socially: {social_engagement}/5")
                        if customer_age_days > 365:
                            value_drivers.append(f"• Long-term customer: {customer_age_days//365} years")
                        
                        if value_drivers:
                            for driver in value_drivers:
                                st.write(driver)
                        else:
                            st.write("• Standard value profile")
                    
                    # Recommendations
                    st.subheader("💡 Personalized Recommendations")
                    
                    recommendations = {
                        "Champions": [
                            "🎁 Offer exclusive products and early access",
                            "📝 Request reviews and referrals",
                            "🏅 Implement VIP loyalty program",
                            "📞 Personal account management"
                        ],
                        "Loyal Customers": [
                            "⬆️ Upsell complementary products",
                            "🎯 Cross-sell based on purchase history",
                            "💎 Loyalty points and rewards",
                            "📧 Personalized email campaigns"
                        ],
                        "Potential Loyalists": [
                            "🔄 Increase purchase frequency campaigns",
                            "📱 App engagement programs",
                            "🎁 Small surprise gifts",
                            "📊 Product education content"
                        ],
                        "At Risk": [
                            "🚨 Immediate intervention required",
                            "📞 Personal outreach call",
                            "💰 Win-back discount offers",
                            "❓ Survey to understand issues"
                        ],
                        "Need Attention": [
                            "📧 Re-engagement email series",
                            "🎯 Targeted promotions",
                            "📱 Push notification campaigns",
                            "🔍 Analyze barriers to purchase"
                        ],
                        "New/Developing": [
                            "🎉 Welcome series and onboarding",
                            "📚 Educational content sharing",
                            "🎁 First-purchase incentives",
                            "🤝 Build relationship gradually"
                        ]
                    }
                    
                    segment_recommendations = recommendations.get(segment, [])
                    
                    for rec in segment_recommendations:
                        st.write(rec)
                    
                    # Behavior prediction chart
                    st.subheader("📈 Behavior Score Visualization")
                    
                    behavior_data = {
                        "Metric": ["Churn Risk", "Customer Value", "Engagement Level", "Loyalty Score"],
                        "Score": [churn_score, value_score, email_engagement, 100 - churn_score],
                        "Benchmark": [30, 50, 40, 70]  # Industry benchmarks
                    }
                    
                    behavior_df = pd.DataFrame(behavior_data)
                    
                    fig = go.Figure()
                    
                    fig.add_trace(go.Bar(
                        x=behavior_df["Metric"],
                        y=behavior_df["Score"],
                        name="Customer Score",
                        marker_color='lightblue'
                    ))
                    
                    fig.add_trace(go.Bar(
                        x=behavior_df["Metric"],
                        y=behavior_df["Benchmark"],
                        name="Benchmark",
                        marker_color='orange',
                        opacity=0.7
                    ))
                    
                    fig.update_layout(
                        title="Customer Behavior Scores vs Benchmarks",
                        xaxis_title="Metrics",
                        yaxis_title="Score (0-100)",
                        barmode='group',
                        height=400
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.error("Customer column required for customer behavior prediction.")
    
    elif forecast_type == "Product Performance":
        st.header("📦 Product Performance Forecasting")
        
        if column_mapping['product_col']:
            st.subheader("🎯 Product Performance Analysis")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Product selection
                products = data[column_mapping['product_col']].unique()
                
                if len(products) <= 50:
                    selected_products = st.multiselect("Select Products to Analyze", products, default=products[:5])
                else:
                    st.write("**Top Products by Sales Volume:**")
                    if column_mapping['amount_col']:
                        top_products = data.groupby(column_mapping['product_col'])[column_mapping['amount_col']].sum().nlargest(20).index.tolist()
                    else:
                        top_products = data[column_mapping['product_col']].value_counts().head(20).index.tolist()
                    
                    selected_products = st.multiselect("Select Products to Analyze", top_products, default=top_products[:5])
                
                analysis_period = st.selectbox("Analysis Period", ["Next 30 days", "Next 60 days", "Next 90 days"])
                period_days = {"Next 30 days": 30, "Next 60 days": 60, "Next 90 days": 90}[analysis_period]
            
            with col2:
                st.write("**Market Conditions:**")
                
                market_growth = st.slider("Expected Market Growth (%)", -20, 50, 5)
                competitive_pressure = st.selectbox("Competitive Pressure", ["Low", "Medium", "High"])
                
                pressure_factor = {"Low": 1.1, "Medium": 1.0, "High": 0.9}[competitive_pressure]
                
                seasonal_adjustment = st.slider("Seasonal Factor", 0.5, 2.0, 1.0, 0.1)
                inventory_constraint = st.checkbox("Consider Inventory Constraints")
            
            if selected_products and st.button("📈 Forecast Product Performance", type="primary"):
                with st.spinner("Forecasting product performance..."):
                    
                    performance_results = []
                    
                    for product in selected_products:
                        product_data = data[data[column_mapping['product_col']] == product]
                        
                        # Calculate historical metrics
                        historical_volume = len(product_data)
                        
                        if column_mapping['amount_col']:
                            historical_revenue = product_data[column_mapping['amount_col']].sum()
                            avg_price = product_data[column_mapping['amount_col']].mean()
                        else:
                            historical_revenue = historical_volume * 50  # Assume $50 average
                            avg_price = 50
                        
                        if column_mapping['date_col']:
                            # Calculate daily average
                            date_range = pd.to_datetime(product_data[column_mapping['date_col']])
                            days_in_data = (date_range.max() - date_range.min()).days
                            daily_volume = historical_volume / max(1, days_in_data)
                        else:
                            daily_volume = historical_volume / 30  # Assume 30 days
                        
                        # Apply forecasting factors
                        forecasted_daily_volume = daily_volume
                        forecasted_daily_volume *= (1 + market_growth / 100)
                        forecasted_daily_volume *= pressure_factor
                        forecasted_daily_volume *= seasonal_adjustment
                        
                        # Calculate period forecast
                        period_volume = forecasted_daily_volume * period_days
                        period_revenue = period_volume * avg_price
                        
                        # Performance metrics
                        growth_rate = ((forecasted_daily_volume - daily_volume) / daily_volume) * 100
                        
                        # Market share estimation (simplified)
                        total_market_volume = sum([len(data[data[column_mapping['product_col']] == p]) for p in products])
                        market_share = (historical_volume / total_market_volume) * 100
                        
                        performance_results.append({
                            'Product': product,
                            'Historical Daily Volume': daily_volume,
                            'Forecasted Daily Volume': forecasted_daily_volume,
                            'Period Volume Forecast': period_volume,
                            'Period Revenue Forecast': period_revenue,
                            'Growth Rate (%)': growth_rate,
                            'Market Share (%)': market_share,
                            'Avg Price': avg_price
                        })
                    
                    # Display results
                    st.success("✅ Product Performance Forecast Complete!")
                    
                    # Summary metrics
                    total_forecasted_revenue = sum([r['Period Revenue Forecast'] for r in performance_results])
                    total_forecasted_volume = sum([r['Period Volume Forecast'] for r in performance_results])
                    avg_growth_rate = np.mean([r['Growth Rate (%)'] for r in performance_results])
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Total Forecasted Revenue", f"${total_forecasted_revenue:,.2f}")
                    with col2:
                        st.metric("Total Forecasted Volume", f"{total_forecasted_volume:,.0f} units")
                    with col3:
                        st.metric("Average Growth Rate", f"{avg_growth_rate:+.1f}%")
                    
                    # Performance comparison chart
                    st.subheader("📊 Product Performance Comparison")
                    
                    performance_df = pd.DataFrame(performance_results)
                    
                    # Create comparison chart
                    fig = go.Figure()
                    
                    fig.add_trace(go.Bar(
                        x=performance_df['Product'],
                        y=performance_df['Period Revenue Forecast'],
                        name='Forecasted Revenue',
                        marker_color='lightblue',
                        yaxis='y'
                    ))
                    
                    fig.add_trace(go.Scatter(
                        x=performance_df['Product'],
                        y=performance_df['Growth Rate (%)'],
                        mode='markers+lines',
                        name='Growth Rate (%)',
                        marker=dict(color='red', size=10),
                        yaxis='y2'
                    ))
                    
                    fig.update_layout(
                        title=f"Product Performance Forecast - {analysis_period}",
                        xaxis_title="Products",
                        yaxis=dict(title="Revenue ($)", side="left"),
                        yaxis2=dict(title="Growth Rate (%)", side="right", overlaying="y"),
                        height=500
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Detailed performance table
                    st.subheader("📋 Detailed Performance Forecast")
                    
                    # Format the dataframe for display
                    display_df = performance_df.copy()
                    
                    for col in ['Historical Daily Volume', 'Forecasted Daily Volume', 'Period Volume Forecast']:
                        display_df[col] = display_df[col].round(1)
                    
                    for col in ['Period Revenue Forecast', 'Avg Price']:
                        display_df[col] = display_df[col].round(2)
                    
                    for col in ['Growth Rate (%)', 'Market Share (%)']:
                        display_df[col] = display_df[col].round(1)
                    
                    st.dataframe(display_df, use_container_width=True)
                    
                    # Product insights and recommendations
                    st.subheader("💡 Product Insights & Recommendations")
                    
                    # Identify top performers
                    top_revenue_product = performance_df.loc[performance_df['Period Revenue Forecast'].idxmax()]
                    top_growth_product = performance_df.loc[performance_df['Growth Rate (%)'].idxmax()]
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**Top Performers:**")
                        st.write(f"🏆 **Highest Revenue:** {top_revenue_product['Product']}")
                        st.write(f"   Forecasted: ${top_revenue_product['Period Revenue Forecast']:,.2f}")
                        
                        st.write(f"📈 **Highest Growth:** {top_growth_product['Product']}")
                        st.write(f"   Growth Rate: {top_growth_product['Growth Rate (%)']:+.1f}%")
                        
                        # Identify products needing attention
                        declining_products = performance_df[performance_df['Growth Rate (%)'] < -5]
                        if len(declining_products) > 0:
                            st.write(f"⚠️ **Declining Products:** {len(declining_products)} products showing decline")
                    
                    with col2:
                        st.write("**Strategic Recommendations:**")
                        
                        for _, product in performance_df.iterrows():
                            product_name = product['Product']
                            growth = product['Growth Rate (%)']
                            market_share = product['Market Share (%)']
                            
                            if growth > 10:
                                st.write(f"• **{product_name}**: 🚀 Invest in scaling (High growth)")
                            elif growth > 0:
                                st.write(f"• **{product_name}**: 📈 Maintain current strategy")
                            elif growth > -10:
                                st.write(f"• **{product_name}**: 🔧 Optimize marketing/pricing")
                            else:
                                st.write(f"• **{product_name}**: ⚠️ Review product strategy")
                    
                    # Risk analysis
                    st.subheader("⚠️ Risk Analysis")
                    
                    risk_factors = []
                    
                    if competitive_pressure == "High":
                        risk_factors.append("High competitive pressure may impact forecasts")
                    
                    if market_growth < 0:
                        risk_factors.append("Negative market growth expected")
                    
                    declining_count = len(performance_df[performance_df['Growth Rate (%)'] < 0])
                    if declining_count > len(performance_df) * 0.5:
                        risk_factors.append(f"More than 50% of products showing decline")
                    
                    if seasonal_adjustment < 0.8:
                        risk_factors.append("Negative seasonal factors applied")
                    
                    if risk_factors:
                        for risk in risk_factors:
                            st.warning(f"⚠️ {risk}")
                    else:
                        st.success("✅ No major risk factors identified")
        
        else:
            st.error("Product column required for product performance forecasting.")

if __name__ == "__main__":
    main()
