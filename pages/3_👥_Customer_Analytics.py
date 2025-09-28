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

st.set_page_config(page_title="Customer Analytics", page_icon="👥", layout="wide")

def main():
    st.title("👥 Customer Analytics & Segmentation")
    
    if st.session_state.data is None:
        st.warning("⚠️ Please upload a dataset first using the main page.")
        st.stop()
    
    data = st.session_state.data
    processor = DataProcessor()
    ml_models = MLModels()
    viz = Visualizations()
    
    # Get column mappings
    column_mapping = processor.identify_columns(data)
    
    st.sidebar.header("Customer Analytics Controls")
    
    # Analytics options
    analysis_type = st.sidebar.selectbox(
        "Select Analysis Type",
        ["Customer Segmentation", "Churn Prediction", "Customer Lifetime Value", "RFM Analysis"]
    )
    
    if analysis_type == "Customer Segmentation":
        st.header("🎯 Customer Segmentation")
        
        if column_mapping['customer_col']:
            # Prepare customer features
            customer_features = processor.prepare_customer_features(data)
            
            if customer_features is not None:
                st.subheader("Customer Feature Summary")
                st.dataframe(customer_features.head(), use_container_width=True)
                
                # Segmentation controls
                col1, col2 = st.columns(2)
                
                with col1:
                    segmentation_method = st.selectbox("Segmentation Method", ["K-Means", "DBSCAN"])
                    
                    if segmentation_method == "K-Means":
                        n_clusters = st.slider("Number of Clusters", 2, 10, 4)
                    else:
                        eps = st.slider("Epsilon", 0.1, 2.0, 0.5, 0.1)
                        min_samples = st.slider("Min Samples", 3, 20, 5)
                
                with col2:
                    # Feature selection
                    numeric_features = customer_features.select_dtypes(include=[np.number]).columns.tolist()
                    selected_features = st.multiselect(
                        "Select Features for Clustering",
                        numeric_features,
                        default=numeric_features[:3] if len(numeric_features) >= 3 else numeric_features
                    )
                
                if st.button("Perform Segmentation", type="primary"):
                    if len(selected_features) >= 2:
                        with st.spinner("Performing customer segmentation..."):
                            if segmentation_method == "K-Means":
                                segmentation_results = ml_models.perform_kmeans_clustering(
                                    customer_features, 
                                    n_clusters=n_clusters, 
                                    features=selected_features
                                )
                            else:
                                segmentation_results = ml_models.perform_dbscan_clustering(
                                    customer_features,
                                    eps=eps,
                                    min_samples=min_samples,
                                    features=selected_features
                                )
                            
                            if 'error' not in segmentation_results:
                                # Store results in session state
                                st.session_state.segmentation_results = segmentation_results
                                
                                # Display results
                                st.success("✅ Segmentation completed!")
                                
                                # Segmentation metrics
                                col1, col2, col3 = st.columns(3)
                                
                                if segmentation_method == "K-Means":
                                    with col1:
                                        st.metric("Number of Clusters", n_clusters)
                                    with col2:
                                        st.metric("Silhouette Score", f"{segmentation_results['silhouette_score']:.3f}")
                                    with col3:
                                        cluster_counts = pd.Series(segmentation_results['clusters']).value_counts()
                                        st.metric("Largest Cluster Size", cluster_counts.max())
                                else:
                                    with col1:
                                        st.metric("Number of Clusters", segmentation_results['n_clusters'])
                                    with col2:
                                        st.metric("Noise Points", segmentation_results['n_noise'])
                                    with col3:
                                        if segmentation_results['n_clusters'] > 0:
                                            cluster_counts = pd.Series(segmentation_results['clusters']).value_counts()
                                            st.metric("Largest Cluster Size", cluster_counts.max())
                                
                                # Visualization
                                st.subheader("Customer Segmentation Visualization")
                                seg_plot = viz.create_customer_segmentation_plot(
                                    segmentation_results, 
                                    selected_features
                                )
                                if seg_plot:
                                    st.plotly_chart(seg_plot, use_container_width=True)
                                
                                # Cluster analysis
                                st.subheader("Cluster Analysis")
                                
                                segmented_data = segmentation_results['data']
                                cluster_summary = segmented_data.groupby('cluster')[selected_features].mean().round(2)
                                
                                st.dataframe(cluster_summary, use_container_width=True)
                                
                                # Cluster insights
                                st.subheader("Cluster Insights")
                                
                                for cluster_id in cluster_summary.index:
                                    if cluster_id != -1:  # Skip noise points in DBSCAN
                                        cluster_data = segmented_data[segmented_data['cluster'] == cluster_id]
                                        cluster_size = len(cluster_data)
                                        
                                        with st.expander(f"Cluster {cluster_id} ({cluster_size} customers)"):
                                            col1, col2 = st.columns(2)
                                            
                                            with col1:
                                                st.write("**Cluster Characteristics:**")
                                                for feature in selected_features:
                                                    avg_value = cluster_summary.loc[cluster_id, feature]
                                                    st.write(f"• {feature}: {avg_value}")
                                            
                                            with col2:
                                                st.write("**Sample Customers:**")
                                                sample_customers = cluster_data.head(5)
                                                for idx, customer in sample_customers.iterrows():
                                                    st.write(f"• Customer: {customer.iloc[0]}")
                            else:
                                st.error(f"Segmentation failed: {segmentation_results['error']}")
                    else:
                        st.error("Please select at least 2 features for clustering.")
            else:
                st.error("Could not prepare customer features. Check if customer and amount columns are available.")
        else:
            st.error("Customer ID column not found. Customer segmentation requires customer identification.")
    
    elif analysis_type == "Churn Prediction":
        st.header("⚠️ Customer Churn Prediction")
        
        if column_mapping['customer_col'] and column_mapping['amount_col']:
            # Prepare customer features for churn analysis
            customer_features = processor.prepare_customer_features(data)
            
            if customer_features is not None:
                st.subheader("Churn Analysis Setup")
                
                # Create recency-based churn target
                if column_mapping['date_col']:
                    max_date = pd.to_datetime(data[column_mapping['date_col']]).max()
                    customer_last_purchase = data.groupby(column_mapping['customer_col'])[column_mapping['date_col']].max()
                    customer_last_purchase = pd.to_datetime(customer_last_purchase)
                    
                    recency = (max_date - customer_last_purchase).dt.days
                    churn_threshold = st.slider("Churn Threshold (days since last purchase)", 30, 365, 90)
                    
                    # Add recency to customer features
                    customer_features['recency'] = recency.values
                    customer_features['churn'] = (customer_features['recency'] > churn_threshold).astype(int)
                    
                    # Display churn statistics
                    col1, col2, col3 = st.columns(3)
                    
                    total_customers = len(customer_features)
                    churned_customers = customer_features['churn'].sum()
                    churn_rate = (churned_customers / total_customers) * 100
                    
                    with col1:
                        st.metric("Total Customers", total_customers)
                    with col2:
                        st.metric("Churned Customers", churned_customers)
                    with col3:
                        st.metric("Churn Rate", f"{churn_rate:.1f}%")
                    
                    if st.button("Train Churn Prediction Models", type="primary"):
                        with st.spinner("Training churn prediction models..."):
                            # Select features for prediction
                            numeric_features = customer_features.select_dtypes(include=[np.number]).columns.tolist()
                            features_for_prediction = [col for col in numeric_features if col not in ['churn']]
                            
                            churn_results = ml_models.churn_prediction(
                                customer_features,
                                target_col='churn',
                                features=features_for_prediction
                            )
                            
                            if 'error' not in churn_results:
                                st.success("✅ Churn prediction models trained successfully!")
                                
                                # Model performance
                                st.subheader("Model Performance")
                                churn_chart = viz.create_churn_analysis_chart(churn_results)
                                if churn_chart:
                                    st.plotly_chart(churn_chart, use_container_width=True)
                                
                                # Detailed results
                                st.subheader("Model Details")
                                
                                for model_name, model_results in churn_results['results'].items():
                                    with st.expander(f"{model_name.replace('_', ' ').title()} Results"):
                                        st.write(f"**Accuracy:** {model_results['accuracy']:.3f}")
                                        st.text("Classification Report:")
                                        st.text(model_results['classification_report'])
                                
                                # High-risk customers
                                st.subheader("High-Risk Customers")
                                
                                # Get predictions for all customers
                                best_model = max(churn_results['results'].items(), key=lambda x: x[1]['accuracy'])
                                model_name, model_info = best_model
                                
                                # Identify high-risk customers
                                high_risk_customers = customer_features[customer_features['churn'] == 1].head(10)
                                
                                if len(high_risk_customers) > 0:
                                    st.write(f"Top 10 customers at risk of churning (based on {churn_threshold} days threshold):")
                                    display_columns = [col for col in high_risk_customers.columns if col not in ['churn']]
                                    st.dataframe(high_risk_customers[display_columns], use_container_width=True)
                                else:
                                    st.info("No high-risk customers identified with current threshold.")
                            
                            else:
                                st.error(f"Churn prediction failed: {churn_results['error']}")
                else:
                    st.warning("Date column required for churn analysis.")
            else:
                st.error("Could not prepare customer features for churn analysis.")
        else:
            st.error("Customer and amount columns required for churn prediction.")
    
    elif analysis_type == "Customer Lifetime Value":
        st.header("💎 Customer Lifetime Value Analysis")
        
        if all([column_mapping['customer_col'], column_mapping['amount_col'], column_mapping['date_col']]):
            # Calculate CLV
            with st.spinner("Calculating Customer Lifetime Value..."):
                clv_data = ml_models.calculate_customer_lifetime_value(
                    data,
                    column_mapping['customer_col'],
                    column_mapping['amount_col'],
                    column_mapping['date_col']
                )
                
                if 'error' not in clv_data:
                    # CLV metrics
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Average CLV", f"${clv_data['clv'].mean():.2f}")
                    with col2:
                        st.metric("Median CLV", f"${clv_data['clv'].median():.2f}")
                    with col3:
                        st.metric("Top CLV", f"${clv_data['clv'].max():.2f}")
                    with col4:
                        high_value_customers = (clv_data['clv'] > clv_data['clv'].quantile(0.8)).sum()
                        st.metric("High-Value Customers", high_value_customers)
                    
                    # CLV distribution
                    st.subheader("CLV Distribution")
                    clv_chart = viz.create_clv_distribution_chart(clv_data)
                    if clv_chart:
                        st.plotly_chart(clv_chart, use_container_width=True)
                    
                    # Top customers by CLV
                    st.subheader("Top Customers by CLV")
                    top_clv_customers = clv_data.nlargest(20, 'clv')
                    
                    # Clean column names for display
                    display_columns = {}
                    for col in top_clv_customers.columns:
                        if '_mean' in col:
                            display_columns[col] = 'Avg Order Value'
                        elif '_sum' in col:
                            display_columns[col] = 'Total Spent'
                        elif '_count' in col:
                            display_columns[col] = 'Order Count'
                        elif col == 'clv':
                            display_columns[col] = 'CLV'
                        else:
                            display_columns[col] = col
                    
                    top_clv_display = top_clv_customers.rename(columns=display_columns)
                    st.dataframe(top_clv_display, use_container_width=True)
                    
                    # CLV segments
                    st.subheader("CLV Segmentation")
                    
                    # Create CLV segments
                    clv_quantiles = clv_data['clv'].quantile([0.25, 0.5, 0.75])
                    
                    def categorize_clv(clv_value):
                        if clv_value >= clv_quantiles[0.75]:
                            return "High Value"
                        elif clv_value >= clv_quantiles[0.5]:
                            return "Medium Value"
                        elif clv_value >= clv_quantiles[0.25]:
                            return "Low Value"
                        else:
                            return "Very Low Value"
                    
                    clv_data['clv_segment'] = clv_data['clv'].apply(categorize_clv)
                    segment_summary = clv_data['clv_segment'].value_counts()
                    
                    # Segment visualization
                    import plotly.express as px
                    
                    fig = px.pie(
                        values=segment_summary.values,
                        names=segment_summary.index,
                        title="Customer Segments by CLV"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Segment insights
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("Segment Statistics")
                        for segment in segment_summary.index:
                            segment_data = clv_data[clv_data['clv_segment'] == segment]
                            avg_clv = segment_data['clv'].mean()
                            count = len(segment_data)
                            st.write(f"**{segment}:** {count} customers (Avg CLV: ${avg_clv:.2f})")
                    
                    with col2:
                        st.subheader("CLV Insights")
                        total_clv = clv_data['clv'].sum()
                        high_value_clv = clv_data[clv_data['clv_segment'] == 'High Value']['clv'].sum()
                        high_value_contribution = (high_value_clv / total_clv) * 100
                        
                        st.write(f"• High-value customers contribute {high_value_contribution:.1f}% of total CLV")
                        st.write(f"• Average customer lifespan: {(clv_data['clv'] / clv_data.filter(regex='_sum').iloc[:, 0]).mean():.1f} purchases")
                        
                        # Recommendations
                        st.write("**Recommendations:**")
                        st.write("• Focus retention efforts on high-value customers")
                        st.write("• Develop upselling strategies for medium-value customers")
                        st.write("• Create engagement campaigns for low-value customers")
                
                else:
                    st.error(f"CLV calculation failed: {clv_data['error']}")
        else:
            st.error("Customer, amount, and date columns required for CLV analysis.")
    
    elif analysis_type == "RFM Analysis":
        st.header("📊 RFM Analysis (Recency, Frequency, Monetary)")
        
        if all([column_mapping['customer_col'], column_mapping['amount_col'], column_mapping['date_col']]):
            with st.spinner("Performing RFM Analysis..."):
                # Calculate RFM metrics
                max_date = pd.to_datetime(data[column_mapping['date_col']]).max()
                
                rfm_data = data.groupby(column_mapping['customer_col']).agg({
                    column_mapping['date_col']: lambda x: (max_date - pd.to_datetime(x).max()).days,
                    column_mapping['amount_col']: ['count', 'sum']
                }).reset_index()
                
                # Flatten column names
                rfm_data.columns = [column_mapping['customer_col'], 'Recency', 'Frequency', 'Monetary']
                
                # Calculate RFM scores
                rfm_data['R_Score'] = pd.qcut(rfm_data['Recency'].rank(method='first'), 5, labels=[5,4,3,2,1])
                rfm_data['F_Score'] = pd.qcut(rfm_data['Frequency'].rank(method='first'), 5, labels=[1,2,3,4,5])
                rfm_data['M_Score'] = pd.qcut(rfm_data['Monetary'].rank(method='first'), 5, labels=[1,2,3,4,5])
                
                # Create RFM segments
                def segment_customers(row):
                    if row['R_Score'] >= 4 and row['F_Score'] >= 4 and row['M_Score'] >= 4:
                        return 'Champions'
                    elif row['R_Score'] >= 3 and row['F_Score'] >= 3 and row['M_Score'] >= 3:
                        return 'Loyal Customers'
                    elif row['R_Score'] >= 3 and row['F_Score'] >= 2:
                        return 'Potential Loyalists'
                    elif row['R_Score'] >= 4 and row['F_Score'] <= 2:
                        return 'New Customers'
                    elif row['R_Score'] <= 2 and row['F_Score'] >= 3:
                        return 'At Risk'
                    elif row['R_Score'] <= 2 and row['F_Score'] <= 2:
                        return 'Lost Customers'
                    else:
                        return 'Others'
                
                rfm_data['Segment'] = rfm_data.apply(segment_customers, axis=1)
                
                # Display RFM summary
                st.subheader("RFM Summary Statistics")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Avg Recency (days)", f"{rfm_data['Recency'].mean():.0f}")
                with col2:
                    st.metric("Avg Frequency", f"{rfm_data['Frequency'].mean():.1f}")
                with col3:
                    st.metric("Avg Monetary", f"${rfm_data['Monetary'].mean():.2f}")
                
                # RFM segment distribution
                st.subheader("Customer Segments")
                
                segment_counts = rfm_data['Segment'].value_counts()
                
                # Segment pie chart
                import plotly.express as px
                
                fig = px.pie(
                    values=segment_counts.values,
                    names=segment_counts.index,
                    title="RFM Customer Segments Distribution"
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Segment details
                st.subheader("Segment Analysis")
                
                segment_analysis = rfm_data.groupby('Segment').agg({
                    'Recency': 'mean',
                    'Frequency': 'mean',
                    'Monetary': 'mean',
                    column_mapping['customer_col']: 'count'
                }).round(2)
                
                segment_analysis.columns = ['Avg Recency', 'Avg Frequency', 'Avg Monetary', 'Customer Count']
                st.dataframe(segment_analysis, use_container_width=True)
                
                # RFM 3D scatter plot
                st.subheader("RFM 3D Visualization")
                
                fig_3d = px.scatter_3d(
                    rfm_data,
                    x='Recency',
                    y='Frequency',
                    z='Monetary',
                    color='Segment',
                    title='RFM Analysis - 3D Customer Segmentation'
                )
                st.plotly_chart(fig_3d, use_container_width=True)
                
                # Top customers by segment
                st.subheader("Top Customers by Segment")
                
                selected_segment = st.selectbox("Select Segment", rfm_data['Segment'].unique())
                segment_customers = rfm_data[rfm_data['Segment'] == selected_segment].nlargest(10, 'Monetary')
                
                st.dataframe(segment_customers, use_container_width=True)
                
                # Segment recommendations
                st.subheader("Segment-Based Recommendations")
                
                recommendations = {
                    'Champions': '🏆 Reward them for their loyalty. Ask for reviews and referrals.',
                    'Loyal Customers': '❤️ Upsell higher value products. Engage them with loyalty programs.',
                    'Potential Loyalists': '🌟 Offer membership or loyalty programs to increase retention.',
                    'New Customers': '🎉 Provide onboarding support and special welcome offers.',
                    'At Risk': '⚠️ Send personalized emails and offers to re-engage them.',
                    'Lost Customers': '💔 Win them back with special discounts and surveys.'
                }
                
                for segment, recommendation in recommendations.items():
                    if segment in segment_counts.index:
                        count = segment_counts[segment]
                        st.write(f"**{segment} ({count} customers):** {recommendation}")
        else:
            st.error("Customer, amount, and date columns required for RFM analysis.")

if __name__ == "__main__":
    main()
