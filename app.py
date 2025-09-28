import streamlit as st
import pandas as pd
import numpy as np
from data_processor import DataProcessor
from ml_models import MLModels
from visualizations import Visualizations

# Configure page
st.set_page_config(
    page_title="E-commerce ML Analytics Platform",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'processed_data' not in st.session_state:
    st.session_state.processed_data = None
if 'models' not in st.session_state:
    st.session_state.models = {}

def main():
    st.title("🛒 E-commerce ML Analytics Platform")
    st.markdown("### Upload your e-commerce dataset to begin analysis")
    
    # Sidebar for navigation and data upload
    with st.sidebar:
        st.header("📁 Data Upload")
        
        # File upload with drag and drop
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type="csv",
            help="Upload your e-commerce dataset (CSV format)",
            key="file_uploader"
        )
        
        if uploaded_file is not None:
            try:
                # Load and process data
                data = pd.read_csv(uploaded_file)
                st.session_state.data = data
                
                # Initialize data processor
                processor = DataProcessor()
                st.session_state.processed_data = processor.preprocess_data(data)
                
                st.success(f"✅ Data loaded successfully!")
                st.info(f"📊 Dataset shape: {data.shape}")
                
                # Display basic info
                st.subheader("Dataset Info")
                st.write(f"**Rows:** {data.shape[0]}")
                st.write(f"**Columns:** {data.shape[1]}")
                
                # Show column names
                st.subheader("Columns")
                for col in data.columns:
                    st.write(f"• {col}")
                
            except Exception as e:
                st.error(f"❌ Error loading file: {str(e)}")
    
    # Main content area
    if st.session_state.data is not None:
        data = st.session_state.data
        
        # Quick overview
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Records", f"{data.shape[0]:,}")
        
        with col2:
            st.metric("Features", f"{data.shape[1]}")
        
        with col3:
            if 'revenue' in data.columns or 'total' in data.columns or 'price' in data.columns:
                revenue_col = next((col for col in ['revenue', 'total', 'price', 'amount'] if col in data.columns), None)
                if revenue_col:
                    total_revenue = data[revenue_col].sum()
                    st.metric("Total Revenue", f"${total_revenue:,.2f}")
            else:
                st.metric("Data Quality", "✅ Good")
        
        with col4:
            if 'date' in data.columns or 'timestamp' in data.columns or 'order_date' in data.columns:
                date_col = next((col for col in ['date', 'timestamp', 'order_date', 'created_at'] if col in data.columns), None)
                if date_col:
                    try:
                        date_range = pd.to_datetime(data[date_col])
                        days = (date_range.max() - date_range.min()).days
                        st.metric("Date Range", f"{days} days")
                    except:
                        st.metric("Status", "📊 Ready")
            else:
                st.metric("Status", "📊 Ready")
        
        # Data preview
        st.subheader("📋 Data Preview")
        st.dataframe(data.head(10), use_container_width=True)
        
        # Quick statistics
        st.subheader("📈 Quick Statistics")
        
        # Select numeric columns for statistics
        numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()
        
        if numeric_columns:
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Numeric Column Statistics**")
                st.dataframe(data[numeric_columns].describe(), use_container_width=True)
            
            with col2:
                st.write("**Missing Values**")
                missing_data = data.isnull().sum()
                missing_df = pd.DataFrame({
                    'Column': missing_data.index,
                    'Missing Count': missing_data.values,
                    'Missing %': (missing_data.values / len(data) * 100).round(2)
                })
                st.dataframe(missing_df[missing_df['Missing Count'] > 0], use_container_width=True)
        
        # Navigation instructions
        st.info("🧭 **Next Steps:** Use the sidebar navigation to explore different analytics modules!")
        
    else:
        # Welcome screen
        st.markdown("""
        ## Welcome to the E-commerce ML Analytics Platform! 🚀
        
        This platform provides comprehensive machine learning analytics for e-commerce data including:
        
        ### 📊 **Analytics Features**
        - **Sales Forecasting**: Time series prediction using ARIMA and Linear Regression
        - **Customer Segmentation**: K-Means and DBSCAN clustering analysis
        - **Churn Prediction**: Identify customers likely to leave
        - **Recommendation Engine**: Collaborative filtering for product recommendations
        - **Interactive Dashboards**: Real-time visualizations and insights
        
        ### 🔥 **Key Capabilities**
        - Drag-and-drop CSV upload
        - Real-time predictions
        - Interactive visualizations with Plotly
        - Customer lifetime value analysis
        - Sales trend analysis and heatmaps
        - Live forecasting interface
        
        ### 📁 **Expected Data Format**
        Your CSV should contain e-commerce data with columns like:
        - Customer information (customer_id, age, location)
        - Transaction data (order_date, amount, quantity)
        - Product details (product_id, category, price)
        - Any other relevant e-commerce metrics
        
        **👈 Upload your CSV file using the sidebar to get started!**
        """)

if __name__ == "__main__":
    main()
