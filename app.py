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

# Custom CSS for better UI
st.markdown("""
<style>
    .main {
        padding-top: 2rem;
    }
    .stTitle {
        color: #1f77b4;
        text-align: center;
        font-size: 3rem !important;
        font-weight: 700;
        margin-bottom: 2rem;
        background: linear-gradient(90deg, #1f77b4, #ff7f0e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin: 0.5rem;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
        border: 1px solid rgba(255, 255, 255, 0.18);
    }
    .welcome-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 20px;
        color: white;
        text-align: center;
        margin: 2rem 0;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37);
    }
    .feature-card {
        background: white;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 4px 15px 0 rgba(31, 38, 135, 0.2);
        border-left: 4px solid #667eea;
        transition: transform 0.3s ease;
    }
    .feature-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 25px 0 rgba(31, 38, 135, 0.3);
    }
    .sidebar .sidebar-content {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    .upload-box {
        border: 3px dashed #667eea;
        border-radius: 15px;
        padding: 2rem;
        text-align: center;
        background: rgba(102, 126, 234, 0.05);
        margin: 1rem 0;
    }
    .success-box {
        background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%);
        padding: 1rem;
        border-radius: 10px;
        color: #155724;
        margin: 1rem 0;
    }
    .info-box {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        border-left: 4px solid #17a2b8;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'processed_data' not in st.session_state:
    st.session_state.processed_data = None
if 'models' not in st.session_state:
    st.session_state.models = {}

def main():
    # Header with gradient background
    st.markdown("""
    <div class="welcome-header">
        <h1 style="margin: 0; font-size: 2.5rem;">🛒 E-commerce ML Analytics Platform</h1>
        <p style="margin: 0.5rem 0 0 0; font-size: 1.2rem; opacity: 0.9;">Transform your e-commerce data into actionable insights</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar for navigation and data upload
    with st.sidebar:
        st.markdown("""
        <div style="text-align: center; padding: 1rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    border-radius: 15px; color: white; margin-bottom: 1rem;">
            <h2 style="margin: 0; color: white;">📁 Data Upload</h2>
            <p style="margin: 0.5rem 0 0 0; opacity: 0.9;">Upload your CSV file to start analyzing</p>
        </div>
        """, unsafe_allow_html=True)
        
        # File upload with enhanced styling
        st.markdown('<div class="upload-box">', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type="csv",
            help="Upload your e-commerce dataset (CSV format)",
            key="file_uploader",
            label_visibility="collapsed"
        )
        st.markdown('</div>', unsafe_allow_html=True)
        
        if uploaded_file is not None:
            try:
                # Load and process data
                data = pd.read_csv(uploaded_file)
                st.session_state.data = data
                
                # Initialize data processor
                processor = DataProcessor()
                st.session_state.processed_data = processor.preprocess_data(data)
                
                st.markdown("""
                <div class="success-box">
                    <h3 style="margin: 0;">✅ Data loaded successfully!</h3>
                    <p style="margin: 0.5rem 0 0 0;">📊 Dataset shape: {}</p>
                </div>
                """.format(data.shape), unsafe_allow_html=True)
                
                # Display basic info with enhanced styling
                st.markdown("""
                <div class="info-box">
                    <h3 style="margin: 0 0 1rem 0; color: #495057;">📊 Dataset Information</h3>
                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem;">
                        <div>
                            <strong>📈 Rows:</strong> {:,}
                        </div>
                        <div>
                            <strong>📋 Columns:</strong> {}
                        </div>
                    </div>
                </div>
                """.format(data.shape[0], data.shape[1]), unsafe_allow_html=True)
                
                # Show column names with better styling
                st.markdown("### 📝 Column Names")
                cols_per_row = 3
                col_groups = [data.columns[i:i+cols_per_row] for i in range(0, len(data.columns), cols_per_row)]
                
                for col_group in col_groups:
                    cols = st.columns(len(col_group))
                    for i, col in enumerate(col_group):
                        with cols[i]:
                            st.markdown(f"""
                            <div style="background: #f8f9fa; padding: 0.5rem; border-radius: 8px; 
                                        border-left: 3px solid #667eea; margin: 0.2rem 0;">
                                <strong>{col}</strong>
                            </div>
                            """, unsafe_allow_html=True)
                
            except Exception as e:
                st.error(f"❌ Error loading file: {str(e)}")
    
    # Main content area
    if st.session_state.data is not None:
        data = st.session_state.data
        
        # Enhanced metrics display
        st.markdown("### 📊 Dataset Overview")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3 style="margin: 0; font-size: 2rem;">📈</h3>
                <h2 style="margin: 0.5rem 0;">{data.shape[0]:,}</h2>
                <p style="margin: 0; opacity: 0.8;">Total Records</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <h3 style="margin: 0; font-size: 2rem;">📋</h3>
                <h2 style="margin: 0.5rem 0;">{data.shape[1]}</h2>
                <p style="margin: 0; opacity: 0.8;">Features</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            if 'revenue' in data.columns or 'total' in data.columns or 'price' in data.columns:
                revenue_col = next((col for col in ['revenue', 'total', 'price', 'amount'] if col in data.columns), None)
                if revenue_col:
                    total_revenue = data[revenue_col].sum()
                    st.markdown(f"""
                    <div class="metric-card">
                        <h3 style="margin: 0; font-size: 2rem;">💰</h3>
                        <h2 style="margin: 0.5rem 0;">${total_revenue:,.0f}</h2>
                        <p style="margin: 0; opacity: 0.8;">Total Revenue</p>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="metric-card">
                    <h3 style="margin: 0; font-size: 2rem;">✅</h3>
                    <h2 style="margin: 0.5rem 0;">Good</h2>
                    <p style="margin: 0; opacity: 0.8;">Data Quality</p>
                </div>
                """, unsafe_allow_html=True)
        
        with col4:
            if 'date' in data.columns or 'timestamp' in data.columns or 'order_date' in data.columns:
                date_col = next((col for col in ['date', 'timestamp', 'order_date', 'created_at'] if col in data.columns), None)
                if date_col:
                    try:
                        date_range = pd.to_datetime(data[date_col])
                        days = (date_range.max() - date_range.min()).days
                        st.markdown(f"""
                        <div class="metric-card">
                            <h3 style="margin: 0; font-size: 2rem;">📅</h3>
                            <h2 style="margin: 0.5rem 0;">{days}</h2>
                            <p style="margin: 0; opacity: 0.8;">Days Range</p>
                        </div>
                        """, unsafe_allow_html=True)
                    except:
                        st.markdown(f"""
                        <div class="metric-card">
                            <h3 style="margin: 0; font-size: 2rem;">📊</h3>
                            <h2 style="margin: 0.5rem 0;">Ready</h2>
                            <p style="margin: 0; opacity: 0.8;">Status</p>
                        </div>
                        """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="metric-card">
                    <h3 style="margin: 0; font-size: 2rem;">📊</h3>
                    <h2 style="margin: 0.5rem 0;">Ready</h2>
                    <p style="margin: 0; opacity: 0.8;">Status</p>
                </div>
                """, unsafe_allow_html=True)
        
        # Enhanced data preview
        st.markdown("### 📋 Data Preview")
        st.markdown("""
        <div style="background: white; padding: 1rem; border-radius: 15px; 
                    box-shadow: 0 4px 15px 0 rgba(31, 38, 135, 0.1); margin: 1rem 0;">
        """, unsafe_allow_html=True)
        st.dataframe(data.head(10), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Enhanced statistics section
        st.markdown("### 📈 Quick Statistics")
        
        # Select numeric columns for statistics
        numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()
        
        if numeric_columns:
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("""
                <div class="feature-card">
                    <h4 style="margin: 0 0 1rem 0; color: #495057;">📊 Numeric Column Statistics</h4>
                </div>
                """, unsafe_allow_html=True)
                st.dataframe(data[numeric_columns].describe(), use_container_width=True)
            
            with col2:
                st.markdown("""
                <div class="feature-card">
                    <h4 style="margin: 0 0 1rem 0; color: #495057;">🔍 Missing Values Analysis</h4>
                </div>
                """, unsafe_allow_html=True)
                missing_data = data.isnull().sum()
                missing_df = pd.DataFrame({
                    'Column': missing_data.index,
                    'Missing Count': missing_data.values,
                    'Missing %': (missing_data.values / len(data) * 100).round(2)
                })
                if len(missing_df[missing_df['Missing Count'] > 0]) > 0:
                    st.dataframe(missing_df[missing_df['Missing Count'] > 0], use_container_width=True)
                else:
                    st.success("✅ No missing values found!")
        
        # Enhanced navigation instructions
        st.markdown("""
        <div class="info-box">
            <h3 style="margin: 0 0 1rem 0;">🧭 Next Steps</h3>
            <p style="margin: 0;">Use the sidebar navigation to explore different analytics modules and start generating insights!</p>
            <ul style="margin: 0.5rem 0 0 1rem;">
                <li>📊 <strong>Dashboard:</strong> View sales trends and product performance</li>
                <li>🔮 <strong>Predictions:</strong> Generate sales forecasts and revenue predictions</li>
                <li>👥 <strong>Customer Analytics:</strong> Analyze customer segments and behavior</li>
                <li>💡 <strong>Recommendations:</strong> Build recommendation systems</li>
                <li>📈 <strong>Live Forecasting:</strong> Real-time predictions and analytics</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
    else:
        # Enhanced welcome screen
        st.markdown("""
        <div style="text-align: center; margin: 2rem 0;">
            <h1 style="font-size: 3rem; margin-bottom: 1rem;">🚀 Welcome to the Future of E-commerce Analytics!</h1>
            <p style="font-size: 1.3rem; color: #666; margin-bottom: 2rem;">Transform your raw e-commerce data into powerful business insights with cutting-edge machine learning</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Features grid
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            <div class="feature-card">
                <h3 style="color: #667eea; margin: 0 0 1rem 0;">📊 Advanced Analytics Features</h3>
                <ul style="margin: 0; padding-left: 1.5rem;">
                    <li><strong>Sales Forecasting:</strong> ARIMA & Linear Regression models</li>
                    <li><strong>Customer Segmentation:</strong> K-Means & DBSCAN clustering</li>
                    <li><strong>Churn Prediction:</strong> Identify at-risk customers</li>
                    <li><strong>Recommendation Engine:</strong> Collaborative filtering</li>
                    <li><strong>Interactive Dashboards:</strong> Real-time visualizations</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="feature-card">
                <h3 style="color: #667eea; margin: 0 0 1rem 0;">📁 Data Requirements</h3>
                <p style="margin: 0 0 1rem 0;">Your CSV should include e-commerce data with:</p>
                <ul style="margin: 0; padding-left: 1.5rem;">
                    <li><strong>Customer info:</strong> customer_id, demographics</li>
                    <li><strong>Transactions:</strong> order_date, amount, quantity</li>
                    <li><strong>Products:</strong> product_id, category, price</li>
                    <li><strong>Optional:</strong> Any other relevant metrics</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="feature-card">
                <h3 style="color: #667eea; margin: 0 0 1rem 0;">🔥 Key Capabilities</h3>
                <ul style="margin: 0; padding-left: 1.5rem;">
                    <li><strong>Drag-and-drop:</strong> Easy CSV file upload</li>
                    <li><strong>Real-time predictions:</strong> Instant forecasting</li>
                    <li><strong>Interactive visualizations:</strong> Plotly charts</li>
                    <li><strong>Customer lifetime value:</strong> CLV analysis</li>
                    <li><strong>Market basket analysis:</strong> Product associations</li>
                    <li><strong>Live forecasting:</strong> Dynamic predictions</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="feature-card">
                <h3 style="color: #667eea; margin: 0 0 1rem 0;">🎯 Getting Started</h3>
                <ol style="margin: 0; padding-left: 1.5rem;">
                    <li><strong>Upload</strong> your e-commerce CSV file</li>
                    <li><strong>Explore</strong> the automatically generated overview</li>
                    <li><strong>Navigate</strong> to different analytics modules</li>
                    <li><strong>Generate</strong> insights and predictions</li>
                    <li><strong>Export</strong> results for business use</li>
                </ol>
            </div>
            """, unsafe_allow_html=True)
        
        # Call to action
        st.markdown("""
        <div style="text-align: center; margin: 3rem 0 2rem 0;">
            <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                        padding: 2rem; border-radius: 20px; color: white;">
                <h2 style="margin: 0 0 1rem 0;">Ready to Transform Your Data? 🚀</h2>
                <p style="margin: 0; font-size: 1.2rem; opacity: 0.9;">
                    👈 Upload your CSV file using the sidebar to begin your analytics journey!
                </p>
            </div>
        </div>
        """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
