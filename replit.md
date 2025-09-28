# E-commerce ML Analytics Platform

## Overview

An interactive Streamlit-based analytics platform that provides comprehensive machine learning capabilities for e-commerce data analysis. The platform offers data processing, visualization, customer segmentation, sales forecasting, recommendation systems, and real-time predictions through a multi-page web interface.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Framework**: Streamlit with multi-page application structure
- **UI Design**: Custom CSS styling with gradient themes and glassmorphism effects
- **Page Structure**: Modular page-based architecture with 5 main sections:
  - Dashboard (📊)
  - Predictions (🔮) 
  - Customer Analytics (👥)
  - Recommendations (💡)
  - Live Forecasting (📈)
- **State Management**: Streamlit session state for data persistence across pages

### Backend Architecture
- **Core Components**:
  - `DataProcessor`: Handles data ingestion, cleaning, and preprocessing with automatic column detection
  - `MLModels`: Implements machine learning algorithms including clustering, regression, and time series forecasting
  - `Visualizations`: Creates interactive charts using Plotly and static plots with Matplotlib/Seaborn
  - `PredictionEngine`: Manages real-time predictions and model inference

### Data Processing Design
- **Auto-Detection**: Intelligent column mapping for dates, amounts, customers, and products
- **Feature Engineering**: Automated creation of customer features for segmentation and analysis
- **Time Series Processing**: Specialized handling for temporal data analysis and forecasting

### Machine Learning Architecture
- **Clustering**: K-Means and DBSCAN for customer segmentation
- **Regression**: Linear and Random Forest models for sales prediction
- **Time Series**: ARIMA and Exponential Smoothing for forecasting
- **Preprocessing**: StandardScaler for feature normalization
- **Model Persistence**: Support for saving/loading trained models

### Visualization Framework
- **Interactive Charts**: Plotly Express/Graph Objects for dynamic visualizations
- **Chart Types**: Line plots, heatmaps, scatter plots, bar charts, and custom analytics displays
- **Color Schemes**: Consistent color palette using Plotly's qualitative sets

## External Dependencies

### Core ML Libraries
- **scikit-learn**: Machine learning algorithms, preprocessing, and model evaluation
- **statsmodels**: Statistical modeling and time series analysis (ARIMA, Exponential Smoothing)
- **numpy**: Numerical computing and array operations
- **pandas**: Data manipulation and analysis

### Visualization Libraries
- **plotly**: Interactive plotting and dashboard visualizations
- **matplotlib**: Static plotting capabilities
- **seaborn**: Statistical data visualization

### Web Framework
- **streamlit**: Web application framework and UI components

### Model Persistence
- **joblib**: Model serialization and deserialization
- **pickle**: Alternative serialization for model storage

### Data Processing
- **datetime**: Date and time handling for temporal analysis
- **warnings**: Error handling and warning suppression