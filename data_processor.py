import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import streamlit as st

class DataProcessor:
    def __init__(self):
        self.processed_data = None
        self.date_columns = ['date', 'timestamp', 'order_date', 'created_at', 'purchase_date']
        self.amount_columns = ['amount', 'revenue', 'total', 'price', 'value', 'sales']
        self.customer_columns = ['customer_id', 'user_id', 'customer', 'client_id']
        self.product_columns = ['product_id', 'item_id', 'product', 'sku']
        
    def identify_columns(self, data):
        """Automatically identify key columns in the dataset"""
        column_mapping = {
            'date_col': None,
            'amount_col': None,
            'customer_col': None,
            'product_col': None,
            'quantity_col': None,
            'category_col': None
        }
        
        columns_lower = [col.lower() for col in data.columns]
        
        # Find date column
        for col in self.date_columns:
            if col in columns_lower:
                column_mapping['date_col'] = data.columns[columns_lower.index(col)]
                break
        
        # Find amount column
        for col in self.amount_columns:
            if col in columns_lower:
                column_mapping['amount_col'] = data.columns[columns_lower.index(col)]
                break
        
        # Find customer column
        for col in self.customer_columns:
            if col in columns_lower:
                column_mapping['customer_col'] = data.columns[columns_lower.index(col)]
                break
        
        # Find product column
        for col in self.product_columns:
            if col in columns_lower:
                column_mapping['product_col'] = data.columns[columns_lower.index(col)]
                break
        
        # Find quantity column
        quantity_keywords = ['quantity', 'qty', 'count', 'units']
        for col in quantity_keywords:
            if col in columns_lower:
                column_mapping['quantity_col'] = data.columns[columns_lower.index(col)]
                break
        
        # Find category column
        category_keywords = ['category', 'type', 'department', 'section', 'group']
        for col in category_keywords:
            if col in columns_lower:
                column_mapping['category_col'] = data.columns[columns_lower.index(col)]
                break
        
        return column_mapping
    
    def preprocess_data(self, data):
        """Preprocess the uploaded data for ML analysis"""
        try:
            processed_data = data.copy()
            column_mapping = self.identify_columns(data)
            
            # Handle date columns
            if column_mapping['date_col']:
                try:
                    processed_data[column_mapping['date_col']] = pd.to_datetime(processed_data[column_mapping['date_col']])
                    processed_data['year'] = processed_data[column_mapping['date_col']].dt.year
                    processed_data['month'] = processed_data[column_mapping['date_col']].dt.month
                    processed_data['day'] = processed_data[column_mapping['date_col']].dt.day
                    processed_data['weekday'] = processed_data[column_mapping['date_col']].dt.dayofweek
                    processed_data['quarter'] = processed_data[column_mapping['date_col']].dt.quarter
                except:
                    st.warning("Could not parse date column. Using raw data.")
            
            # Handle missing values
            numeric_columns = processed_data.select_dtypes(include=[np.number]).columns
            processed_data[numeric_columns] = processed_data[numeric_columns].fillna(processed_data[numeric_columns].median())
            
            # Handle categorical columns
            categorical_columns = processed_data.select_dtypes(include=['object']).columns
            for col in categorical_columns:
                if col != column_mapping['date_col']:  # Don't fill date columns
                    processed_data[col] = processed_data[col].fillna('Unknown')
            
            # Create additional features if possible
            if column_mapping['amount_col'] and column_mapping['quantity_col']:
                try:
                    processed_data['unit_price'] = processed_data[column_mapping['amount_col']] / processed_data[column_mapping['quantity_col']]
                    processed_data['unit_price'] = processed_data['unit_price'].replace([np.inf, -np.inf], 0)
                except:
                    pass
            
            # Store column mapping for later use
            self.column_mapping = column_mapping
            self.processed_data = processed_data
            
            return processed_data
            
        except Exception as e:
            st.error(f"Error preprocessing data: {str(e)}")
            return data
    
    def create_time_series_data(self, data, date_col, value_col, freq='D'):
        """Create time series data for forecasting"""
        try:
            if date_col and value_col:
                ts_data = data.groupby(pd.Grouper(key=date_col, freq=freq))[value_col].sum().reset_index()
                ts_data = ts_data.set_index(date_col)
                return ts_data
            return None
        except Exception as e:
            st.error(f"Error creating time series data: {str(e)}")
            return None
    
    def prepare_customer_features(self, data):
        """Prepare features for customer segmentation"""
        try:
            column_mapping = self.identify_columns(data)
            
            if not column_mapping['customer_col']:
                return None
            
            # Calculate RFM features if possible
            customer_features = data.groupby(column_mapping['customer_col']).agg({
                column_mapping['amount_col']: ['sum', 'mean', 'count'] if column_mapping['amount_col'] else None,
                column_mapping['date_col']: ['min', 'max'] if column_mapping['date_col'] else None
            }).reset_index()
            
            # Flatten column names
            customer_features.columns = ['_'.join(col).strip() if col[1] else col[0] for col in customer_features.columns.values]
            
            # Calculate recency if date column exists
            if column_mapping['date_col']:
                try:
                    max_date = data[column_mapping['date_col']].max()
                    customer_features['recency'] = (max_date - customer_features[f"{column_mapping['date_col']}_max"]).dt.days
                except:
                    pass
            
            return customer_features
            
        except Exception as e:
            st.error(f"Error preparing customer features: {str(e)}")
            return None
    
    def get_column_mapping(self):
        """Get the identified column mapping"""
        return getattr(self, 'column_mapping', {})
