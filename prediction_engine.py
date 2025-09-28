import pandas as pd
import numpy as np
import streamlit as st
from ml_models import MLModels
import joblib
import pickle

class PredictionEngine:
    def __init__(self):
        self.ml_models = MLModels()
        self.trained_models = {}
        
    def predict_sales(self, model_type, input_features, historical_data=None):
        """Make sales predictions based on model type"""
        try:
            if model_type == 'linear_regression' and 'linear_regression' in self.ml_models.models:
                model = self.ml_models.models['linear_regression']
                prediction = model.predict([[input_features]])
                return {'prediction': prediction[0], 'confidence': 'High'}
            
            elif model_type == 'arima' and historical_data is not None:
                # Use ARIMA for time series prediction
                forecast_result = self.ml_models.arima_forecast(historical_data, periods=1)
                if 'error' not in forecast_result:
                    return {
                        'prediction': forecast_result['forecast'][0] if hasattr(forecast_result['forecast'], '__getitem__') else forecast_result['forecast'],
                        'confidence': 'Medium'
                    }
            
            return {'error': 'Model not available or insufficient data'}
            
        except Exception as e:
            return {'error': str(e)}
    
    def predict_customer_segment(self, customer_features):
        """Predict customer segment for new customer"""
        try:
            if 'kmeans' in self.ml_models.models and 'kmeans' in self.ml_models.scalers:
                model = self.ml_models.models['kmeans']
                scaler = self.ml_models.scalers['kmeans']
                
                # Scale features
                scaled_features = scaler.transform([customer_features])
                
                # Predict cluster
                cluster = model.predict(scaled_features)[0]
                
                # Get cluster center
                cluster_center = model.cluster_centers_[cluster]
                
                return {
                    'cluster': int(cluster),
                    'cluster_center': cluster_center.tolist(),
                    'confidence': 'High'
                }
            
            return {'error': 'Clustering model not available'}
            
        except Exception as e:
            return {'error': str(e)}
    
    def predict_churn(self, customer_features):
        """Predict customer churn probability"""
        try:
            if 'churn_models' in self.ml_models.models and 'churn' in self.ml_models.scalers:
                models = self.ml_models.models['churn_models']
                scaler = self.ml_models.scalers['churn']
                
                # Scale features
                scaled_features = scaler.transform([customer_features])
                
                predictions = {}
                for model_name, model in models.items():
                    if hasattr(model, 'predict_proba'):
                        churn_prob = model.predict_proba(scaled_features)[0][1]
                        predictions[model_name] = {
                            'churn_probability': float(churn_prob),
                            'prediction': 'High Risk' if churn_prob > 0.5 else 'Low Risk'
                        }
                    else:
                        prediction = model.predict(scaled_features)[0]
                        predictions[model_name] = {
                            'prediction': 'High Risk' if prediction == 1 else 'Low Risk',
                            'churn_probability': float(prediction)
                        }
                
                return predictions
            
            return {'error': 'Churn models not available'}
            
        except Exception as e:
            return {'error': str(e)}
    
    def get_product_recommendations(self, customer_id):
        """Get product recommendations for a customer"""
        try:
            if 'collaborative_filtering' in self.ml_models.models:
                cf_model = self.ml_models.models['collaborative_filtering']
                recommendations = cf_model['recommendations']
                
                if customer_id in recommendations:
                    return {
                        'recommendations': recommendations[customer_id],
                        'confidence': 'Medium'
                    }
                else:
                    # Get recommendations from similar customers
                    user_similarity = cf_model['user_similarity']
                    if customer_id in user_similarity.index:
                        similar_customers = user_similarity[customer_id].sort_values(ascending=False)[1:4]
                        
                        all_recommendations = []
                        for similar_customer in similar_customers.index:
                            if similar_customer in recommendations:
                                all_recommendations.extend(recommendations[similar_customer])
                        
                        unique_recommendations = list(set(all_recommendations))[:5]
                        return {
                            'recommendations': unique_recommendations,
                            'confidence': 'Low'
                        }
            
            return {'error': 'Recommendation model not available'}
            
        except Exception as e:
            return {'error': str(e)}
    
    def calculate_customer_lifetime_value(self, customer_features):
        """Calculate CLV for new customer"""
        try:
            # Simple CLV calculation based on features
            # This is a simplified version - in practice, you'd use a trained model
            
            avg_order_value = customer_features.get('avg_order_value', 100)
            purchase_frequency = customer_features.get('purchase_frequency', 12)
            customer_lifespan = customer_features.get('lifespan_years', 2)
            
            clv = avg_order_value * purchase_frequency * customer_lifespan
            
            # Categorize CLV
            if clv > 1000:
                category = 'High Value'
            elif clv > 500:
                category = 'Medium Value'
            else:
                category = 'Low Value'
            
            return {
                'clv': clv,
                'category': category,
                'confidence': 'Medium'
            }
            
        except Exception as e:
            return {'error': str(e)}
    
    def predict_demand_forecast(self, product_id, historical_sales, days_ahead=30):
        """Predict demand for a specific product"""
        try:
            if len(historical_sales) < 10:
                return {'error': 'Insufficient historical data for forecasting'}
            
            # Simple moving average forecast
            window_size = min(7, len(historical_sales) // 2)
            moving_avg = historical_sales.rolling(window=window_size).mean().iloc[-1]
            
            # Calculate trend
            recent_trend = (historical_sales.iloc[-1] - historical_sales.iloc[-7]) / 7 if len(historical_sales) >= 7 else 0
            
            # Generate forecast
            forecast = []
            current_value = moving_avg
            
            for day in range(days_ahead):
                current_value += recent_trend
                forecast.append(max(0, current_value))  # Ensure non-negative
            
            return {
                'forecast': forecast,
                'confidence': 'Medium',
                'method': 'Moving Average with Trend'
            }
            
        except Exception as e:
            return {'error': str(e)}
    
    def get_model_performance_metrics(self):
        """Get performance metrics for all trained models"""
        try:
            metrics = {}
            
            # Clustering metrics
            if hasattr(self.ml_models, 'models'):
                if 'kmeans' in self.ml_models.models:
                    metrics['kmeans'] = {
                        'type': 'clustering',
                        'n_clusters': len(self.ml_models.models['kmeans'].cluster_centers_),
                        'status': 'trained'
                    }
                
                if 'dbscan' in self.ml_models.models:
                    metrics['dbscan'] = {
                        'type': 'clustering',
                        'status': 'trained'
                    }
                
                if 'churn_models' in self.ml_models.models:
                    metrics['churn_prediction'] = {
                        'type': 'classification',
                        'models': list(self.ml_models.models['churn_models'].keys()),
                        'status': 'trained'
                    }
                
                if 'arima' in self.ml_models.models:
                    metrics['sales_forecast'] = {
                        'type': 'time_series',
                        'method': 'ARIMA',
                        'status': 'trained'
                    }
                
                if 'linear_regression' in self.ml_models.models:
                    metrics['linear_forecast'] = {
                        'type': 'regression',
                        'method': 'Linear Regression',
                        'status': 'trained'
                    }
            
            return metrics
            
        except Exception as e:
            return {'error': str(e)}
