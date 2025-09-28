import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, silhouette_score
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import warnings
warnings.filterwarnings('ignore')

class MLModels:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        
    def perform_kmeans_clustering(self, data, n_clusters=3, features=None):
        """Perform K-Means clustering on customer data"""
        try:
            if features is None:
                numeric_features = data.select_dtypes(include=[np.number]).columns.tolist()
                features = numeric_features[:5]  # Use first 5 numeric features
            
            # Prepare data
            cluster_data = data[features].fillna(data[features].median())
            
            # Scale features
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(cluster_data)
            
            # Fit K-Means
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            clusters = kmeans.fit_predict(scaled_data)
            
            # Calculate silhouette score
            silhouette = silhouette_score(scaled_data, clusters)
            
            # Store results
            result_data = data.copy()
            result_data['cluster'] = clusters
            
            self.models['kmeans'] = kmeans
            self.scalers['kmeans'] = scaler
            
            return {
                'data': result_data,
                'clusters': clusters,
                'silhouette_score': silhouette,
                'features_used': features,
                'cluster_centers': kmeans.cluster_centers_
            }
            
        except Exception as e:
            return {'error': str(e)}
    
    def perform_dbscan_clustering(self, data, eps=0.5, min_samples=5, features=None):
        """Perform DBSCAN clustering on customer data"""
        try:
            if features is None:
                numeric_features = data.select_dtypes(include=[np.number]).columns.tolist()
                features = numeric_features[:5]
            
            # Prepare data
            cluster_data = data[features].fillna(data[features].median())
            
            # Scale features
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(cluster_data)
            
            # Fit DBSCAN
            dbscan = DBSCAN(eps=eps, min_samples=min_samples)
            clusters = dbscan.fit_predict(scaled_data)
            
            # Calculate metrics
            n_clusters = len(set(clusters)) - (1 if -1 in clusters else 0)
            n_noise = list(clusters).count(-1)
            
            # Store results
            result_data = data.copy()
            result_data['cluster'] = clusters
            
            self.models['dbscan'] = dbscan
            self.scalers['dbscan'] = scaler
            
            return {
                'data': result_data,
                'clusters': clusters,
                'n_clusters': n_clusters,
                'n_noise': n_noise,
                'features_used': features
            }
            
        except Exception as e:
            return {'error': str(e)}
    
    def arima_forecast(self, time_series, periods=30, order=(1,1,1)):
        """Perform ARIMA forecasting"""
        try:
            # Prepare time series
            ts = time_series.dropna()
            
            if len(ts) < 10:
                return {'error': 'Not enough data points for ARIMA forecasting'}
            
            # Fit ARIMA model
            model = ARIMA(ts, order=order)
            fitted_model = model.fit()
            
            # Generate forecast
            forecast = fitted_model.forecast(steps=periods)
            conf_int = fitted_model.get_forecast(steps=periods).conf_int()
            
            # Create forecast dates
            last_date = ts.index[-1]
            forecast_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=periods, freq='D')
            
            self.models['arima'] = fitted_model
            
            return {
                'forecast': forecast,
                'confidence_intervals': conf_int,
                'forecast_dates': forecast_dates,
                'model_summary': fitted_model.summary(),
                'aic': fitted_model.aic,
                'bic': fitted_model.bic
            }
            
        except Exception as e:
            return {'error': str(e)}
    
    def linear_regression_forecast(self, time_series, periods=30):
        """Perform linear regression forecasting"""
        try:
            ts = time_series.dropna()
            
            if len(ts) < 5:
                return {'error': 'Not enough data points for linear regression'}
            
            # Prepare data
            X = np.arange(len(ts)).reshape(-1, 1)
            y = ts.values
            
            # Fit model
            model = LinearRegression()
            model.fit(X, y)
            
            # Generate forecast
            future_X = np.arange(len(ts), len(ts) + periods).reshape(-1, 1)
            forecast = model.predict(future_X)
            
            # Create forecast dates
            last_date = ts.index[-1]
            forecast_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=periods, freq='D')
            
            # Calculate R-squared
            r2_score = model.score(X, y)
            
            self.models['linear_regression'] = model
            
            return {
                'forecast': forecast,
                'forecast_dates': forecast_dates,
                'r2_score': r2_score,
                'slope': model.coef_[0],
                'intercept': model.intercept_
            }
            
        except Exception as e:
            return {'error': str(e)}
    
    def churn_prediction(self, data, target_col=None, features=None):
        """Predict customer churn"""
        try:
            if target_col is None or target_col not in data.columns:
                # Create a synthetic churn target based on recency
                if 'recency' in data.columns:
                    data['churn'] = (data['recency'] > data['recency'].quantile(0.75)).astype(int)
                    target_col = 'churn'
                else:
                    return {'error': 'No target column found for churn prediction'}
            
            if features is None:
                numeric_features = data.select_dtypes(include=[np.number]).columns.tolist()
                features = [col for col in numeric_features if col != target_col][:10]
            
            # Prepare data
            X = data[features].fillna(data[features].median())
            y = data[target_col]
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Train models
            models = {
                'logistic_regression': LogisticRegression(random_state=42),
                'random_forest': RandomForestClassifier(random_state=42, n_estimators=100)
            }
            
            results = {}
            for name, model in models.items():
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                accuracy = accuracy_score(y_test, y_pred)
                
                results[name] = {
                    'model': model,
                    'accuracy': accuracy,
                    'predictions': y_pred,
                    'classification_report': classification_report(y_test, y_pred)
                }
            
            self.models['churn_models'] = models
            self.scalers['churn'] = scaler
            
            return {
                'results': results,
                'features_used': features,
                'X_test': X_test,
                'y_test': y_test
            }
            
        except Exception as e:
            return {'error': str(e)}
    
    def calculate_customer_lifetime_value(self, data, customer_col, amount_col, date_col):
        """Calculate Customer Lifetime Value"""
        try:
            # Calculate CLV components
            customer_metrics = data.groupby(customer_col).agg({
                amount_col: ['sum', 'mean', 'count'],
                date_col: ['min', 'max']
            }).reset_index()
            
            # Flatten columns
            customer_metrics.columns = ['_'.join(col).strip() if col[1] else col[0] for col in customer_metrics.columns.values]
            
            # Calculate CLV (simplified version)
            avg_order_value = customer_metrics[f'{amount_col}_mean']
            purchase_frequency = customer_metrics[f'{amount_col}_count']
            
            # Estimate customer lifespan (in days)
            try:
                customer_lifespan = (customer_metrics[f'{date_col}_max'] - customer_metrics[f'{date_col}_min']).dt.days
                customer_lifespan = customer_lifespan.fillna(1)  # Handle single purchase customers
            except:
                customer_lifespan = 365  # Default to 1 year
            
            # Calculate CLV
            clv = avg_order_value * purchase_frequency * (customer_lifespan / 365)
            customer_metrics['clv'] = clv
            
            return customer_metrics
            
        except Exception as e:
            return {'error': str(e)}
    
    def collaborative_filtering_recommendations(self, data, customer_col, product_col, rating_col=None, n_recommendations=5):
        """Simple collaborative filtering for product recommendations"""
        try:
            if rating_col is None:
                # Create implicit ratings based on purchase frequency
                user_item_matrix = data.groupby([customer_col, product_col]).size().reset_index(name='rating')
            else:
                user_item_matrix = data[[customer_col, product_col, rating_col]].copy()
                user_item_matrix.columns = [customer_col, product_col, 'rating']
            
            # Create pivot table
            pivot_table = user_item_matrix.pivot_table(
                index=customer_col, 
                columns=product_col, 
                values='rating', 
                fill_value=0
            )
            
            # Calculate user similarity (simplified cosine similarity)
            from sklearn.metrics.pairwise import cosine_similarity
            
            user_similarity = cosine_similarity(pivot_table)
            user_similarity_df = pd.DataFrame(
                user_similarity, 
                index=pivot_table.index, 
                columns=pivot_table.index
            )
            
            # Generate recommendations for each user
            recommendations = {}
            for user in pivot_table.index[:100]:  # Limit to first 100 users for performance
                user_ratings = pivot_table.loc[user]
                similar_users = user_similarity_df[user].sort_values(ascending=False).iloc[1:6]  # Top 5 similar users
                
                # Get recommendations
                user_recommendations = []
                for similar_user in similar_users.index:
                    similar_user_ratings = pivot_table.loc[similar_user]
                    unrated_items = similar_user_ratings[user_ratings == 0].sort_values(ascending=False)
                    user_recommendations.extend(unrated_items.head(n_recommendations).index.tolist())
                
                recommendations[user] = list(set(user_recommendations))[:n_recommendations]
            
            self.models['collaborative_filtering'] = {
                'pivot_table': pivot_table,
                'user_similarity': user_similarity_df,
                'recommendations': recommendations
            }
            
            return {
                'recommendations': recommendations,
                'user_similarity': user_similarity_df,
                'pivot_table': pivot_table
            }
            
        except Exception as e:
            return {'error': str(e)}
