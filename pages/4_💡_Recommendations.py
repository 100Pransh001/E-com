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

st.set_page_config(page_title="Recommendations", page_icon="💡", layout="wide")

def main():
    st.title("💡 Recommendation System")
    
    if st.session_state.data is None:
        st.warning("⚠️ Please upload a dataset first using the main page.")
        st.stop()
    
    data = st.session_state.data
    processor = DataProcessor()
    ml_models = MLModels()
    viz = Visualizations()
    
    # Get column mappings
    column_mapping = processor.identify_columns(data)
    
    st.sidebar.header("Recommendation Controls")
    
    # Recommendation options
    recommendation_type = st.sidebar.selectbox(
        "Select Recommendation Type",
        ["Product Recommendations", "Customer Recommendations", "Market Basket Analysis", "Content-Based Filtering"]
    )
    
    if recommendation_type == "Product Recommendations":
        st.header("🛍️ Product Recommendation System")
        
        if all([column_mapping['customer_col'], column_mapping['product_col']]):
            # Build recommendation system
            st.subheader("Collaborative Filtering Setup")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Dataset Overview:**")
                st.write(f"• Total customers: {data[column_mapping['customer_col']].nunique():,}")
                st.write(f"• Total products: {data[column_mapping['product_col']].nunique():,}")
                st.write(f"• Total interactions: {len(data):,}")
                
                # Calculate sparsity
                n_customers = data[column_mapping['customer_col']].nunique()
                n_products = data[column_mapping['product_col']].nunique()
                n_interactions = len(data)
                sparsity = (1 - n_interactions / (n_customers * n_products)) * 100
                st.write(f"• Data sparsity: {sparsity:.2f}%")
            
            with col2:
                # Recommendation parameters
                n_recommendations = st.slider("Number of Recommendations", 1, 20, 5)
                min_interactions = st.slider("Minimum Customer Interactions", 1, 50, 5)
            
            if st.button("Build Recommendation System", type="primary"):
                with st.spinner("Building collaborative filtering model..."):
                    # Filter customers with minimum interactions
                    customer_interaction_counts = data[column_mapping['customer_col']].value_counts()
                    active_customers = customer_interaction_counts[customer_interaction_counts >= min_interactions].index
                    
                    filtered_data = data[data[column_mapping['customer_col']].isin(active_customers)]
                    
                    if len(filtered_data) > 0:
                        # Build collaborative filtering model
                        rating_col = column_mapping['amount_col'] if column_mapping['amount_col'] else None
                        
                        recommendations = ml_models.collaborative_filtering_recommendations(
                            filtered_data,
                            column_mapping['customer_col'],
                            column_mapping['product_col'],
                            rating_col=rating_col,
                            n_recommendations=n_recommendations
                        )
                        
                        if 'error' not in recommendations:
                            st.success("✅ Recommendation system built successfully!")
                            
                            # Store in session state
                            st.session_state.recommendations = recommendations
                            
                            # Display recommendation statistics
                            st.subheader("Recommendation Statistics")
                            
                            total_customers_with_recs = len(recommendations['recommendations'])
                            avg_recommendations = np.mean([len(recs) for recs in recommendations['recommendations'].values()])
                            
                            col1, col2, col3 = st.columns(3)
                            
                            with col1:
                                st.metric("Customers with Recommendations", total_customers_with_recs)
                            with col2:
                                st.metric("Average Recommendations per Customer", f"{avg_recommendations:.1f}")
                            with col3:
                                unique_recommended_products = set()
                                for recs in recommendations['recommendations'].values():
                                    unique_recommended_products.update(recs)
                                st.metric("Unique Products Recommended", len(unique_recommended_products))
                            
                            # Sample recommendations
                            st.subheader("Sample Product Recommendations")
                            
                            sample_customers = list(recommendations['recommendations'].keys())[:10]
                            
                            recommendation_display = []
                            for customer in sample_customers:
                                customer_recs = recommendations['recommendations'][customer]
                                recommendation_display.append({
                                    'Customer': customer,
                                    'Recommended Products': ', '.join(customer_recs[:5]),
                                    'Number of Recommendations': len(customer_recs)
                                })
                            
                            recommendations_df = pd.DataFrame(recommendation_display)
                            st.dataframe(recommendations_df, use_container_width=True)
                            
                            # Interactive recommendation lookup
                            st.subheader("🔍 Get Recommendations for Specific Customer")
                            
                            available_customers = list(recommendations['recommendations'].keys())
                            selected_customer = st.selectbox("Select Customer", available_customers)
                            
                            if selected_customer:
                                customer_recommendations = recommendations['recommendations'][selected_customer]
                                
                                st.write(f"**Recommendations for Customer {selected_customer}:**")
                                
                                if customer_recommendations:
                                    for i, product in enumerate(customer_recommendations, 1):
                                        st.write(f"{i}. {product}")
                                    
                                    # Show customer's purchase history
                                    customer_history = data[data[column_mapping['customer_col']] == selected_customer][column_mapping['product_col']].unique()
                                    
                                    with st.expander("Customer Purchase History"):
                                        st.write("**Previously Purchased Products:**")
                                        for product in customer_history:
                                            st.write(f"• {product}")
                                else:
                                    st.write("No recommendations available for this customer.")
                        else:
                            st.error(f"Failed to build recommendation system: {recommendations['error']}")
                    else:
                        st.error(f"No customers found with at least {min_interactions} interactions.")
        else:
            st.error("Customer and product columns are required for product recommendations.")
    
    elif recommendation_type == "Customer Recommendations":
        st.header("👥 Customer-to-Customer Recommendations")
        
        if column_mapping['customer_col'] and column_mapping['product_col']:
            st.subheader("Find Similar Customers")
            
            # Get customer list
            customers = data[column_mapping['customer_col']].unique()
            
            if len(customers) <= 1000:  # Limit for performance
                selected_customer = st.selectbox("Select Customer to Find Similar Customers", customers)
                
                similarity_threshold = st.slider("Similarity Threshold", 0.1, 1.0, 0.5, 0.1)
                
                if st.button("Find Similar Customers"):
                    with st.spinner("Finding similar customers..."):
                        # Create customer-product matrix
                        customer_product_matrix = data.groupby([column_mapping['customer_col'], column_mapping['product_col']]).size().unstack(fill_value=0)
                        
                        if selected_customer in customer_product_matrix.index:
                            # Calculate similarity
                            from sklearn.metrics.pairwise import cosine_similarity
                            
                            customer_vector = customer_product_matrix.loc[selected_customer].values.reshape(1, -1)
                            similarities = cosine_similarity(customer_vector, customer_product_matrix.values)[0]
                            
                            # Find similar customers
                            similarity_df = pd.DataFrame({
                                'Customer': customer_product_matrix.index,
                                'Similarity': similarities
                            })
                            
                            similar_customers = similarity_df[
                                (similarity_df['Similarity'] >= similarity_threshold) & 
                                (similarity_df['Customer'] != selected_customer)
                            ].sort_values('Similarity', ascending=False).head(10)
                            
                            if len(similar_customers) > 0:
                                st.success(f"Found {len(similar_customers)} similar customers!")
                                
                                # Display similar customers
                                st.subheader("Most Similar Customers")
                                
                                for _, row in similar_customers.iterrows():
                                    similarity_score = row['Similarity']
                                    similar_customer = row['Customer']
                                    
                                    with st.expander(f"Customer {similar_customer} (Similarity: {similarity_score:.3f})"):
                                        # Show common products
                                        customer_products = set(data[data[column_mapping['customer_col']] == selected_customer][column_mapping['product_col']])
                                        similar_customer_products = set(data[data[column_mapping['customer_col']] == similar_customer][column_mapping['product_col']])
                                        
                                        common_products = customer_products.intersection(similar_customer_products)
                                        unique_to_similar = similar_customer_products - customer_products
                                        
                                        col1, col2 = st.columns(2)
                                        
                                        with col1:
                                            st.write("**Common Products:**")
                                            for product in list(common_products)[:5]:
                                                st.write(f"• {product}")
                                        
                                        with col2:
                                            st.write("**Products They Also Bought:**")
                                            for product in list(unique_to_similar)[:5]:
                                                st.write(f"• {product}")
                                
                                # Recommendation based on similar customers
                                st.subheader("Recommended Products Based on Similar Customers")
                                
                                all_similar_products = set()
                                selected_customer_products = set(data[data[column_mapping['customer_col']] == selected_customer][column_mapping['product_col']])
                                
                                for _, row in similar_customers.iterrows():
                                    similar_customer_products = set(data[data[column_mapping['customer_col']] == row['Customer']][column_mapping['product_col']])
                                    all_similar_products.update(similar_customer_products)
                                
                                # Remove products already bought by selected customer
                                recommended_products = all_similar_products - selected_customer_products
                                
                                if recommended_products:
                                    st.write("**Recommended Products:**")
                                    for i, product in enumerate(list(recommended_products)[:10], 1):
                                        st.write(f"{i}. {product}")
                                else:
                                    st.info("No new product recommendations found based on similar customers.")
                            else:
                                st.warning(f"No similar customers found with similarity threshold {similarity_threshold}")
                        else:
                            st.error("Selected customer not found in the dataset.")
            else:
                st.warning("Too many customers in dataset. Customer similarity analysis limited to datasets with ≤1000 customers.")
        else:
            st.error("Customer and product columns required for customer recommendations.")
    
    elif recommendation_type == "Market Basket Analysis":
        st.header("🛒 Market Basket Analysis")
        
        if column_mapping['product_col']:
            st.subheader("Frequent Itemsets & Association Rules")
            
            # Parameters
            col1, col2 = st.columns(2)
            
            with col1:
                min_support = st.slider("Minimum Support", 0.01, 0.5, 0.05, 0.01)
                min_confidence = st.slider("Minimum Confidence", 0.1, 1.0, 0.5, 0.1)
            
            with col2:
                st.write("**Analysis Parameters:**")
                st.write(f"• Minimum Support: {min_support}")
                st.write(f"• Minimum Confidence: {min_confidence}")
                st.info("Support: How frequently items appear together\nConfidence: How often rule is correct")
            
            if st.button("Perform Market Basket Analysis"):
                with st.spinner("Analyzing market baskets..."):
                    try:
                        # Create transaction data
                        if column_mapping['customer_col']:
                            # Group by customer to create baskets
                            transactions = data.groupby(column_mapping['customer_col'])[column_mapping['product_col']].apply(list).values
                        else:
                            # Use order/transaction grouping (simplified)
                            transactions = [data[column_mapping['product_col']].tolist()]
                        
                        # Simple frequent itemset mining (without external libraries)
                        from collections import defaultdict, Counter
                        
                        # Count single items
                        item_counts = Counter()
                        total_transactions = len(transactions)
                        
                        for transaction in transactions:
                            for item in set(transaction):  # Use set to count each item once per transaction
                                item_counts[item] += 1
                        
                        # Find frequent items
                        frequent_items = {item: count for item, count in item_counts.items() 
                                        if count / total_transactions >= min_support}
                        
                        # Count item pairs
                        pair_counts = Counter()
                        for transaction in transactions:
                            items = list(set(transaction))
                            for i in range(len(items)):
                                for j in range(i + 1, len(items)):
                                    pair = tuple(sorted([items[i], items[j]]))
                                    if items[i] in frequent_items and items[j] in frequent_items:
                                        pair_counts[pair] += 1
                        
                        # Find frequent pairs
                        frequent_pairs = {pair: count for pair, count in pair_counts.items() 
                                        if count / total_transactions >= min_support}
                        
                        # Generate association rules
                        association_rules = []
                        
                        for (item_a, item_b), pair_count in frequent_pairs.items():
                            # Rule: item_a -> item_b
                            confidence_ab = pair_count / frequent_items[item_a]
                            if confidence_ab >= min_confidence:
                                support = pair_count / total_transactions
                                lift = confidence_ab / (frequent_items[item_b] / total_transactions)
                                
                                association_rules.append({
                                    'Antecedent': item_a,
                                    'Consequent': item_b,
                                    'Support': support,
                                    'Confidence': confidence_ab,
                                    'Lift': lift
                                })
                            
                            # Rule: item_b -> item_a
                            confidence_ba = pair_count / frequent_items[item_b]
                            if confidence_ba >= min_confidence:
                                support = pair_count / total_transactions
                                lift = confidence_ba / (frequent_items[item_a] / total_transactions)
                                
                                association_rules.append({
                                    'Antecedent': item_b,
                                    'Consequent': item_a,
                                    'Support': support,
                                    'Confidence': confidence_ba,
                                    'Lift': lift
                                })
                        
                        # Display results
                        if association_rules:
                            st.success(f"✅ Found {len(association_rules)} association rules!")
                            
                            # Summary metrics
                            col1, col2, col3 = st.columns(3)
                            
                            with col1:
                                st.metric("Total Transactions", total_transactions)
                            with col2:
                                st.metric("Frequent Items", len(frequent_items))
                            with col3:
                                st.metric("Association Rules", len(association_rules))
                            
                            # Display association rules
                            st.subheader("Association Rules")
                            
                            rules_df = pd.DataFrame(association_rules)
                            rules_df = rules_df.sort_values('Lift', ascending=False)
                            
                            # Format for display
                            rules_df['Support'] = rules_df['Support'].round(3)
                            rules_df['Confidence'] = rules_df['Confidence'].round(3)
                            rules_df['Lift'] = rules_df['Lift'].round(3)
                            
                            st.dataframe(rules_df, use_container_width=True)
                            
                            # Top rules by lift
                            st.subheader("🔥 Strongest Association Rules (by Lift)")
                            
                            top_rules = rules_df.head(10)
                            
                            for _, rule in top_rules.iterrows():
                                lift_color = "🟢" if rule['Lift'] > 1.5 else "🟡" if rule['Lift'] > 1.2 else "🔴"
                                st.write(f"{lift_color} **{rule['Antecedent']}** → **{rule['Consequent']}** "
                                        f"(Confidence: {rule['Confidence']:.1%}, Lift: {rule['Lift']:.2f})")
                            
                            # Interpretation
                            st.subheader("📊 Rule Interpretation")
                            
                            best_rule = rules_df.iloc[0]
                            st.write(f"**Best Rule:** {best_rule['Antecedent']} → {best_rule['Consequent']}")
                            st.write(f"• **Support ({best_rule['Support']:.1%}):** {best_rule['Support']:.1%} of all transactions contain both items")
                            st.write(f"• **Confidence ({best_rule['Confidence']:.1%}):** {best_rule['Confidence']:.1%} of customers who buy {best_rule['Antecedent']} also buy {best_rule['Consequent']}")
                            st.write(f"• **Lift ({best_rule['Lift']:.2f}):** Customers are {best_rule['Lift']:.2f}x more likely to buy {best_rule['Consequent']} when they buy {best_rule['Antecedent']}")
                            
                            # Recommendations
                            st.subheader("💡 Business Recommendations")
                            
                            high_lift_rules = rules_df[rules_df['Lift'] > 1.5]
                            if len(high_lift_rules) > 0:
                                st.write("**Product Bundling Opportunities:**")
                                for _, rule in high_lift_rules.head(5).iterrows():
                                    st.write(f"• Bundle {rule['Antecedent']} with {rule['Consequent']} (Lift: {rule['Lift']:.2f})")
                            
                            high_confidence_rules = rules_df[rules_df['Confidence'] > 0.7]
                            if len(high_confidence_rules) > 0:
                                st.write("**Cross-selling Recommendations:**")
                                for _, rule in high_confidence_rules.head(5).iterrows():
                                    st.write(f"• Recommend {rule['Consequent']} to customers buying {rule['Antecedent']} ({rule['Confidence']:.1%} success rate)")
                        
                        else:
                            st.warning("No association rules found with the specified minimum support and confidence thresholds. Try lowering the thresholds.")
                    
                    except Exception as e:
                        st.error(f"Market basket analysis failed: {str(e)}")
        else:
            st.error("Product column required for market basket analysis.")
    
    elif recommendation_type == "Content-Based Filtering":
        st.header("📄 Content-Based Product Recommendations")
        
        if column_mapping['product_col']:
            st.subheader("Product Similarity Analysis")
            
            # Get product features
            product_features = []
            
            if column_mapping['category_col']:
                product_features.append(column_mapping['category_col'])
            
            if column_mapping['amount_col']:
                product_features.append(column_mapping['amount_col'])
            
            # Additional numeric features
            numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
            available_features = [col for col in numeric_cols if col not in [column_mapping['amount_col']]]
            
            if available_features:
                selected_features = st.multiselect(
                    "Select additional product features",
                    available_features,
                    default=available_features[:2] if len(available_features) >= 2 else available_features
                )
                product_features.extend(selected_features)
            
            if len(product_features) >= 1:
                col1, col2 = st.columns(2)
                
                with col1:
                    # Product selection
                    products = data[column_mapping['product_col']].unique()
                    if len(products) <= 500:  # Limit for performance
                        selected_product = st.selectbox("Select Product for Recommendations", products)
                    else:
                        st.warning("Too many products. Content-based filtering limited to datasets with ≤500 products.")
                        selected_product = None
                
                with col2:
                    n_recommendations = st.slider("Number of Similar Products", 1, 20, 5)
                    similarity_method = st.selectbox("Similarity Method", ["Cosine", "Euclidean"])
                
                if selected_product and st.button("Find Similar Products"):
                    with st.spinner("Finding similar products..."):
                        try:
                            # Prepare product feature matrix
                            product_data = data.groupby(column_mapping['product_col']).agg({
                                feature: 'mean' if feature in numeric_cols else lambda x: x.mode()[0] if len(x.mode()) > 0 else x.iloc[0]
                                for feature in product_features
                            }).reset_index()
                            
                            # Handle categorical features (simple encoding)
                            for feature in product_features:
                                if feature not in numeric_cols:
                                    # Create dummy variables
                                    dummies = pd.get_dummies(product_data[feature], prefix=feature)
                                    product_data = pd.concat([product_data, dummies], axis=1)
                                    product_data = product_data.drop(feature, axis=1)
                            
                            # Set product as index
                            product_data = product_data.set_index(column_mapping['product_col'])
                            
                            # Fill missing values
                            product_data = product_data.fillna(product_data.mean())
                            
                            if selected_product in product_data.index:
                                # Calculate similarity
                                from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
                                from sklearn.preprocessing import StandardScaler
                                
                                # Scale features
                                scaler = StandardScaler()
                                scaled_features = scaler.fit_transform(product_data.values)
                                scaled_df = pd.DataFrame(scaled_features, index=product_data.index, columns=product_data.columns)
                                
                                # Get selected product vector
                                product_vector = scaled_df.loc[selected_product].values.reshape(1, -1)
                                
                                # Calculate similarities
                                if similarity_method == "Cosine":
                                    similarities = cosine_similarity(product_vector, scaled_df.values)[0]
                                else:
                                    distances = euclidean_distances(product_vector, scaled_df.values)[0]
                                    similarities = 1 / (1 + distances)  # Convert distance to similarity
                                
                                # Create similarity dataframe
                                similarity_df = pd.DataFrame({
                                    'Product': scaled_df.index,
                                    'Similarity': similarities
                                })
                                
                                # Remove the selected product itself and get top similar products
                                similar_products = similarity_df[
                                    similarity_df['Product'] != selected_product
                                ].sort_values('Similarity', ascending=False).head(n_recommendations)
                                
                                if len(similar_products) > 0:
                                    st.success(f"✅ Found {len(similar_products)} similar products!")
                                    
                                    # Display similar products
                                    st.subheader(f"Products Similar to: {selected_product}")
                                    
                                    for i, (_, row) in enumerate(similar_products.iterrows(), 1):
                                        similarity_score = row['Similarity']
                                        similar_product = row['Product']
                                        
                                        with st.expander(f"{i}. {similar_product} (Similarity: {similarity_score:.3f})"):
                                            # Show product comparison
                                            col1, col2 = st.columns(2)
                                            
                                            with col1:
                                                st.write(f"**{selected_product} Features:**")
                                                for feature in product_features[:5]:  # Show first 5 features
                                                    if feature in data.columns:
                                                        value = data[data[column_mapping['product_col']] == selected_product][feature].iloc[0]
                                                        st.write(f"• {feature}: {value}")
                                            
                                            with col2:
                                                st.write(f"**{similar_product} Features:**")
                                                for feature in product_features[:5]:
                                                    if feature in data.columns:
                                                        similar_value = data[data[column_mapping['product_col']] == similar_product][feature].iloc[0]
                                                        st.write(f"• {feature}: {similar_value}")
                                    
                                    # Similarity visualization
                                    st.subheader("Product Similarity Scores")
                                    
                                    import plotly.express as px
                                    
                                    fig = px.bar(
                                        similar_products,
                                        x='Similarity',
                                        y='Product',
                                        orientation='h',
                                        title=f'Top {n_recommendations} Similar Products to {selected_product}'
                                    )
                                    fig.update_layout(height=400)
                                    st.plotly_chart(fig, use_container_width=True)
                                    
                                    # Recommendations for customers
                                    st.subheader("Customer Recommendations")
                                    
                                    # Find customers who bought the selected product
                                    customers_who_bought = data[data[column_mapping['product_col']] == selected_product][column_mapping['customer_col']].unique()
                                    
                                    if len(customers_who_bought) > 0:
                                        st.write(f"**Recommendation Strategy:**")
                                        st.write(f"• {len(customers_who_bought)} customers have purchased {selected_product}")
                                        st.write(f"• Recommend these similar products to them:")
                                        
                                        for _, row in similar_products.head(3).iterrows():
                                            st.write(f"  - {row['Product']} (Similarity: {row['Similarity']:.2f})")
                                
                                else:
                                    st.warning("No similar products found.")
                            else:
                                st.error("Selected product not found in the processed data.")
                        
                        except Exception as e:
                            st.error(f"Content-based filtering failed: {str(e)}")
                            st.write("Debug info:", str(e))
            else:
                st.warning("At least one product feature is required for content-based recommendations.")
        else:
            st.error("Product column required for content-based filtering.")

if __name__ == "__main__":
    main()
