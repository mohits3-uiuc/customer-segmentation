"""
Feature Engineering Module for Customer Segmentation
Comprehensive feature extraction from credit card transaction data
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import yaml
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CustomerFeatureEngineer:
    """
    Advanced feature engineering for customer segmentation based on credit card transactions.
    Creates comprehensive features for customer behavior analysis and segmentation.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the feature engineer with configuration.
        
        Args:
            config_path (str, optional): Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.features = []
        self.feature_importance = {}
        
    def _load_config(self, config_path: Optional[str] = None) -> Dict:
        """Load configuration from YAML file."""
        if config_path is None:
            config_path = Path(__file__).parent.parent.parent / "config" / "model_config.yaml"
        
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            logger.info("Configuration loaded successfully")
            return config
        except Exception as e:
            logger.error(f"Error loading configuration: {e}")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict:
        """Get default configuration if file loading fails."""
        return {
            'data': {
                'primary_categories': ['grocery', 'entertainment', 'travel', 'education', 
                                     'restaurants', 'shopping', 'utilities'],
                'special_categories': ['pet_treatment', 'health_medical', 'fitness', 'pharmacy']
            }
        }
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer comprehensive features from transaction data.
        
        Args:
            df (pd.DataFrame): Raw transaction data with columns:
                - customer_id: Unique customer identifier
                - amount: Transaction amount
                - category: Spending category
                - date: Transaction date
                - merchant: Merchant name
        
        Returns:
            pd.DataFrame: Feature-engineered dataset ready for modeling
        """
        logger.info("Starting comprehensive feature engineering")
        
        # Validate input data
        self._validate_input_data(df)
        
        # Prepare data
        df = self._prepare_data(df)
        
        # Generate features
        customer_features = []
        
        for customer_id in df['customer_id'].unique():
            customer_data = df[df['customer_id'] == customer_id].copy()
            features = self._engineer_customer_features(customer_data)
            customer_features.append(features)
        
        # Convert to DataFrame
        feature_df = pd.DataFrame(customer_features)
        
        # Add derived features
        feature_df = self._add_derived_features(feature_df)
        
        # Feature scaling and normalization
        feature_df = self._normalize_features(feature_df)
        
        logger.info(f"Feature engineering completed. Generated {len(feature_df.columns)} features for {len(feature_df)} customers")
        
        return feature_df
    
    def _validate_input_data(self, df: pd.DataFrame) -> None:
        """Validate input data format and required columns."""
        required_columns = ['customer_id', 'amount', 'category', 'date']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        if df.empty:
            raise ValueError("Input dataframe is empty")
        
        logger.info("Input data validation successful")
    
    def _prepare_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare and clean transaction data."""
        df = df.copy()
        
        # Convert date column to datetime
        df['date'] = pd.to_datetime(df['date'])
        
        # Remove invalid transactions
        df = df[df['amount'] > 0]
        
        # Sort by customer and date
        df = df.sort_values(['customer_id', 'date'])
        
        # Add time-based features
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['day_of_week'] = df['date'].dt.dayofweek
        df['is_weekend'] = df['day_of_week'].isin([5, 6])
        df['quarter'] = df['date'].dt.quarter
        
        return df
    
    def _engineer_customer_features(self, customer_data: pd.DataFrame) -> Dict:
        """Engineer features for a single customer."""
        customer_id = customer_data['customer_id'].iloc[0]
        features = {'customer_id': customer_id}
        
        # Basic spending features
        features.update(self._calculate_basic_spending_features(customer_data))
        
        # Category spending features
        features.update(self._calculate_category_features(customer_data))
        
        # Time-based features
        features.update(self._calculate_temporal_features(customer_data))
        
        # Transaction behavior features
        features.update(self._calculate_transaction_behavior_features(customer_data))
        
        # Special category analysis for insurance recommendations
        features.update(self._calculate_insurance_recommendation_features(customer_data))
        
        # Advanced behavioral features
        features.update(self._calculate_advanced_behavioral_features(customer_data))
        
        return features
    
    def _calculate_basic_spending_features(self, data: pd.DataFrame) -> Dict:
        """Calculate basic spending statistics."""
        return {
            'total_spending': data['amount'].sum(),
            'avg_transaction_amount': data['amount'].mean(),
            'median_transaction_amount': data['amount'].median(),
            'std_transaction_amount': data['amount'].std(),
            'min_transaction_amount': data['amount'].min(),
            'max_transaction_amount': data['amount'].max(),
            'transaction_count': len(data),
            'unique_merchants': data['merchant'].nunique() if 'merchant' in data.columns else 0,
            'spending_range': data['amount'].max() - data['amount'].min(),
            'coefficient_of_variation': data['amount'].std() / data['amount'].mean() if data['amount'].mean() != 0 else 0
        }
    
    def _calculate_category_features(self, data: pd.DataFrame) -> Dict:
        """Calculate category-based spending features."""
        features = {}
        
        # Category spending amounts
        category_spending = data.groupby('category')['amount'].sum()
        total_spending = data['amount'].sum()
        
        # Primary categories
        primary_categories = self.config['data']['primary_categories']
        for category in primary_categories:
            amount = category_spending.get(category, 0)
            features[f'{category}_spending'] = amount
            features[f'{category}_ratio'] = amount / total_spending if total_spending > 0 else 0
            features[f'{category}_transaction_count'] = len(data[data['category'] == category])
            features[f'{category}_avg_amount'] = data[data['category'] == category]['amount'].mean() if len(data[data['category'] == category]) > 0 else 0
        
        # Special categories for insurance recommendations
        special_categories = self.config['data']['special_categories']
        for category in special_categories:
            amount = category_spending.get(category, 0)
            features[f'{category}_spending'] = amount
            features[f'{category}_ratio'] = amount / total_spending if total_spending > 0 else 0
            features[f'{category}_frequency'] = len(data[data['category'] == category])
        
        # Category diversity
        features['category_diversity'] = len(category_spending)
        features['primary_category_concentration'] = max([features[f'{cat}_ratio'] for cat in primary_categories])
        
        return features
    
    def _calculate_temporal_features(self, data: pd.DataFrame) -> Dict:
        """Calculate time-based features."""
        features = {}
        
        # Monthly spending trends
        monthly_spending = data.groupby('month')['amount'].sum()
        features['monthly_spending_std'] = monthly_spending.std()
        features['peak_spending_month'] = monthly_spending.idxmax() if not monthly_spending.empty else 0
        features['low_spending_month'] = monthly_spending.idxmin() if not monthly_spending.empty else 0
        
        # Seasonal patterns
        quarterly_spending = data.groupby('quarter')['amount'].sum()
        features['quarterly_spending_std'] = quarterly_spending.std()
        features['seasonal_variation'] = quarterly_spending.max() / quarterly_spending.min() if quarterly_spending.min() > 0 else 0
        
        # Weekend vs weekday patterns
        weekend_spending = data[data['is_weekend']]['amount'].sum()
        weekday_spending = data[~data['is_weekend']]['amount'].sum()
        total_spending = data['amount'].sum()
        
        features['weekend_spending_ratio'] = weekend_spending / total_spending if total_spending > 0 else 0
        features['weekday_spending_ratio'] = weekday_spending / total_spending if total_spending > 0 else 0
        
        # Transaction frequency patterns
        daily_transactions = data.groupby(data['date'].dt.date).size()
        features['avg_daily_transactions'] = daily_transactions.mean()
        features['max_daily_transactions'] = daily_transactions.max()
        features['transaction_frequency_std'] = daily_transactions.std()
        
        # Time span analysis
        date_range = (data['date'].max() - data['date'].min()).days
        features['active_period_days'] = date_range
        features['transactions_per_day'] = len(data) / max(date_range, 1)
        
        return features
    
    def _calculate_transaction_behavior_features(self, data: pd.DataFrame) -> Dict:
        """Calculate transaction behavior patterns."""
        features = {}
        amounts = data['amount'].values
        
        # High-value transaction analysis
        q75 = np.percentile(amounts, 75)
        q90 = np.percentile(amounts, 90)
        
        features['high_value_transaction_ratio'] = len(data[data['amount'] > q75]) / len(data)
        features['luxury_transaction_ratio'] = len(data[data['amount'] > q90]) / len(data)
        features['avg_high_value_amount'] = data[data['amount'] > q75]['amount'].mean() if len(data[data['amount'] > q75]) > 0 else 0
        
        # Small transaction analysis
        q25 = np.percentile(amounts, 25)
        features['small_transaction_ratio'] = len(data[data['amount'] < q25]) / len(data)
        
        # Spending consistency
        features['spending_consistency'] = 1 / (1 + np.std(amounts) / np.mean(amounts)) if np.mean(amounts) > 0 else 0
        
        # Transaction recency
        if len(data) > 1:
            time_between_transactions = data['date'].diff().dt.days.dropna()
            features['avg_days_between_transactions'] = time_between_transactions.mean()
            features['transaction_regularity'] = 1 / (1 + time_between_transactions.std()) if time_between_transactions.std() > 0 else 1
        else:
            features['avg_days_between_transactions'] = 0
            features['transaction_regularity'] = 0
        
        return features
    
    def _calculate_insurance_recommendation_features(self, data: pd.DataFrame) -> Dict:
        """Calculate features specifically for insurance product recommendations."""
        features = {}
        total_spending = data['amount'].sum()
        
        # Health & Wellness indicators (Humana Health)
        health_categories = ['health_medical', 'pharmacy', 'fitness']
        health_spending = sum([data[data['category'] == cat]['amount'].sum() for cat in health_categories])
        features['health_wellness_score'] = health_spending / total_spending if total_spending > 0 else 0
        features['health_wellness_frequency'] = sum([len(data[data['category'] == cat]) for cat in health_categories])
        features['is_health_focused'] = 1 if features['health_wellness_score'] > 0.15 else 0
        
        # Pet care indicators (Trupanion Pet Insurance)
        pet_spending = data[data['category'] == 'pet_treatment']['amount'].sum()
        features['pet_care_score'] = pet_spending / total_spending if total_spending > 0 else 0
        features['pet_care_frequency'] = len(data[data['category'] == 'pet_treatment'])
        features['is_pet_owner'] = 1 if features['pet_care_score'] > 0.05 else 0
        
        # Affluent lifestyle indicators (JNL/Pac Life)
        luxury_categories = ['travel', 'entertainment', 'shopping']
        luxury_spending = sum([data[data['category'] == cat]['amount'].sum() for cat in luxury_categories])
        features['affluent_lifestyle_score'] = luxury_spending / total_spending if total_spending > 0 else 0
        features['high_value_lifestyle'] = 1 if total_spending > data['amount'].quantile(0.8) else 0
        
        # Risk profile assessment
        features['spending_volatility'] = data['amount'].std() / data['amount'].mean() if data['amount'].mean() > 0 else 0
        features['financial_stability_score'] = 1 / (1 + features['spending_volatility'])
        
        return features
    
    def _calculate_advanced_behavioral_features(self, data: pd.DataFrame) -> Dict:
        """Calculate advanced behavioral pattern features."""
        features = {}
        
        # Merchant loyalty
        if 'merchant' in data.columns:
            merchant_counts = data['merchant'].value_counts()
            features['merchant_loyalty_score'] = merchant_counts.iloc[0] / len(data) if len(merchant_counts) > 0 else 0
            features['merchant_diversity'] = len(merchant_counts)
            features['top_merchant_ratio'] = merchant_counts.iloc[0] / len(data) if len(merchant_counts) > 0 else 0
        else:
            features['merchant_loyalty_score'] = 0
            features['merchant_diversity'] = 0
            features['top_merchant_ratio'] = 0
        
        # Spending momentum (trend analysis)
        if len(data) > 3:
            data_sorted = data.sort_values('date')
            recent_spending = data_sorted.tail(len(data_sorted)//3)['amount'].sum()
            early_spending = data_sorted.head(len(data_sorted)//3)['amount'].sum()
            features['spending_momentum'] = (recent_spending / early_spending) if early_spending > 0 else 0
        else:
            features['spending_momentum'] = 1
        
        # Transaction size distribution
        amounts = data['amount'].values
        features['transaction_skewness'] = self._calculate_skewness(amounts)
        features['transaction_kurtosis'] = self._calculate_kurtosis(amounts)
        
        return features
    
    def _calculate_skewness(self, data: np.ndarray) -> float:
        """Calculate skewness of the data."""
        if len(data) < 3 or np.std(data) == 0:
            return 0
        
        mean = np.mean(data)
        std = np.std(data)
        skewness = np.mean(((data - mean) / std) ** 3)
        return skewness
    
    def _calculate_kurtosis(self, data: np.ndarray) -> float:
        """Calculate kurtosis of the data."""
        if len(data) < 4 or np.std(data) == 0:
            return 0
        
        mean = np.mean(data)
        std = np.std(data)
        kurtosis = np.mean(((data - mean) / std) ** 4) - 3
        return kurtosis
    
    def _add_derived_features(self, feature_df: pd.DataFrame) -> pd.DataFrame:
        """Add derived features based on existing features."""
        df = feature_df.copy()
        
        # Spending efficiency ratios
        if 'total_spending' in df.columns and 'transaction_count' in df.columns:
            df['spending_efficiency'] = df['total_spending'] / df['transaction_count']
        
        # Category concentration index
        category_columns = [col for col in df.columns if col.endswith('_ratio') and not col.startswith('weekend')]
        if category_columns:
            df['category_concentration'] = df[category_columns].apply(
                lambda row: sum([x**2 for x in row]), axis=1
            )
        
        # Lifestyle score composite
        lifestyle_columns = ['entertainment_ratio', 'travel_ratio', 'shopping_ratio']
        available_lifestyle_cols = [col for col in lifestyle_columns if col in df.columns]
        if available_lifestyle_cols:
            df['lifestyle_score'] = df[available_lifestyle_cols].sum(axis=1)
        
        # Essential vs discretionary spending
        essential_columns = ['grocery_ratio', 'utilities_ratio']
        discretionary_columns = ['entertainment_ratio', 'travel_ratio']
        
        available_essential = [col for col in essential_columns if col in df.columns]
        available_discretionary = [col for col in discretionary_columns if col in df.columns]
        
        if available_essential and available_discretionary:
            df['essential_spending'] = df[available_essential].sum(axis=1)
            df['discretionary_spending'] = df[available_discretionary].sum(axis=1)
            df['discretionary_ratio'] = df['discretionary_spending'] / (df['essential_spending'] + df['discretionary_spending'] + 1e-6)
        
        return df
    
    def _normalize_features(self, feature_df: pd.DataFrame) -> pd.DataFrame:
        """Normalize features for better model performance."""
        df = feature_df.copy()
        
        # Identify numeric columns (excluding customer_id)
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        numeric_columns = [col for col in numeric_columns if col != 'customer_id']
        
        # Handle infinite values
        df[numeric_columns] = df[numeric_columns].replace([np.inf, -np.inf], 0)
        
        # Fill NaN values with 0
        df[numeric_columns] = df[numeric_columns].fillna(0)
        
        # Log transformation for highly skewed features
        skewed_features = ['total_spending', 'max_transaction_amount', 'transaction_count']
        available_skewed = [col for col in skewed_features if col in df.columns]
        
        for feature in available_skewed:
            df[f'{feature}_log'] = np.log1p(df[feature])
        
        return df
    
    def get_feature_importance(self) -> Dict:
        """Get feature importance scores."""
        return self.feature_importance
    
    def export_features(self, feature_df: pd.DataFrame, output_path: str) -> None:
        """Export engineered features to file."""
        try:
            feature_df.to_csv(output_path, index=False)
            logger.info(f"Features exported successfully to {output_path}")
        except Exception as e:
            logger.error(f"Error exporting features: {e}")
            raise
    
    def generate_feature_summary(self, feature_df: pd.DataFrame) -> Dict:
        """Generate summary statistics of engineered features."""
        summary = {
            'total_customers': len(feature_df),
            'total_features': len(feature_df.columns) - 1,  # Excluding customer_id
            'feature_statistics': {}
        }
        
        numeric_columns = feature_df.select_dtypes(include=[np.number]).columns
        numeric_columns = [col for col in numeric_columns if col != 'customer_id']
        
        for column in numeric_columns:
            summary['feature_statistics'][column] = {
                'mean': feature_df[column].mean(),
                'std': feature_df[column].std(),
                'min': feature_df[column].min(),
                'max': feature_df[column].max(),
                'missing_ratio': feature_df[column].isnull().sum() / len(feature_df)
            }
        
        return summary

# Example usage and testing
if __name__ == "__main__":
    # Create sample transaction data for testing
    np.random.seed(42)
    
    sample_data = {
        'customer_id': np.repeat([1, 2, 3, 4, 5], 20),
        'amount': np.random.exponential(50, 100),
        'category': np.random.choice(['grocery', 'entertainment', 'travel', 'pet_treatment', 'health_medical'], 100),
        'date': pd.date_range('2023-01-01', periods=100, freq='D'),
        'merchant': np.random.choice(['Store_A', 'Store_B', 'Store_C'], 100)
    }
    
    df = pd.DataFrame(sample_data)
    
    # Initialize feature engineer
    feature_engineer = CustomerFeatureEngineer()
    
    # Engineer features
    features = feature_engineer.engineer_features(df)
    
    # Display results
    print("Feature Engineering Results:")
    print(f"Shape: {features.shape}")
    print(f"Features: {list(features.columns)}")
    print(features.head())
    
    # Generate summary
    summary = feature_engineer.generate_feature_summary(features)
    print(f"\nSummary: {summary['total_customers']} customers, {summary['total_features']} features")