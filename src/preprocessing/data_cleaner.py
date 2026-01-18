"""
Data Cleaner for Customer Segmentation Pipeline
Handles data cleaning, preprocessing, and transformation of credit card transaction data.
"""

import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
import yaml
from sklearn.preprocessing import StandardScaler, RobustScaler, LabelEncoder
from sklearn.impute import SimpleImputer, KNNImputer
import warnings
warnings.filterwarnings('ignore')

class DataCleaner:
    """
    Comprehensive data cleaning and preprocessing for customer segmentation.
    """
    
    def __init__(self, config_path: str = "config/data_config.yaml"):
        """
        Initialize data cleaner with configuration.
        
        Args:
            config_path: Path to data configuration file
        """
        self.logger = logging.getLogger(__name__)
        self.config = self._load_config(config_path)
        self.quality_config = self.config.get('data_quality', {})
        self.processing_config = self.config.get('processing', {})
        
        # Initialize processors
        self.scalers = {}
        self.imputers = {}
        self.encoders = {}
        
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        try:
            with open(config_path, 'r') as file:
                return yaml.safe_load(file)
        except FileNotFoundError:
            self.logger.error(f"Configuration file not found: {config_path}")
            raise
        except yaml.YAMLError as e:
            self.logger.error(f"Error parsing configuration file: {e}")
            raise
    
    def clean_dataset(self, df: pd.DataFrame, 
                     remove_duplicates: bool = True,
                     handle_missing: bool = True,
                     handle_outliers: bool = True) -> pd.DataFrame:
        """
        Perform comprehensive data cleaning.
        
        Args:
            df: Input DataFrame
            remove_duplicates: Whether to remove duplicate records
            handle_missing: Whether to handle missing values
            handle_outliers: Whether to handle outliers
            
        Returns:
            Cleaned DataFrame
        """
        try:
            self.logger.info("Starting comprehensive data cleaning")
            original_size = len(df)
            
            # Make a copy to avoid modifying original data
            cleaned_df = df.copy()
            
            # 1. Remove duplicates
            if remove_duplicates:
                cleaned_df = self._remove_duplicates(cleaned_df)
                self.logger.info(f"Removed {original_size - len(cleaned_df)} duplicate records")
            
            # 2. Handle missing values
            if handle_missing:
                cleaned_df = self._handle_missing_values(cleaned_df)
                self.logger.info("Handled missing values")
            
            # 3. Fix data types
            cleaned_df = self._fix_data_types(cleaned_df)
            self.logger.info("Fixed data types")
            
            # 4. Handle outliers
            if handle_outliers:
                cleaned_df = self._handle_outliers(cleaned_df)
                self.logger.info("Handled outliers")
            
            # 5. Apply business rules
            cleaned_df = self._apply_business_rules(cleaned_df)
            self.logger.info("Applied business rules")
            
            # 6. Standardize text fields
            cleaned_df = self._standardize_text_fields(cleaned_df)
            self.logger.info("Standardized text fields")
            
            final_size = len(cleaned_df)
            removed_records = original_size - final_size
            removal_percentage = (removed_records / original_size) * 100
            
            self.logger.info(f"Data cleaning completed. Removed {removed_records} records ({removal_percentage:.2f}%)")
            
            return cleaned_df
            
        except Exception as e:
            self.logger.error(f"Data cleaning failed: {e}")
            raise
    
    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate records."""
        try:
            # Remove exact duplicates
            df_no_duplicates = df.drop_duplicates(keep='first')
            
            # Remove duplicates based on transaction_id if available
            if 'transaction_id' in df.columns:
                df_no_duplicates = df_no_duplicates.drop_duplicates(subset=['transaction_id'], keep='first')
            
            return df_no_duplicates
            
        except Exception as e:
            self.logger.error(f"Failed to remove duplicates: {e}")
            return df
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values based on configuration."""
        try:
            missing_config = self.quality_config.get('missing_values', {})
            
            for column in df.columns:
                if df[column].isnull().any():
                    strategy = missing_config.get(column, 'ignore')
                    
                    if strategy == 'fail':
                        # Remove rows with missing values in critical columns
                        df = df.dropna(subset=[column])
                        self.logger.info(f"Removed rows with missing {column}")
                        
                    elif strategy == 'impute':
                        if df[column].dtype in ['int64', 'float64']:
                            # Use median for numerical columns
                            imputer = SimpleImputer(strategy='median')
                            df[column] = imputer.fit_transform(df[[column]]).flatten()
                        else:
                            # Use mode for categorical columns
                            mode_value = df[column].mode().iloc[0] if not df[column].mode().empty else 'Unknown'
                            df[column] = df[column].fillna(mode_value)
                        
                        self.logger.info(f"Imputed missing values in {column}")
            
            return df
            
        except Exception as e:
            self.logger.error(f"Failed to handle missing values: {e}")
            return df
    
    def _fix_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fix data types according to schema configuration."""
        try:
            schema_config = self.config.get('schema', {})
            dtypes = schema_config.get('dtypes', {})
            
            for column, expected_type in dtypes.items():
                if column in df.columns:
                    try:
                        if expected_type == 'datetime':
                            df[column] = pd.to_datetime(df[column], errors='coerce')
                        elif expected_type == 'float64':
                            df[column] = pd.to_numeric(df[column], errors='coerce')
                        elif expected_type == 'int64':
                            # Convert to float first to handle NaN, then to int
                            df[column] = pd.to_numeric(df[column], errors='coerce')
                            df[column] = df[column].fillna(0).astype('int64')
                        elif expected_type == 'string':
                            df[column] = df[column].astype(str)
                            
                    except Exception as e:
                        self.logger.warning(f"Failed to convert {column} to {expected_type}: {e}")
            
            return df
            
        except Exception as e:
            self.logger.error(f"Failed to fix data types: {e}")
            return df
    
    def _handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle outliers in numerical columns."""
        try:
            numeric_columns = df.select_dtypes(include=[np.number]).columns
            
            for column in numeric_columns:
                if column == 'transaction_amount':
                    # Special handling for transaction amounts
                    Q1 = df[column].quantile(0.25)
                    Q3 = df[column].quantile(0.75)
                    IQR = Q3 - Q1
                    
                    # Use more conservative bounds for transaction amounts
                    lower_bound = Q1 - 3 * IQR
                    upper_bound = Q3 + 3 * IQR
                    
                    # Cap outliers instead of removing them
                    df[column] = np.where(df[column] < lower_bound, lower_bound, df[column])
                    df[column] = np.where(df[column] > upper_bound, upper_bound, df[column])
                    
                    # Ensure positive values
                    df[column] = np.maximum(df[column], 0.01)
                    
                    self.logger.info(f"Capped outliers in {column}")
                
                elif len(df[column].dropna()) > 100:  # Only for columns with enough data
                    # Standard IQR method for other numerical columns
                    Q1 = df[column].quantile(0.25)
                    Q3 = df[column].quantile(0.75)
                    IQR = Q3 - Q1
                    
                    lower_bound = Q1 - 1.5 * IQR
                    upper_bound = Q3 + 1.5 * IQR
                    
                    # Remove extreme outliers
                    outlier_mask = (df[column] < lower_bound) | (df[column] > upper_bound)
                    outlier_count = outlier_mask.sum()
                    
                    if outlier_count > 0 and outlier_count < len(df) * 0.05:  # Less than 5% outliers
                        df = df[~outlier_mask]
                        self.logger.info(f"Removed {outlier_count} outliers from {column}")
            
            return df
            
        except Exception as e:
            self.logger.error(f"Failed to handle outliers: {e}")
            return df
    
    def _apply_business_rules(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply business-specific data cleaning rules."""
        try:
            # Rule 1: Remove transactions with non-positive amounts
            if 'transaction_amount' in df.columns:
                original_size = len(df)
                df = df[df['transaction_amount'] > 0]
                removed = original_size - len(df)
                if removed > 0:
                    self.logger.info(f"Removed {removed} transactions with non-positive amounts")
            
            # Rule 2: Remove transactions with future dates
            if 'transaction_date' in df.columns:
                try:
                    future_mask = df['transaction_date'] > datetime.now()
                    future_count = future_mask.sum()
                    if future_count > 0:
                        df = df[~future_mask]
                        self.logger.info(f"Removed {future_count} transactions with future dates")
                except:
                    pass
            
            # Rule 3: Remove transactions older than configured threshold
            if 'transaction_date' in df.columns:
                try:
                    cutoff_date = datetime(2020, 1, 1)  # Configurable
                    old_mask = df['transaction_date'] < cutoff_date
                    old_count = old_mask.sum()
                    if old_count > 0:
                        df = df[~old_mask]
                        self.logger.info(f"Removed {old_count} transactions older than {cutoff_date.date()}")
                except:
                    pass
            
            # Rule 4: Validate customer ID format
            if 'customer_id' in df.columns:
                valid_id_mask = df['customer_id'].str.match(r'^[A-Za-z0-9_-]+$', na=False)
                invalid_count = (~valid_id_mask).sum()
                if invalid_count > 0:
                    df = df[valid_id_mask]
                    self.logger.info(f"Removed {invalid_count} records with invalid customer IDs")
            
            return df
            
        except Exception as e:
            self.logger.error(f"Failed to apply business rules: {e}")
            return df
    
    def _standardize_text_fields(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize text fields for consistency."""
        try:
            text_columns = ['merchant_category', 'merchant_name', 'card_type']
            
            for column in text_columns:
                if column in df.columns:
                    # Convert to uppercase and strip whitespace
                    df[column] = df[column].astype(str).str.upper().str.strip()
                    
                    # Replace multiple spaces with single space
                    df[column] = df[column].str.replace(r'\s+', ' ', regex=True)
                    
                    # Handle special cases for merchant categories
                    if column == 'merchant_category':
                        df[column] = self._standardize_merchant_categories(df[column])
                    
                    self.logger.info(f"Standardized text field: {column}")
            
            return df
            
        except Exception as e:
            self.logger.error(f"Failed to standardize text fields: {e}")
            return df
    
    def _standardize_merchant_categories(self, categories: pd.Series) -> pd.Series:
        """Standardize merchant categories using mapping rules."""
        try:
            category_mapping = self.config.get('category_mapping', {})
            
            # Create a reverse mapping from specific categories to standard categories
            standard_mapping = {}
            for standard_category, specific_categories in category_mapping.items():
                for specific_category in specific_categories:
                    standard_mapping[specific_category.upper()] = specific_category.upper()
            
            # Apply standardization
            standardized = categories.map(standard_mapping).fillna(categories)
            
            return standardized
            
        except Exception as e:
            self.logger.error(f"Failed to standardize merchant categories: {e}")
            return categories
    
    def prepare_for_feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare cleaned data for feature engineering.
        
        Args:
            df: Cleaned DataFrame
            
        Returns:
            DataFrame ready for feature engineering
        """
        try:
            self.logger.info("Preparing data for feature engineering")
            
            prepared_df = df.copy()
            
            # Sort by customer and date for time-series features
            if all(col in prepared_df.columns for col in ['customer_id', 'transaction_date']):
                prepared_df = prepared_df.sort_values(['customer_id', 'transaction_date'])
                prepared_df = prepared_df.reset_index(drop=True)
            
            # Create derived date features
            if 'transaction_date' in prepared_df.columns:
                prepared_df['year'] = prepared_df['transaction_date'].dt.year
                prepared_df['month'] = prepared_df['transaction_date'].dt.month
                prepared_df['day_of_week'] = prepared_df['transaction_date'].dt.dayofweek
                prepared_df['is_weekend'] = prepared_df['day_of_week'].isin([5, 6]).astype(int)
                prepared_df['hour'] = prepared_df['transaction_date'].dt.hour if prepared_df['transaction_date'].dt.hour.notna().any() else 12
            
            # Create transaction size categories
            if 'transaction_amount' in prepared_df.columns:
                thresholds = self.processing_config.get('spending_thresholds', {})
                prepared_df['transaction_size'] = pd.cut(
                    prepared_df['transaction_amount'],
                    bins=[0, thresholds.get('low_value', 25), 
                          thresholds.get('medium_value', 100),
                          thresholds.get('high_value', 500),
                          float('inf')],
                    labels=['small', 'medium', 'large', 'very_large'],
                    include_lowest=True
                )
            
            # Map merchant categories to business categories
            if 'merchant_category' in prepared_df.columns:
                prepared_df['business_category'] = self._map_to_business_categories(prepared_df['merchant_category'])
            
            self.logger.info(f"Prepared {len(prepared_df)} records for feature engineering")
            return prepared_df
            
        except Exception as e:
            self.logger.error(f"Failed to prepare data for feature engineering: {e}")
            raise
    
    def _map_to_business_categories(self, categories: pd.Series) -> pd.Series:
        """Map merchant categories to business categories."""
        try:
            category_mapping = self.config.get('category_mapping', {})
            
            # Create reverse mapping
            business_mapping = {}
            for business_category, merchant_categories in category_mapping.items():
                for merchant_category in merchant_categories:
                    business_mapping[merchant_category.upper()] = business_category
            
            # Apply mapping
            business_categories = categories.str.upper().map(business_mapping)
            business_categories = business_categories.fillna('other')
            
            return business_categories
            
        except Exception as e:
            self.logger.error(f"Failed to map business categories: {e}")
            return categories
    
    def validate_cleaned_data(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Validate cleaned data quality.
        
        Args:
            df: Cleaned DataFrame
            
        Returns:
            Validation report
        """
        try:
            validation_report = {
                'is_valid': True,
                'total_records': len(df),
                'validation_checks': {},
                'warnings': [],
                'timestamp': datetime.now().isoformat()
            }
            
            # Check 1: No missing values in critical columns
            required_columns = self.config.get('schema', {}).get('required_columns', [])
            for column in required_columns:
                if column in df.columns:
                    missing_count = df[column].isnull().sum()
                    validation_report['validation_checks'][f'{column}_missing'] = {
                        'passed': missing_count == 0,
                        'missing_count': int(missing_count)
                    }
                    if missing_count > 0:
                        validation_report['is_valid'] = False
            
            # Check 2: Data types are correct
            schema_dtypes = self.config.get('schema', {}).get('dtypes', {})
            for column, expected_type in schema_dtypes.items():
                if column in df.columns:
                    actual_type = str(df[column].dtype)
                    type_match = self._check_type_compatibility(actual_type, expected_type)
                    validation_report['validation_checks'][f'{column}_type'] = {
                        'passed': type_match,
                        'expected': expected_type,
                        'actual': actual_type
                    }
                    if not type_match:
                        validation_report['warnings'].append(f"Type mismatch in {column}: expected {expected_type}, got {actual_type}")
            
            # Check 3: Value ranges are valid
            if 'transaction_amount' in df.columns:
                positive_amounts = (df['transaction_amount'] > 0).all()
                validation_report['validation_checks']['positive_amounts'] = {
                    'passed': positive_amounts,
                    'negative_count': int((df['transaction_amount'] <= 0).sum())
                }
                if not positive_amounts:
                    validation_report['is_valid'] = False
            
            # Check 4: Date ranges are reasonable
            if 'transaction_date' in df.columns:
                try:
                    min_date = df['transaction_date'].min()
                    max_date = df['transaction_date'].max()
                    current_date = datetime.now()
                    
                    reasonable_dates = (min_date >= datetime(2020, 1, 1)) and (max_date <= current_date)
                    validation_report['validation_checks']['reasonable_dates'] = {
                        'passed': reasonable_dates,
                        'date_range': f"{min_date.date()} to {max_date.date()}"
                    }
                    if not reasonable_dates:
                        validation_report['warnings'].append("Date range may be unreasonable")
                except:
                    validation_report['validation_checks']['reasonable_dates'] = {
                        'passed': False,
                        'error': 'Could not validate dates'
                    }
            
            # Check 5: No duplicate transaction IDs
            if 'transaction_id' in df.columns:
                duplicate_count = df['transaction_id'].duplicated().sum()
                validation_report['validation_checks']['unique_transaction_ids'] = {
                    'passed': duplicate_count == 0,
                    'duplicate_count': int(duplicate_count)
                }
                if duplicate_count > 0:
                    validation_report['warnings'].append(f"Found {duplicate_count} duplicate transaction IDs")
            
            return validation_report
            
        except Exception as e:
            self.logger.error(f"Data validation failed: {e}")
            return {'is_valid': False, 'error': str(e)}
    
    def _check_type_compatibility(self, actual_type: str, expected_type: str) -> bool:
        """Check if actual data type is compatible with expected type."""
        type_compatibility = {
            'string': ['object', 'string'],
            'float64': ['float64', 'int64', 'float32'],
            'int64': ['int64', 'int32', 'int8', 'int16'],
            'datetime': ['datetime64[ns]', 'datetime64', 'object'],
            'bool': ['bool', 'boolean']
        }
        
        compatible_types = type_compatibility.get(expected_type, [expected_type])
        return any(compatible in actual_type for compatible in compatible_types)
    
    def get_cleaning_summary(self, original_df: pd.DataFrame, 
                           cleaned_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate summary of data cleaning operations.
        
        Args:
            original_df: Original DataFrame before cleaning
            cleaned_df: DataFrame after cleaning
            
        Returns:
            Cleaning summary report
        """
        try:
            summary = {
                'original_records': len(original_df),
                'cleaned_records': len(cleaned_df),
                'records_removed': len(original_df) - len(cleaned_df),
                'removal_percentage': round(((len(original_df) - len(cleaned_df)) / len(original_df)) * 100, 2),
                'memory_reduction_mb': round(
                    (original_df.memory_usage(deep=True).sum() - cleaned_df.memory_usage(deep=True).sum()) / (1024 * 1024), 2
                ),
                'column_changes': {},
                'quality_improvements': {}
            }
            
            # Analyze column changes
            for column in original_df.columns:
                if column in cleaned_df.columns:
                    original_nulls = original_df[column].isnull().sum()
                    cleaned_nulls = cleaned_df[column].isnull().sum()
                    
                    summary['column_changes'][column] = {
                        'original_nulls': int(original_nulls),
                        'cleaned_nulls': int(cleaned_nulls),
                        'nulls_removed': int(original_nulls - cleaned_nulls)
                    }
            
            # Calculate quality improvements
            if 'transaction_amount' in cleaned_df.columns:
                original_negatives = (original_df['transaction_amount'] <= 0).sum() if 'transaction_amount' in original_df.columns else 0
                cleaned_negatives = (cleaned_df['transaction_amount'] <= 0).sum()
                summary['quality_improvements']['negative_amounts_removed'] = int(original_negatives - cleaned_negatives)
            
            return summary
            
        except Exception as e:
            self.logger.error(f"Failed to generate cleaning summary: {e}")
            return {}


# Example usage and testing
if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create sample data with quality issues
    np.random.seed(42)
    n_records = 1000
    
    sample_data = pd.DataFrame({
        'customer_id': ['CUST' + str(i).zfill(3) for i in range(n_records)] + [None] * 50,  # Some missing IDs
        'transaction_id': ['TXN' + str(i).zfill(6) for i in range(n_records + 50)],
        'transaction_date': pd.date_range('2024-01-01', periods=n_records + 50, freq='H'),
        'transaction_amount': np.concatenate([
            np.random.lognormal(3, 1, n_records),  # Normal amounts
            [-100] * 30,  # Negative amounts
            [np.nan] * 20  # Missing amounts
        ]),
        'merchant_category': np.random.choice(['grocery stores', 'RESTAURANTS', 'gas   stations'], n_records + 50),
        'merchant_name': ['Merchant ' + str(i % 100) for i in range(n_records + 50)]
    })
    
    # Add some duplicates
    sample_data = pd.concat([sample_data, sample_data.head(20)])
    
    print(f"Original data: {len(sample_data)} records")
    print(f"Missing values: {sample_data.isnull().sum().sum()}")
    print(f"Negative amounts: {(sample_data['transaction_amount'] <= 0).sum()}")
    
    # Clean the data
    cleaner = DataCleaner()
    cleaned_data = cleaner.clean_dataset(sample_data)
    
    print(f"\nCleaned data: {len(cleaned_data)} records")
    print(f"Missing values: {cleaned_data.isnull().sum().sum()}")
    print(f"Negative amounts: {(cleaned_data['transaction_amount'] <= 0).sum()}")
    
    # Validate cleaned data
    validation_report = cleaner.validate_cleaned_data(cleaned_data)
    print(f"\nValidation passed: {validation_report['is_valid']}")
    print(f"Warnings: {len(validation_report.get('warnings', []))}")
    
    # Generate cleaning summary
    summary = cleaner.get_cleaning_summary(sample_data, cleaned_data)
    print(f"\nRemoved {summary['records_removed']} records ({summary['removal_percentage']:.1f}%)")
    print(f"Memory reduction: {summary['memory_reduction_mb']:.1f} MB")