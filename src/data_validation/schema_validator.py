"""
Schema Validator for Customer Segmentation Pipeline
Validates data schema and ensures data consistency for credit card transaction data.
"""

import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
import yaml
import cerberus
from jsonschema import validate, ValidationError
import re

class SchemaValidator:
    """
    Validates data schema and enforces data quality standards.
    """
    
    def __init__(self, config_path: str = "config/data_config.yaml"):
        """
        Initialize schema validator with configuration.
        
        Args:
            config_path: Path to data configuration file
        """
        self.logger = logging.getLogger(__name__)
        self.config = self._load_config(config_path)
        self.schema_config = self.config.get('schema', {})
        self.quality_config = self.config.get('data_quality', {})
        
        # Define validation schema
        self.validation_schema = self._create_validation_schema()
        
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
    
    def _create_validation_schema(self) -> Dict[str, Any]:
        """
        Create Cerberus validation schema from configuration.
        
        Returns:
            Validation schema dictionary
        """
        required_columns = self.schema_config.get('required_columns', [])
        optional_columns = self.schema_config.get('optional_columns', [])
        dtypes = self.schema_config.get('dtypes', {})
        
        schema = {}
        
        # Define validation rules for each column
        for column in required_columns + optional_columns:
            is_required = column in required_columns
            column_type = dtypes.get(column, 'string')
            
            column_schema = {
                'required': is_required,
                'type': self._map_pandas_to_cerberus_type(column_type)
            }
            
            # Add specific validation rules
            if column == 'customer_id':
                column_schema.update({
                    'minlength': 1,
                    'maxlength': 50,
                    'regex': r'^[A-Za-z0-9_-]+$'
                })
            elif column == 'transaction_id':
                column_schema.update({
                    'minlength': 1,
                    'maxlength': 100,
                    'regex': r'^[A-Za-z0-9_-]+$'
                })
            elif column == 'transaction_amount':
                column_schema.update({
                    'min': 0.01,
                    'max': 50000.0
                })
            elif column == 'merchant_category':
                column_schema.update({
                    'allowed': self._get_allowed_categories()
                })
            
            schema[column] = column_schema
        
        return schema
    
    def _map_pandas_to_cerberus_type(self, pandas_type: str) -> str:
        """Map pandas data types to Cerberus types."""
        type_mapping = {
            'string': 'string',
            'float64': 'number',
            'int64': 'integer',
            'datetime': 'datetime',
            'bool': 'boolean'
        }
        return type_mapping.get(pandas_type, 'string')
    
    def _get_allowed_categories(self) -> List[str]:
        """Get list of allowed merchant categories."""
        category_mapping = self.config.get('category_mapping', {})
        allowed_categories = []
        
        for category_type, categories in category_mapping.items():
            allowed_categories.extend(categories)
        
        return allowed_categories
    
    def validate_schema(self, df: pd.DataFrame) -> Tuple[bool, Dict[str, Any]]:
        """
        Validate DataFrame schema.
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Tuple of (is_valid, validation_report)
        """
        validation_report = {
            'is_valid': True,
            'errors': [],
            'warnings': [],
            'summary': {
                'total_records': len(df),
                'columns_found': list(df.columns),
                'validation_timestamp': datetime.now().isoformat()
            }
        }
        
        try:
            # Check required columns
            required_columns = self.schema_config.get('required_columns', [])
            missing_columns = set(required_columns) - set(df.columns)
            
            if missing_columns:
                validation_report['errors'].append({
                    'type': 'missing_columns',
                    'message': f"Missing required columns: {list(missing_columns)}",
                    'columns': list(missing_columns)
                })
                validation_report['is_valid'] = False
            
            # Check for unexpected columns
            expected_columns = set(required_columns + self.schema_config.get('optional_columns', []))
            unexpected_columns = set(df.columns) - expected_columns
            
            if unexpected_columns:
                validation_report['warnings'].append({
                    'type': 'unexpected_columns',
                    'message': f"Unexpected columns found: {list(unexpected_columns)}",
                    'columns': list(unexpected_columns)
                })
            
            # Validate data types
            dtype_errors = self._validate_data_types(df)
            if dtype_errors:
                validation_report['errors'].extend(dtype_errors)
                validation_report['is_valid'] = False
            
            # Validate value ranges
            range_errors = self._validate_value_ranges(df)
            if range_errors:
                validation_report['errors'].extend(range_errors)
                validation_report['is_valid'] = False
            
            # Validate business rules
            business_errors = self._validate_business_rules(df)
            if business_errors:
                validation_report['errors'].extend(business_errors)
                validation_report['is_valid'] = False
            
            self.logger.info(f"Schema validation completed. Valid: {validation_report['is_valid']}")
            return validation_report['is_valid'], validation_report
            
        except Exception as e:
            self.logger.error(f"Schema validation failed: {e}")
            validation_report['errors'].append({
                'type': 'validation_exception',
                'message': f"Validation process failed: {str(e)}"
            })
            validation_report['is_valid'] = False
            return False, validation_report
    
    def _validate_data_types(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Validate data types of DataFrame columns."""
        errors = []
        dtypes = self.schema_config.get('dtypes', {})
        
        for column, expected_type in dtypes.items():
            if column not in df.columns:
                continue
            
            try:
                if expected_type == 'datetime':
                    # Check if column can be parsed as datetime
                    pd.to_datetime(df[column].dropna(), errors='raise')
                elif expected_type == 'float64':
                    # Check if column can be converted to float
                    pd.to_numeric(df[column].dropna(), errors='raise')
                elif expected_type == 'int64':
                    # Check if column can be converted to int
                    pd.to_numeric(df[column].dropna(), errors='raise', downcast='integer')
                
            except (ValueError, TypeError) as e:
                errors.append({
                    'type': 'data_type_error',
                    'column': column,
                    'expected_type': expected_type,
                    'message': f"Column '{column}' cannot be converted to {expected_type}: {str(e)}"
                })
        
        return errors
    
    def _validate_value_ranges(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Validate value ranges for specific columns."""
        errors = []
        value_ranges = self.quality_config.get('value_ranges', {})
        
        for column, range_config in value_ranges.items():
            if column not in df.columns:
                continue
            
            try:
                # Check minimum value
                if 'min' in range_config:
                    min_value = range_config['min']
                    invalid_count = (df[column] < min_value).sum()
                    if invalid_count > 0:
                        errors.append({
                            'type': 'value_range_error',
                            'column': column,
                            'rule': 'minimum',
                            'expected': min_value,
                            'invalid_count': int(invalid_count),
                            'message': f"Column '{column}' has {invalid_count} values below minimum {min_value}"
                        })
                
                # Check maximum value
                if 'max' in range_config:
                    max_value = range_config['max']
                    invalid_count = (df[column] > max_value).sum()
                    if invalid_count > 0:
                        errors.append({
                            'type': 'value_range_error',
                            'column': column,
                            'rule': 'maximum',
                            'expected': max_value,
                            'invalid_count': int(invalid_count),
                            'message': f"Column '{column}' has {invalid_count} values above maximum {max_value}"
                        })
                        
            except Exception as e:
                errors.append({
                    'type': 'range_validation_error',
                    'column': column,
                    'message': f"Failed to validate range for column '{column}': {str(e)}"
                })
        
        return errors
    
    def _validate_business_rules(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Validate business-specific rules."""
        errors = []
        
        try:
            # Rule 1: Transaction amount must be positive
            if 'transaction_amount' in df.columns:
                negative_count = (df['transaction_amount'] <= 0).sum()
                if negative_count > 0:
                    errors.append({
                        'type': 'business_rule_error',
                        'rule': 'positive_transaction_amount',
                        'invalid_count': int(negative_count),
                        'message': f"Found {negative_count} transactions with non-positive amounts"
                    })
            
            # Rule 2: Transaction date should be within reasonable range
            if 'transaction_date' in df.columns:
                try:
                    dates = pd.to_datetime(df['transaction_date'], errors='coerce')
                    current_date = datetime.now()
                    future_dates = (dates > current_date).sum()
                    old_dates = (dates < datetime(2020, 1, 1)).sum()
                    
                    if future_dates > 0:
                        errors.append({
                            'type': 'business_rule_error',
                            'rule': 'future_transaction_date',
                            'invalid_count': int(future_dates),
                            'message': f"Found {future_dates} transactions with future dates"
                        })
                    
                    if old_dates > 0:
                        errors.append({
                            'type': 'business_rule_error',
                            'rule': 'old_transaction_date',
                            'invalid_count': int(old_dates),
                            'message': f"Found {old_dates} transactions before 2020"
                        })
                        
                except Exception as e:
                    errors.append({
                        'type': 'business_rule_error',
                        'rule': 'transaction_date_validation',
                        'message': f"Failed to validate transaction dates: {str(e)}"
                    })
            
            # Rule 3: Customer ID format validation
            if 'customer_id' in df.columns:
                invalid_ids = df[~df['customer_id'].str.match(r'^[A-Za-z0-9_-]+$', na=False)]
                if len(invalid_ids) > 0:
                    errors.append({
                        'type': 'business_rule_error',
                        'rule': 'customer_id_format',
                        'invalid_count': len(invalid_ids),
                        'message': f"Found {len(invalid_ids)} customer IDs with invalid format"
                    })
            
            # Rule 4: Duplicate transaction IDs
            if 'transaction_id' in df.columns:
                duplicate_count = df['transaction_id'].duplicated().sum()
                if duplicate_count > 0:
                    errors.append({
                        'type': 'business_rule_error',
                        'rule': 'duplicate_transaction_id',
                        'invalid_count': int(duplicate_count),
                        'message': f"Found {duplicate_count} duplicate transaction IDs"
                    })
            
        except Exception as e:
            errors.append({
                'type': 'business_rule_validation_error',
                'message': f"Business rule validation failed: {str(e)}"
            })
        
        return errors
    
    def validate_merchant_categories(self, df: pd.DataFrame) -> Tuple[bool, Dict[str, Any]]:
        """
        Validate merchant categories against known categories.
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Tuple of (is_valid, validation_report)
        """
        validation_report = {
            'is_valid': True,
            'unknown_categories': [],
            'category_distribution': {},
            'mapped_categories': {},
            'total_transactions': len(df)
        }
        
        try:
            if 'merchant_category' not in df.columns:
                validation_report['is_valid'] = False
                validation_report['error'] = "merchant_category column not found"
                return False, validation_report
            
            # Get category mapping
            category_mapping = self.config.get('category_mapping', {})
            all_known_categories = []
            for category_type, categories in category_mapping.items():
                all_known_categories.extend(categories)
            
            # Find unknown categories
            unique_categories = df['merchant_category'].unique()
            unknown_categories = [cat for cat in unique_categories if cat not in all_known_categories]
            
            validation_report['unknown_categories'] = unknown_categories
            validation_report['category_distribution'] = df['merchant_category'].value_counts().to_dict()
            
            # Map categories to business categories
            mapped_categories = {}
            for category_type, categories in category_mapping.items():
                mapped_count = df[df['merchant_category'].isin(categories)]['merchant_category'].value_counts()
                if not mapped_count.empty:
                    mapped_categories[category_type] = mapped_count.to_dict()
            
            validation_report['mapped_categories'] = mapped_categories
            
            # Consider validation failed if too many unknown categories
            unknown_ratio = len(unknown_categories) / len(unique_categories) if unique_categories.size > 0 else 0
            if unknown_ratio > 0.2:  # More than 20% unknown categories
                validation_report['is_valid'] = False
                validation_report['warning'] = f"High ratio of unknown categories: {unknown_ratio:.2%}"
            
            self.logger.info(f"Category validation completed. Unknown categories: {len(unknown_categories)}")
            return validation_report['is_valid'], validation_report
            
        except Exception as e:
            self.logger.error(f"Category validation failed: {e}")
            validation_report['is_valid'] = False
            validation_report['error'] = str(e)
            return False, validation_report
    
    def generate_data_profile(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate comprehensive data profile.
        
        Args:
            df: DataFrame to profile
            
        Returns:
            Data profile dictionary
        """
        try:
            profile = {
                'basic_stats': {
                    'total_records': len(df),
                    'total_columns': len(df.columns),
                    'memory_usage_mb': round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2),
                    'duplicated_records': int(df.duplicated().sum())
                },
                'column_profiles': {},
                'data_quality_metrics': {}
            }
            
            # Profile each column
            for column in df.columns:
                column_profile = {
                    'data_type': str(df[column].dtype),
                    'non_null_count': int(df[column].count()),
                    'null_count': int(df[column].isnull().sum()),
                    'null_percentage': round(df[column].isnull().sum() / len(df) * 100, 2),
                    'unique_count': int(df[column].nunique())
                }
                
                # Add statistics for numeric columns
                if df[column].dtype in ['int64', 'float64']:
                    column_profile.update({
                        'mean': float(df[column].mean()) if not df[column].empty else 0,
                        'std': float(df[column].std()) if not df[column].empty else 0,
                        'min': float(df[column].min()) if not df[column].empty else 0,
                        'max': float(df[column].max()) if not df[column].empty else 0,
                        'quartiles': {
                            'q25': float(df[column].quantile(0.25)) if not df[column].empty else 0,
                            'q50': float(df[column].quantile(0.50)) if not df[column].empty else 0,
                            'q75': float(df[column].quantile(0.75)) if not df[column].empty else 0
                        }
                    })
                
                # Add top values for categorical columns
                if df[column].dtype == 'object' or df[column].nunique() < 100:
                    top_values = df[column].value_counts().head(10).to_dict()
                    column_profile['top_values'] = {str(k): int(v) for k, v in top_values.items()}
                
                profile['column_profiles'][column] = column_profile
            
            # Calculate data quality metrics
            total_cells = len(df) * len(df.columns)
            missing_cells = df.isnull().sum().sum()
            
            profile['data_quality_metrics'] = {
                'completeness_score': round((total_cells - missing_cells) / total_cells * 100, 2),
                'uniqueness_score': round((len(df) - df.duplicated().sum()) / len(df) * 100, 2),
                'consistency_score': 95.0,  # This would require more complex rules
                'accuracy_score': 90.0      # This would require reference data
            }
            
            return profile
            
        except Exception as e:
            self.logger.error(f"Failed to generate data profile: {e}")
            return {}
    
    def validate_date_consistency(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Validate date consistency across the dataset.
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Date consistency validation report
        """
        report = {
            'is_valid': True,
            'date_range': {},
            'date_gaps': [],
            'date_anomalies': []
        }
        
        try:
            if 'transaction_date' not in df.columns:
                report['error'] = "transaction_date column not found"
                return report
            
            # Convert to datetime
            dates = pd.to_datetime(df['transaction_date'], errors='coerce')
            valid_dates = dates.dropna()
            
            if valid_dates.empty:
                report['is_valid'] = False
                report['error'] = "No valid dates found"
                return report
            
            # Date range analysis
            report['date_range'] = {
                'earliest': valid_dates.min().isoformat(),
                'latest': valid_dates.max().isoformat(),
                'span_days': (valid_dates.max() - valid_dates.min()).days,
                'invalid_dates': int(dates.isnull().sum())
            }
            
            # Find date gaps (days with no transactions)
            date_range = pd.date_range(valid_dates.min(), valid_dates.max())
            transaction_dates = set(valid_dates.dt.date)
            all_dates = set(date_range.date)
            missing_dates = all_dates - transaction_dates
            
            if missing_dates:
                report['date_gaps'] = [d.isoformat() for d in sorted(missing_dates)][:50]  # Limit to 50
            
            # Detect anomalies (days with unusually high/low transaction counts)
            daily_counts = valid_dates.dt.date.value_counts()
            mean_count = daily_counts.mean()
            std_count = daily_counts.std()
            
            anomaly_threshold = 3 * std_count
            anomalies = daily_counts[abs(daily_counts - mean_count) > anomaly_threshold]
            
            if not anomalies.empty:
                report['date_anomalies'] = [
                    {'date': d.isoformat(), 'transaction_count': int(count)}
                    for d, count in anomalies.items()
                ]
            
            return report
            
        except Exception as e:
            self.logger.error(f"Date consistency validation failed: {e}")
            report['is_valid'] = False
            report['error'] = str(e)
            return report


# Example usage and testing
if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create sample data for testing
    sample_data = pd.DataFrame({
        'customer_id': ['CUST001', 'CUST002', 'CUST003', 'CUST004'],
        'transaction_id': ['TXN001', 'TXN002', 'TXN003', 'TXN004'],
        'transaction_date': ['2024-01-01', '2024-01-02', '2024-01-03', '2024-01-04'],
        'transaction_amount': [100.50, 75.25, 200.00, -10.00],  # One invalid negative amount
        'merchant_category': ['GROCERY STORES', 'RESTAURANTS', 'UNKNOWN_CATEGORY', 'PHARMACIES'],
        'merchant_name': ['Store A', 'Restaurant B', 'Store C', 'Pharmacy D']
    })
    
    # Test schema validation
    validator = SchemaValidator()
    
    is_valid, report = validator.validate_schema(sample_data)
    print(f"Schema validation: {'PASSED' if is_valid else 'FAILED'}")
    print(f"Errors: {len(report['errors'])}")
    print(f"Warnings: {len(report['warnings'])}")
    
    # Test category validation
    is_valid, cat_report = validator.validate_merchant_categories(sample_data)
    print(f"Category validation: {'PASSED' if is_valid else 'FAILED'}")
    print(f"Unknown categories: {cat_report['unknown_categories']}")
    
    # Generate data profile
    profile = validator.generate_data_profile(sample_data)
    print(f"Data profile generated with {len(profile['column_profiles'])} column profiles")