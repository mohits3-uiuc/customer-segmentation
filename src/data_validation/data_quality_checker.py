"""
Data Quality Checker for Customer Segmentation Pipeline
Performs comprehensive data quality assessments on credit card transaction data.
"""

import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
import yaml
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class DataQualityChecker:
    """
    Comprehensive data quality checker for credit card transaction data.
    """
    
    def __init__(self, config_path: str = "config/data_config.yaml"):
        """
        Initialize data quality checker.
        
        Args:
            config_path: Path to data configuration file
        """
        self.logger = logging.getLogger(__name__)
        self.config = self._load_config(config_path)
        self.quality_config = self.config.get('data_quality', {})
        
        # Quality thresholds
        self.quality_thresholds = {
            'missing_value_threshold': 0.1,  # 10% max missing values per column
            'outlier_threshold': 3.0,        # 3 standard deviations for outliers
            'duplicate_threshold': 0.05,     # 5% max duplicate records
            'consistency_threshold': 0.95     # 95% min consistency score
        }
        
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
    
    def run_comprehensive_check(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Run comprehensive data quality assessment.
        
        Args:
            df: DataFrame to assess
            
        Returns:
            Comprehensive quality assessment report
        """
        try:
            self.logger.info("Starting comprehensive data quality assessment")
            
            report = {
                'timestamp': datetime.now().isoformat(),
                'dataset_info': {
                    'total_records': len(df),
                    'total_columns': len(df.columns),
                    'memory_usage_mb': round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2)
                },
                'quality_dimensions': {},
                'overall_score': 0.0,
                'recommendations': [],
                'critical_issues': []
            }
            
            # 1. Completeness Assessment
            completeness_result = self.assess_completeness(df)
            report['quality_dimensions']['completeness'] = completeness_result
            
            # 2. Uniqueness Assessment
            uniqueness_result = self.assess_uniqueness(df)
            report['quality_dimensions']['uniqueness'] = uniqueness_result
            
            # 3. Consistency Assessment
            consistency_result = self.assess_consistency(df)
            report['quality_dimensions']['consistency'] = consistency_result
            
            # 4. Accuracy Assessment
            accuracy_result = self.assess_accuracy(df)
            report['quality_dimensions']['accuracy'] = accuracy_result
            
            # 5. Validity Assessment
            validity_result = self.assess_validity(df)
            report['quality_dimensions']['validity'] = validity_result
            
            # 6. Outlier Detection
            outlier_result = self.detect_outliers(df)
            report['quality_dimensions']['outliers'] = outlier_result
            
            # Calculate overall quality score
            report['overall_score'] = self._calculate_overall_score(report['quality_dimensions'])
            
            # Generate recommendations
            report['recommendations'] = self._generate_recommendations(report['quality_dimensions'])
            
            # Identify critical issues
            report['critical_issues'] = self._identify_critical_issues(report['quality_dimensions'])
            
            self.logger.info(f"Data quality assessment completed. Overall score: {report['overall_score']:.2f}")
            return report
            
        except Exception as e:
            self.logger.error(f"Comprehensive quality check failed: {e}")
            raise
    
    def assess_completeness(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Assess data completeness (missing values).
        
        Args:
            df: DataFrame to assess
            
        Returns:
            Completeness assessment report
        """
        try:
            total_cells = len(df) * len(df.columns)
            missing_cells = df.isnull().sum().sum()
            completeness_score = (total_cells - missing_cells) / total_cells * 100
            
            # Column-wise missing value analysis
            column_missing = df.isnull().sum()
            column_missing_pct = (column_missing / len(df) * 100).round(2)
            
            # Identify problematic columns
            problematic_columns = column_missing_pct[column_missing_pct > (self.quality_thresholds['missing_value_threshold'] * 100)]
            
            result = {
                'score': round(completeness_score, 2),
                'total_missing_cells': int(missing_cells),
                'missing_percentage': round((missing_cells / total_cells) * 100, 2),
                'column_missing_counts': column_missing.to_dict(),
                'column_missing_percentages': column_missing_pct.to_dict(),
                'problematic_columns': problematic_columns.to_dict(),
                'is_acceptable': completeness_score >= (100 - self.quality_thresholds['missing_value_threshold'] * 100)
            }
            
            return result
            
        except Exception as e:
            self.logger.error(f"Completeness assessment failed: {e}")
            return {'score': 0.0, 'error': str(e)}
    
    def assess_uniqueness(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Assess data uniqueness (duplicates).
        
        Args:
            df: DataFrame to assess
            
        Returns:
            Uniqueness assessment report
        """
        try:
            total_records = len(df)
            duplicate_records = df.duplicated().sum()
            uniqueness_score = (total_records - duplicate_records) / total_records * 100
            
            # Check for duplicates in key columns
            key_column_duplicates = {}
            key_columns = ['transaction_id', 'customer_id']
            
            for column in key_columns:
                if column in df.columns:
                    duplicates = df[column].duplicated().sum()
                    key_column_duplicates[column] = {
                        'duplicate_count': int(duplicates),
                        'duplicate_percentage': round(duplicates / len(df) * 100, 2)
                    }
            
            # Identify duplicate patterns
            if duplicate_records > 0:
                duplicate_mask = df.duplicated(keep=False)
                duplicate_patterns = df[duplicate_mask].groupby(df.columns.tolist()).size().head(10)
            else:
                duplicate_patterns = pd.Series(dtype=int)
            
            result = {
                'score': round(uniqueness_score, 2),
                'total_duplicates': int(duplicate_records),
                'duplicate_percentage': round(duplicate_records / total_records * 100, 2),
                'key_column_duplicates': key_column_duplicates,
                'duplicate_patterns': duplicate_patterns.to_dict() if not duplicate_patterns.empty else {},
                'is_acceptable': duplicate_records / total_records <= self.quality_thresholds['duplicate_threshold']
            }
            
            return result
            
        except Exception as e:
            self.logger.error(f"Uniqueness assessment failed: {e}")
            return {'score': 0.0, 'error': str(e)}
    
    def assess_consistency(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Assess data consistency.
        
        Args:
            df: DataFrame to assess
            
        Returns:
            Consistency assessment report
        """
        try:
            consistency_issues = []
            consistency_score = 100.0
            
            # Check date format consistency
            if 'transaction_date' in df.columns:
                try:
                    pd.to_datetime(df['transaction_date'], errors='raise')
                except:
                    inconsistent_dates = pd.to_datetime(df['transaction_date'], errors='coerce').isnull().sum()
                    consistency_issues.append({
                        'issue': 'inconsistent_date_format',
                        'column': 'transaction_date',
                        'affected_records': int(inconsistent_dates),
                        'percentage': round(inconsistent_dates / len(df) * 100, 2)
                    })
                    consistency_score -= 10
            
            # Check numeric format consistency
            numeric_columns = df.select_dtypes(include=[np.number]).columns
            for column in numeric_columns:
                if column in df.columns:
                    non_numeric = pd.to_numeric(df[column], errors='coerce').isnull().sum() - df[column].isnull().sum()
                    if non_numeric > 0:
                        consistency_issues.append({
                            'issue': 'inconsistent_numeric_format',
                            'column': column,
                            'affected_records': int(non_numeric),
                            'percentage': round(non_numeric / len(df) * 100, 2)
                        })
                        consistency_score -= 5
            
            # Check categorical value consistency
            if 'merchant_category' in df.columns:
                category_mapping = self.config.get('category_mapping', {})
                known_categories = []
                for categories in category_mapping.values():
                    known_categories.extend(categories)
                
                unknown_categories = df[~df['merchant_category'].isin(known_categories)]['merchant_category'].nunique()
                total_categories = df['merchant_category'].nunique()
                
                if total_categories > 0:
                    unknown_ratio = unknown_categories / total_categories
                    if unknown_ratio > 0.1:  # More than 10% unknown categories
                        consistency_issues.append({
                            'issue': 'inconsistent_category_values',
                            'column': 'merchant_category',
                            'unknown_categories': int(unknown_categories),
                            'total_categories': int(total_categories),
                            'unknown_ratio': round(unknown_ratio * 100, 2)
                        })
                        consistency_score -= 15
            
            # Check ID format consistency
            if 'customer_id' in df.columns:
                # Check if all customer IDs follow expected pattern
                pattern = r'^[A-Za-z0-9_-]+$'
                invalid_ids = ~df['customer_id'].str.match(pattern, na=False)
                invalid_count = invalid_ids.sum()
                
                if invalid_count > 0:
                    consistency_issues.append({
                        'issue': 'inconsistent_id_format',
                        'column': 'customer_id',
                        'affected_records': int(invalid_count),
                        'percentage': round(invalid_count / len(df) * 100, 2)
                    })
                    consistency_score -= 10
            
            result = {
                'score': max(0, round(consistency_score, 2)),
                'issues_found': len(consistency_issues),
                'consistency_issues': consistency_issues,
                'is_acceptable': consistency_score >= (self.quality_thresholds['consistency_threshold'] * 100)
            }
            
            return result
            
        except Exception as e:
            self.logger.error(f"Consistency assessment failed: {e}")
            return {'score': 0.0, 'error': str(e)}
    
    def assess_accuracy(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Assess data accuracy using business rules.
        
        Args:
            df: DataFrame to assess
            
        Returns:
            Accuracy assessment report
        """
        try:
            accuracy_issues = []
            accuracy_score = 100.0
            total_records = len(df)
            
            # Rule 1: Transaction amounts should be positive
            if 'transaction_amount' in df.columns:
                negative_amounts = (df['transaction_amount'] <= 0).sum()
                if negative_amounts > 0:
                    accuracy_issues.append({
                        'rule': 'positive_transaction_amount',
                        'violated_records': int(negative_amounts),
                        'percentage': round(negative_amounts / total_records * 100, 2)
                    })
                    accuracy_score -= (negative_amounts / total_records) * 20
            
            # Rule 2: Transaction dates should not be in the future
            if 'transaction_date' in df.columns:
                try:
                    dates = pd.to_datetime(df['transaction_date'], errors='coerce')
                    future_dates = (dates > datetime.now()).sum()
                    if future_dates > 0:
                        accuracy_issues.append({
                            'rule': 'no_future_dates',
                            'violated_records': int(future_dates),
                            'percentage': round(future_dates / total_records * 100, 2)
                        })
                        accuracy_score -= (future_dates / total_records) * 15
                except:
                    pass
            
            # Rule 3: Reasonable transaction amount ranges
            if 'transaction_amount' in df.columns:
                # Check for extremely high amounts (potential data entry errors)
                high_threshold = df['transaction_amount'].quantile(0.99) * 10  # 10x the 99th percentile
                extreme_amounts = (df['transaction_amount'] > high_threshold).sum()
                if extreme_amounts > 0:
                    accuracy_issues.append({
                        'rule': 'reasonable_transaction_amounts',
                        'violated_records': int(extreme_amounts),
                        'percentage': round(extreme_amounts / total_records * 100, 2),
                        'threshold': float(high_threshold)
                    })
                    accuracy_score -= (extreme_amounts / total_records) * 10
            
            # Rule 4: Customer spending patterns
            if 'customer_id' in df.columns and 'transaction_amount' in df.columns:
                customer_totals = df.groupby('customer_id')['transaction_amount'].sum()
                # Identify customers with suspiciously high spending
                spending_threshold = customer_totals.quantile(0.99) * 5
                suspicious_customers = (customer_totals > spending_threshold).sum()
                if suspicious_customers > 0:
                    accuracy_issues.append({
                        'rule': 'reasonable_customer_spending',
                        'violated_records': int(suspicious_customers),
                        'percentage': round(suspicious_customers / len(customer_totals) * 100, 2),
                        'threshold': float(spending_threshold)
                    })
                    accuracy_score -= min(10, (suspicious_customers / len(customer_totals)) * 20)
            
            result = {
                'score': max(0, round(accuracy_score, 2)),
                'issues_found': len(accuracy_issues),
                'accuracy_issues': accuracy_issues,
                'is_acceptable': accuracy_score >= 85.0  # 85% minimum for accuracy
            }
            
            return result
            
        except Exception as e:
            self.logger.error(f"Accuracy assessment failed: {e}")
            return {'score': 0.0, 'error': str(e)}
    
    def assess_validity(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Assess data validity using domain constraints.
        
        Args:
            df: DataFrame to assess
            
        Returns:
            Validity assessment report
        """
        try:
            validity_issues = []
            validity_score = 100.0
            
            # Check value ranges from configuration
            value_ranges = self.quality_config.get('value_ranges', {})
            
            for column, range_config in value_ranges.items():
                if column not in df.columns:
                    continue
                
                column_issues = 0
                
                # Check minimum value
                if 'min' in range_config:
                    min_violations = (df[column] < range_config['min']).sum()
                    column_issues += min_violations
                    if min_violations > 0:
                        validity_issues.append({
                            'constraint': f'{column}_minimum',
                            'expected': range_config['min'],
                            'violated_records': int(min_violations),
                            'percentage': round(min_violations / len(df) * 100, 2)
                        })
                
                # Check maximum value
                if 'max' in range_config:
                    max_violations = (df[column] > range_config['max']).sum()
                    column_issues += max_violations
                    if max_violations > 0:
                        validity_issues.append({
                            'constraint': f'{column}_maximum',
                            'expected': range_config['max'],
                            'violated_records': int(max_violations),
                            'percentage': round(max_violations / len(df) * 100, 2)
                        })
                
                # Adjust validity score based on violations
                if column_issues > 0:
                    violation_ratio = column_issues / len(df)
                    validity_score -= violation_ratio * 20
            
            # Check date ranges
            date_ranges = self.quality_config.get('date_ranges', {})
            
            for column, date_config in date_ranges.items():
                if column not in df.columns:
                    continue
                
                try:
                    dates = pd.to_datetime(df[column], errors='coerce')
                    valid_dates = dates.dropna()
                    
                    if 'earliest' in date_config:
                        earliest_date = pd.to_datetime(date_config['earliest'])
                        early_violations = (valid_dates < earliest_date).sum()
                        if early_violations > 0:
                            validity_issues.append({
                                'constraint': f'{column}_earliest_date',
                                'expected': date_config['earliest'],
                                'violated_records': int(early_violations),
                                'percentage': round(early_violations / len(df) * 100, 2)
                            })
                            validity_score -= (early_violations / len(df)) * 15
                    
                    if 'latest' in date_config:
                        latest_date = pd.to_datetime(date_config['latest'])
                        late_violations = (valid_dates > latest_date).sum()
                        if late_violations > 0:
                            validity_issues.append({
                                'constraint': f'{column}_latest_date',
                                'expected': date_config['latest'],
                                'violated_records': int(late_violations),
                                'percentage': round(late_violations / len(df) * 100, 2)
                            })
                            validity_score -= (late_violations / len(df)) * 15
                            
                except:
                    validity_issues.append({
                        'constraint': f'{column}_date_parsing',
                        'violated_records': len(df),
                        'percentage': 100.0
                    })
                    validity_score -= 20
            
            result = {
                'score': max(0, round(validity_score, 2)),
                'issues_found': len(validity_issues),
                'validity_issues': validity_issues,
                'is_acceptable': validity_score >= 80.0  # 80% minimum for validity
            }
            
            return result
            
        except Exception as e:
            self.logger.error(f"Validity assessment failed: {e}")
            return {'score': 0.0, 'error': str(e)}
    
    def detect_outliers(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Detect outliers in numerical columns.
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            Outlier detection report
        """
        try:
            outlier_report = {
                'total_outliers': 0,
                'outlier_percentage': 0.0,
                'column_outliers': {},
                'outlier_methods': ['z_score', 'iqr'],
                'is_acceptable': True
            }
            
            numeric_columns = df.select_dtypes(include=[np.number]).columns
            total_outliers = 0
            
            for column in numeric_columns:
                column_data = df[column].dropna()
                if len(column_data) == 0:
                    continue
                
                column_outliers = {
                    'z_score': {'count': 0, 'indices': []},
                    'iqr': {'count': 0, 'indices': []},
                    'combined': {'count': 0, 'percentage': 0.0}
                }
                
                # Z-score method
                try:
                    z_scores = np.abs(stats.zscore(column_data))
                    z_outliers = np.where(z_scores > self.quality_thresholds['outlier_threshold'])[0]
                    column_outliers['z_score'] = {
                        'count': len(z_outliers),
                        'indices': z_outliers.tolist()
                    }
                except:
                    pass
                
                # IQR method
                try:
                    Q1 = column_data.quantile(0.25)
                    Q3 = column_data.quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - 1.5 * IQR
                    upper_bound = Q3 + 1.5 * IQR
                    
                    iqr_outliers = column_data[(column_data < lower_bound) | (column_data > upper_bound)].index.tolist()
                    column_outliers['iqr'] = {
                        'count': len(iqr_outliers),
                        'indices': iqr_outliers,
                        'bounds': {'lower': float(lower_bound), 'upper': float(upper_bound)}
                    }
                except:
                    pass
                
                # Combine outlier methods
                z_indices = set(column_outliers['z_score']['indices'])
                iqr_indices = set(column_outliers['iqr']['indices'])
                combined_outliers = z_indices.union(iqr_indices)
                
                column_outliers['combined'] = {
                    'count': len(combined_outliers),
                    'percentage': round(len(combined_outliers) / len(column_data) * 100, 2)
                }
                
                outlier_report['column_outliers'][column] = column_outliers
                total_outliers += len(combined_outliers)
            
            outlier_report['total_outliers'] = total_outliers
            outlier_report['outlier_percentage'] = round(total_outliers / len(df) * 100, 2) if len(df) > 0 else 0
            outlier_report['is_acceptable'] = outlier_report['outlier_percentage'] <= 10.0  # 10% max outliers
            
            return outlier_report
            
        except Exception as e:
            self.logger.error(f"Outlier detection failed: {e}")
            return {'error': str(e)}
    
    def _calculate_overall_score(self, quality_dimensions: Dict[str, Any]) -> float:
        """Calculate overall data quality score."""
        try:
            scores = []
            weights = {
                'completeness': 0.25,
                'uniqueness': 0.20,
                'consistency': 0.20,
                'accuracy': 0.20,
                'validity': 0.15
            }
            
            for dimension, weight in weights.items():
                if dimension in quality_dimensions and 'score' in quality_dimensions[dimension]:
                    scores.append(quality_dimensions[dimension]['score'] * weight)
            
            return round(sum(scores), 2) if scores else 0.0
            
        except Exception as e:
            self.logger.error(f"Failed to calculate overall score: {e}")
            return 0.0
    
    def _generate_recommendations(self, quality_dimensions: Dict[str, Any]) -> List[str]:
        """Generate data quality improvement recommendations."""
        recommendations = []
        
        try:
            # Completeness recommendations
            if 'completeness' in quality_dimensions:
                completeness = quality_dimensions['completeness']
                if completeness.get('score', 0) < 95:
                    problematic_cols = completeness.get('problematic_columns', {})
                    if problematic_cols:
                        recommendations.append(
                            f"Address missing values in columns: {list(problematic_cols.keys())[:5]}"
                        )
            
            # Uniqueness recommendations
            if 'uniqueness' in quality_dimensions:
                uniqueness = quality_dimensions['uniqueness']
                if uniqueness.get('duplicate_percentage', 0) > 1:
                    recommendations.append("Remove duplicate records to improve data uniqueness")
            
            # Consistency recommendations
            if 'consistency' in quality_dimensions:
                consistency = quality_dimensions['consistency']
                if len(consistency.get('consistency_issues', [])) > 0:
                    recommendations.append("Standardize data formats and categorical values")
            
            # Accuracy recommendations
            if 'accuracy' in quality_dimensions:
                accuracy = quality_dimensions['accuracy']
                if accuracy.get('score', 0) < 90:
                    recommendations.append("Implement business rule validation to improve accuracy")
            
            # Outlier recommendations
            if 'outliers' in quality_dimensions:
                outliers = quality_dimensions['outliers']
                if outliers.get('outlier_percentage', 0) > 5:
                    recommendations.append("Investigate and handle outliers in numerical columns")
            
            return recommendations
            
        except Exception as e:
            self.logger.error(f"Failed to generate recommendations: {e}")
            return ["Review data quality assessment report for improvement opportunities"]
    
    def _identify_critical_issues(self, quality_dimensions: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Identify critical data quality issues."""
        critical_issues = []
        
        try:
            # Critical completeness issues
            if 'completeness' in quality_dimensions:
                completeness = quality_dimensions['completeness']
                if completeness.get('score', 0) < 80:
                    critical_issues.append({
                        'type': 'critical_completeness',
                        'message': f"Data completeness is critically low: {completeness.get('score', 0):.1f}%",
                        'severity': 'HIGH'
                    })
            
            # Critical accuracy issues
            if 'accuracy' in quality_dimensions:
                accuracy = quality_dimensions['accuracy']
                if accuracy.get('score', 0) < 70:
                    critical_issues.append({
                        'type': 'critical_accuracy',
                        'message': f"Data accuracy is critically low: {accuracy.get('score', 0):.1f}%",
                        'severity': 'HIGH'
                    })
            
            # Critical uniqueness issues
            if 'uniqueness' in quality_dimensions:
                uniqueness = quality_dimensions['uniqueness']
                if uniqueness.get('duplicate_percentage', 0) > 20:
                    critical_issues.append({
                        'type': 'critical_duplicates',
                        'message': f"High duplicate rate: {uniqueness.get('duplicate_percentage', 0):.1f}%",
                        'severity': 'MEDIUM'
                    })
            
            return critical_issues
            
        except Exception as e:
            self.logger.error(f"Failed to identify critical issues: {e}")
            return []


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
        'customer_id': ['CUST' + str(i).zfill(3) for i in range(n_records)],
        'transaction_id': ['TXN' + str(i).zfill(6) for i in range(n_records)],
        'transaction_date': pd.date_range('2024-01-01', periods=n_records, freq='H'),
        'transaction_amount': np.random.lognormal(3, 1, n_records),
        'merchant_category': np.random.choice(['GROCERY STORES', 'RESTAURANTS', 'GAS STATIONS'], n_records),
        'merchant_name': ['Merchant ' + str(i % 100) for i in range(n_records)]
    })
    
    # Introduce some quality issues
    sample_data.loc[::10, 'transaction_amount'] = np.nan  # 10% missing values
    sample_data.loc[::50, 'transaction_amount'] = -100    # Some negative values
    sample_data = pd.concat([sample_data, sample_data.head(50)])  # Add duplicates
    
    # Run comprehensive quality check
    quality_checker = DataQualityChecker()
    report = quality_checker.run_comprehensive_check(sample_data)
    
    print(f"Overall Data Quality Score: {report['overall_score']:.1f}/100")
    print(f"Critical Issues: {len(report['critical_issues'])}")
    print(f"Recommendations: {len(report['recommendations'])}")
    
    for dimension, results in report['quality_dimensions'].items():
        if 'score' in results:
            print(f"{dimension.capitalize()}: {results['score']:.1f}/100")