"""
Example: Data Processing and Feature Engineering
Demonstrates data processing, validation, and feature engineering capabilities.
"""

import logging
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import json

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from data_ingestion.data_loader import DataLoader
from data_validation.schema_validator import SchemaValidator
from data_validation.data_quality_checker import DataQualityChecker
from preprocessing.data_cleaner import DataCleaner
from preprocessing.feature_engineer import CustomerFeatureEngineer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def create_sample_transaction_data():
    """Create sample transaction data for demonstration."""
    
    # Sample customer transaction data
    np.random.seed(42)
    
    customers = [f"CUST{i:03d}" for i in range(1, 101)]  # 100 customers
    categories = ['grocery', 'entertainment', 'travel', 'education', 'health', 'pet_treatment']
    merchants = {
        'grocery': ['Whole Foods', 'Safeway', 'Kroger', 'Trader Joes'],
        'entertainment': ['Netflix', 'Spotify', 'AMC Theater', 'Dave & Busters'],
        'travel': ['Delta Airlines', 'Uber', 'Airbnb', 'Hertz'],
        'education': ['Coursera', 'Udemy', 'Khan Academy', 'University Bookstore'],
        'health': ['CVS Pharmacy', 'Walgreens', 'Kaiser Permanente', 'Fitness Plus'],
        'pet_treatment': ['PetSmart Vet', 'VCA Animal Hospital', 'Petco Grooming', 'Pet Paradise']
    }
    
    transactions = []
    
    for customer in customers:
        # Each customer has 10-50 transactions
        num_transactions = np.random.randint(10, 51)
        
        for _ in range(num_transactions):
            category = np.random.choice(categories)
            merchant = np.random.choice(merchants[category])
            
            # Different spending patterns by category
            if category == 'grocery':
                amount = np.random.normal(75, 25)
            elif category == 'entertainment':
                amount = np.random.normal(45, 15)
            elif category == 'travel':
                amount = np.random.normal(300, 100)
            elif category == 'education':
                amount = np.random.normal(150, 50)
            elif category == 'health':
                amount = np.random.normal(85, 30)
            elif category == 'pet_treatment':
                amount = np.random.normal(120, 40)
            
            amount = max(5, amount)  # Minimum $5 transaction
            
            # Random date in last 90 days
            days_ago = np.random.randint(0, 90)
            transaction_date = pd.Timestamp.now() - pd.Timedelta(days=days_ago)
            
            transactions.append({
                'customer_id': customer,
                'transaction_amount': round(amount, 2),
                'merchant_category': category,
                'merchant_name': merchant,
                'transaction_date': transaction_date.strftime('%Y-%m-%d'),
                'transaction_id': f"TXN_{len(transactions)+1:06d}"
            })
    
    return pd.DataFrame(transactions)


def demonstrate_data_processing():
    """Demonstrate complete data processing pipeline."""
    
    logger.info("Starting Data Processing Example")
    
    try:
        # 1. Create sample data
        logger.info("=== Creating Sample Data ===")
        df = create_sample_transaction_data()
        logger.info(f"Created {len(df)} transactions for {df['customer_id'].nunique()} customers")
        
        # Add some data quality issues for demonstration
        # Missing values
        df.loc[df.index[:5], 'merchant_name'] = None
        # Outliers
        df.loc[df.index[10:15], 'transaction_amount'] = df.loc[df.index[10:15], 'transaction_amount'] * 10
        # Invalid dates
        df.loc[df.index[20:22], 'transaction_date'] = '2025-12-31'
        
        logger.info(f"Added some data quality issues for demonstration")
        
        # 2. Schema Validation
        logger.info("\n=== Schema Validation ===")
        schema_validator = SchemaValidator()
        
        is_valid, validation_report = schema_validator.validate_schema(df)
        logger.info(f"Schema validation: {'PASSED' if is_valid else 'FAILED'}")
        
        if validation_report['errors']:
            logger.info(f"Schema errors found: {len(validation_report['errors'])}")
            for error in validation_report['errors'][:3]:  # Show first 3
                logger.info(f"  - {error}")
        
        # Category validation
        category_valid, category_report = schema_validator.validate_merchant_categories(df)
        logger.info(f"Category validation: {'PASSED' if category_valid else 'FAILED'}")
        
        if category_report['invalid_categories']:
            logger.info(f"Invalid categories found: {category_report['invalid_categories']}")
        
        # 3. Data Quality Assessment
        logger.info("\n=== Data Quality Assessment ===")
        quality_checker = DataQualityChecker()
        
        quality_report = quality_checker.run_comprehensive_check(df)
        logger.info(f"Overall Quality Score: {quality_report['overall_score']}%")
        
        logger.info("Quality Issues:")
        for issue_type, issues in quality_report['issues'].items():
            if issues:
                logger.info(f"  {issue_type}: {len(issues)} issues")
                for issue in issues[:2]:  # Show first 2
                    logger.info(f"    - {issue}")
        
        # Quality metrics
        logger.info("Quality Metrics:")
        for metric, value in quality_report['metrics'].items():
            if isinstance(value, float):
                logger.info(f"  {metric}: {value:.2f}")
            else:
                logger.info(f"  {metric}: {value}")
        
        # 4. Data Cleaning
        logger.info("\n=== Data Cleaning ===")
        data_cleaner = DataCleaner()
        
        logger.info(f"Original data shape: {df.shape}")
        
        # Clean the data
        cleaned_df = data_cleaner.clean_dataset(
            df,
            remove_duplicates=True,
            handle_missing=True,
            handle_outliers=True
        )
        
        logger.info(f"Cleaned data shape: {cleaned_df.shape}")
        
        # Get cleaning summary
        cleaning_summary = data_cleaner.get_cleaning_summary(df, cleaned_df)
        logger.info("Cleaning Summary:")
        for operation, count in cleaning_summary.items():
            logger.info(f"  {operation}: {count}")
        
        # Validate cleaned data
        validation_report = data_cleaner.validate_cleaned_data(cleaned_df)
        logger.info(f"Cleaned data validation: {'PASSED' if validation_report['is_valid'] else 'FAILED'}")
        
        # 5. Feature Engineering
        logger.info("\n=== Feature Engineering ===")
        feature_engineer = CustomerFeatureEngineer()
        
        # Prepare data format (rename columns if needed)
        transaction_data = cleaned_df.rename(columns={
            'transaction_amount': 'amount',
            'merchant_category': 'category',
            'transaction_date': 'date',
            'merchant_name': 'merchant'
        })
        
        # Engineer features
        logger.info("Generating customer features...")
        feature_data = feature_engineer.engineer_features(transaction_data)
        
        logger.info(f"Feature data shape: {feature_data.shape}")
        logger.info(f"Number of customers: {feature_data['customer_id'].nunique()}")
        
        # Feature summary
        feature_summary = feature_engineer.generate_feature_summary(feature_data)
        logger.info("Feature Summary:")
        logger.info(f"  Total features: {feature_summary['total_features']}")
        logger.info(f"  Transaction features: {feature_summary['transaction_features']}")
        logger.info(f"  Behavioral features: {feature_summary['behavioral_features']}")
        logger.info(f"  Category features: {feature_summary['category_features']}")
        logger.info(f"  Temporal features: {feature_summary['temporal_features']}")
        
        # Show sample customer features
        logger.info("\n=== Sample Customer Features ===")
        sample_customer = feature_data.iloc[0]
        logger.info(f"Customer: {sample_customer['customer_id']}")
        
        # Key features to show
        key_features = [
            'total_amount', 'transaction_count', 'avg_amount',
            'grocery_ratio', 'entertainment_ratio', 'travel_ratio',
            'spending_consistency', 'days_since_last_transaction'
        ]
        
        for feature in key_features:
            if feature in feature_data.columns:
                value = sample_customer[feature]
                if isinstance(value, float):
                    logger.info(f"  {feature}: {value:.3f}")
                else:
                    logger.info(f"  {feature}: {value}")
        
        # 6. Feature Analysis
        logger.info("\n=== Feature Analysis ===")
        
        # Statistical summary
        numeric_features = feature_data.select_dtypes(include=[np.number])
        logger.info("Statistical Summary (top features):")
        
        # Features with highest variance (most informative)
        feature_variance = numeric_features.var().sort_values(ascending=False)
        
        for feature, variance in feature_variance.head(5).items():
            mean_val = numeric_features[feature].mean()
            std_val = numeric_features[feature].std()
            logger.info(f"  {feature}:")
            logger.info(f"    Mean: {mean_val:.3f}, Std: {std_val:.3f}, Variance: {variance:.3f}")
        
        # 7. Data Export
        logger.info("\n=== Data Export ===")
        
        # Save processed data
        output_dir = Path("data/processed")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save cleaned transactions
        cleaned_file = output_dir / "cleaned_transactions.csv"
        cleaned_df.to_csv(cleaned_file, index=False)
        logger.info(f"Cleaned transactions saved to: {cleaned_file}")
        
        # Save feature data
        features_file = output_dir / "customer_features.csv"
        feature_data.to_csv(features_file, index=False)
        logger.info(f"Customer features saved to: {features_file}")
        
        # Save processing report
        processing_report = {
            "processing_timestamp": pd.Timestamp.now().isoformat(),
            "original_records": len(df),
            "cleaned_records": len(cleaned_df),
            "customers_processed": len(feature_data),
            "features_generated": len(feature_data.columns) - 1,  # Exclude customer_id
            "data_quality_score": quality_report['overall_score'],
            "cleaning_summary": cleaning_summary,
            "feature_summary": feature_summary
        }
        
        report_file = output_dir / "processing_report.json"
        with open(report_file, 'w') as f:
            json.dump(processing_report, f, indent=2)
        
        logger.info(f"Processing report saved to: {report_file}")
        
        logger.info("Data processing example completed successfully!")
        
        return {
            "original_data": df,
            "cleaned_data": cleaned_df,
            "feature_data": feature_data,
            "quality_report": quality_report,
            "processing_report": processing_report
        }
        
    except Exception as e:
        logger.error(f"Data processing example failed: {e}")
        raise


def analyze_customer_segments(feature_data: pd.DataFrame):
    """Analyze customer segments based on spending patterns."""
    
    logger.info("\n=== Customer Segment Analysis ===")
    
    try:
        # Simple segmentation based on spending patterns
        customers = []
        
        for _, customer in feature_data.iterrows():
            customer_profile = {
                'customer_id': customer['customer_id'],
                'total_spending': customer.get('total_amount', 0),
                'primary_category': 'unknown',
                'segment': 'unknown'
            }
            
            # Determine primary category
            category_ratios = {
                'grocery': customer.get('grocery_ratio', 0),
                'entertainment': customer.get('entertainment_ratio', 0),
                'travel': customer.get('travel_ratio', 0),
                'health': customer.get('health_ratio', 0),
                'education': customer.get('education_ratio', 0),
                'pet_treatment': customer.get('pet_treatment_ratio', 0)
            }
            
            primary_category = max(category_ratios, key=category_ratios.get)
            customer_profile['primary_category'] = primary_category
            
            # Simple rule-based segmentation
            total_spending = customer_profile['total_spending']
            
            if primary_category == 'travel' and total_spending > 1000:
                customer_profile['segment'] = 'High-Value Traveler'
            elif primary_category == 'health' and customer.get('health_ratio', 0) > 0.3:
                customer_profile['segment'] = 'Health-Conscious'
            elif primary_category == 'pet_treatment':
                customer_profile['segment'] = 'Pet Owner'
            elif primary_category == 'education' and customer.get('education_ratio', 0) > 0.2:
                customer_profile['segment'] = 'Learning-Focused'
            elif total_spending > 2000:
                customer_profile['segment'] = 'High Spender'
            elif total_spending < 500:
                customer_profile['segment'] = 'Budget Conscious'
            else:
                customer_profile['segment'] = 'Balanced Spender'
            
            customers.append(customer_profile)
        
        # Segment analysis
        segments_df = pd.DataFrame(customers)
        
        logger.info("Segment Distribution:")
        segment_counts = segments_df['segment'].value_counts()
        for segment, count in segment_counts.items():
            percentage = (count / len(segments_df)) * 100
            logger.info(f"  {segment}: {count} customers ({percentage:.1f}%)")
        
        logger.info("\nSegment Characteristics:")
        for segment in segment_counts.index:
            segment_customers = segments_df[segments_df['segment'] == segment]
            avg_spending = segment_customers['total_spending'].mean()
            primary_categories = segment_customers['primary_category'].value_counts()
            
            logger.info(f"  {segment}:")
            logger.info(f"    Average Spending: ${avg_spending:.2f}")
            logger.info(f"    Primary Categories: {dict(primary_categories.head(2))}")
        
        return segments_df
        
    except Exception as e:
        logger.error(f"Segment analysis failed: {e}")
        return None


def main():
    """Main function to run data processing examples."""
    
    try:
        # Run complete data processing demonstration
        results = demonstrate_data_processing()
        
        # Run segment analysis
        if results and 'feature_data' in results:
            segment_analysis = analyze_customer_segments(results['feature_data'])
        
        print("\nData processing examples completed successfully!")
        print(f"Check the 'data/processed/' directory for output files")
        
        return results
        
    except Exception as e:
        logger.error(f"Data processing examples failed: {e}")
        return None


if __name__ == "__main__":
    results = main()