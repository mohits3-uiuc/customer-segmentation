"""
Example: Full Pipeline Execution
Demonstrates how to run the complete customer segmentation pipeline.
"""

import logging
import pandas as pd
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from pipeline.main_pipeline import CustomerSegmentationPipeline
from pipeline.config_manager import PipelineConfigManager
from monitoring.performance_monitor import ModelPerformanceMonitor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Run the complete customer segmentation pipeline."""
    
    logger.info("Starting Customer Segmentation Pipeline Example")
    
    try:
        # Initialize configuration manager
        config_manager = PipelineConfigManager()
        
        # Load pipeline configuration
        logger.info("Loading pipeline configuration...")
        configs = config_manager.get_pipeline_config()
        
        # Initialize pipeline
        logger.info("Initializing pipeline...")
        pipeline = CustomerSegmentationPipeline()
        
        # Run full pipeline
        logger.info("Executing full pipeline...")
        results = pipeline.run_full_pipeline(
            data_source="local",  # Change to 's3' or 'sftp' for production
            train_models=True,
            deploy_model=True
        )
        
        # Display results
        logger.info("Pipeline Results:")
        logger.info(f"Pipeline ID: {results['pipeline_id']}")
        logger.info(f"Execution Time: {results['execution_time']['duration_seconds']:.1f} seconds")
        logger.info(f"Data Summary:")
        logger.info(f"  - Raw Records: {results['data_summary']['raw_records']}")
        logger.info(f"  - Cleaned Records: {results['data_summary']['cleaned_records']}")
        logger.info(f"  - Customers: {results['data_summary']['customers']}")
        logger.info(f"  - Features: {results['data_summary']['features']}")
        
        # Model results
        if 'model_evaluation' in results:
            logger.info("Model Performance:")
            for model_name, metrics in results['model_evaluation'].items():
                logger.info(f"  {model_name}:")
                logger.info(f"    - Silhouette Score: {metrics.get('silhouette_score', 'N/A'):.3f}")
        
        if 'model_selection' in results:
            logger.info(f"Best Model: {results['model_selection']['best_model']}")
        
        # Validation results
        if 'validation_results' in results:
            quality_score = results['validation_results']['quality_assessment']['overall_score']
            logger.info(f"Data Quality Score: {quality_score}%")
        
        # Feature engineering results
        if 'feature_engineering_results' in results:
            feature_summary = results['feature_engineering_results']['feature_summary']
            logger.info(f"Feature Engineering:")
            logger.info(f"  - Total Features: {feature_summary['total_features']}")
            logger.info(f"  - Customer Features: {feature_summary['customer_specific_features']}")
            logger.info(f"  - Behavioral Features: {feature_summary['behavioral_features']}")
        
        # Run sample inference
        logger.info("\nRunning sample inference...")
        sample_data = create_sample_customer_data()
        
        inference_results = pipeline.run_inference_pipeline(sample_data)
        
        if inference_results['status'] == 'success':
            logger.info("Sample Predictions:")
            for prediction in inference_results['predictions'][:3]:  # Show first 3
                logger.info(f"  Customer {prediction['customer_id']}: Segment {prediction['segment_id']}")
        else:
            logger.error(f"Inference failed: {inference_results['error']}")
        
        logger.info("Pipeline example completed successfully!")
        return results
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise


def create_sample_customer_data():
    """Create sample customer data for inference testing."""
    
    # Sample transaction data
    sample_data = pd.DataFrame([
        {
            'customer_id': 'CUST001',
            'transaction_amount': 125.50,
            'merchant_category': 'grocery',
            'transaction_date': '2024-01-15',
            'merchant_name': 'Whole Foods Market'
        },
        {
            'customer_id': 'CUST001',
            'transaction_amount': 89.99,
            'merchant_category': 'entertainment',
            'transaction_date': '2024-01-16',
            'merchant_name': 'AMC Theaters'
        },
        {
            'customer_id': 'CUST002',
            'transaction_amount': 450.00,
            'merchant_category': 'travel',
            'transaction_date': '2024-01-17',
            'merchant_name': 'Delta Airlines'
        },
        {
            'customer_id': 'CUST002',
            'transaction_amount': 75.25,
            'merchant_category': 'health',
            'transaction_date': '2024-01-18',
            'merchant_name': 'CVS Pharmacy'
        },
        {
            'customer_id': 'CUST003',
            'transaction_amount': 235.80,
            'merchant_category': 'pet_treatment',
            'transaction_date': '2024-01-19',
            'merchant_name': 'PetSmart Veterinary'
        }
    ])
    
    return sample_data


if __name__ == "__main__":
    results = main()
    
    # Optionally save results to file
    import json
    from datetime import datetime
    
    results_file = f"pipeline_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\nResults saved to: {results_file}")