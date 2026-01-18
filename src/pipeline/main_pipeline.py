"""
Main ML Pipeline for Customer Segmentation
Orchestrates the complete machine learning pipeline from data ingestion to model deployment.
"""

import logging
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
import yaml
import joblib
from pathlib import Path
import os

# Import custom modules
import sys
sys.path.append(str(Path(__file__).parent.parent))

from data_ingestion.data_loader import DataLoader
from data_ingestion.s3_connector import S3Connector
from data_validation.schema_validator import SchemaValidator
from data_validation.data_quality_checker import DataQualityChecker
from preprocessing.data_cleaner import DataCleaner
from preprocessing.feature_engineer import CustomerFeatureEngineer
from models.random_forest_model import RandomForestModel
from models.xgboost_model import XGBoostModel
from models.neural_network_model import NeuralNetworkModel
from evaluation.model_evaluator import ModelEvaluator
from evaluation.model_comparison import ModelComparison
from monitoring.drift_detector import DriftDetector

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class CustomerSegmentationPipeline:
    """
    Complete machine learning pipeline for customer segmentation.
    """
    
    def __init__(self, config_path: str = "config/model_config.yaml"):
        """
        Initialize the ML pipeline.
        
        Args:
            config_path: Path to pipeline configuration
        """
        self.config = self._load_config(config_path)
        self.pipeline_id = f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Initialize components
        self.data_loader = DataLoader()
        self.s3_connector = S3Connector()
        self.schema_validator = SchemaValidator()
        self.quality_checker = DataQualityChecker()
        self.data_cleaner = DataCleaner()
        self.feature_engineer = CustomerFeatureEngineer()
        self.model_evaluator = ModelEvaluator()
        self.model_comparison = ModelComparison()
        self.drift_detector = DriftDetector()
        
        # Pipeline state
        self.pipeline_state = {
            'stage': 'initialized',
            'start_time': None,
            'end_time': None,
            'status': 'ready',
            'error_message': None
        }
        
        # Data storage
        self.raw_data = None
        self.cleaned_data = None
        self.feature_data = None
        self.models = {}
        self.best_model = None
        
        logger.info(f"Pipeline {self.pipeline_id} initialized")
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load pipeline configuration."""
        try:
            with open(config_path, 'r') as file:
                return yaml.safe_load(file)
        except FileNotFoundError:
            logger.error(f"Configuration file not found: {config_path}")
            raise
        except yaml.YAMLError as e:
            logger.error(f"Error parsing configuration file: {e}")
            raise
    
    def run_full_pipeline(self, data_source: str = "s3", 
                         train_models: bool = True,
                         deploy_model: bool = True) -> Dict[str, Any]:
        """
        Run the complete ML pipeline.
        
        Args:
            data_source: Data source ('s3', 'sftp', 'local')
            train_models: Whether to train models
            deploy_model: Whether to deploy the best model
            
        Returns:
            Pipeline results summary
        """
        try:
            self.pipeline_state['start_time'] = datetime.now()
            self.pipeline_state['status'] = 'running'
            
            logger.info(f"Starting full pipeline {self.pipeline_id}")
            
            # Stage 1: Data Ingestion
            self._run_data_ingestion(data_source)
            
            # Stage 2: Data Validation
            self._run_data_validation()
            
            # Stage 3: Data Preprocessing
            self._run_data_preprocessing()
            
            # Stage 4: Feature Engineering
            self._run_feature_engineering()
            
            if train_models:
                # Stage 5: Model Training
                self._run_model_training()
                
                # Stage 6: Model Evaluation
                self._run_model_evaluation()
                
                # Stage 7: Model Selection
                self._run_model_selection()
                
                if deploy_model:
                    # Stage 8: Model Deployment
                    self._run_model_deployment()
            
            # Stage 9: Generate Pipeline Report
            pipeline_report = self._generate_pipeline_report()
            
            self.pipeline_state['end_time'] = datetime.now()
            self.pipeline_state['status'] = 'completed'
            
            logger.info(f"Pipeline {self.pipeline_id} completed successfully")
            return pipeline_report
            
        except Exception as e:
            self.pipeline_state['status'] = 'failed'
            self.pipeline_state['error_message'] = str(e)
            logger.error(f"Pipeline {self.pipeline_id} failed: {e}")
            raise
    
    def _run_data_ingestion(self, data_source: str):
        """Run data ingestion stage."""
        try:
            self.pipeline_state['stage'] = 'data_ingestion'
            logger.info("Starting data ingestion")
            
            if data_source == "s3":
                # Load data from S3
                dataframes = self.data_loader.load_from_s3(data_type="raw")
                if dataframes:
                    self.raw_data = pd.concat(dataframes, ignore_index=True)
                else:
                    raise ValueError("No data found in S3")
                    
            elif data_source == "sftp":
                # Load data from SFTP
                dataframes = self.data_loader.load_from_sftp(days_back=30)
                if dataframes:
                    self.raw_data = pd.concat(dataframes, ignore_index=True)
                    
                    # Upload to S3 for backup
                    s3_key = f"raw_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                    self.data_loader.save_to_s3(self.raw_data, s3_key, "raw")
                else:
                    raise ValueError("No data found via SFTP")
                    
            elif data_source == "local":
                # Load from local files
                self.raw_data = self.data_loader.load_batch_files("data/raw")
                if self.raw_data.empty:
                    raise ValueError("No data found in local directory")
            
            logger.info(f"Data ingestion completed: {len(self.raw_data)} records loaded")
            
        except Exception as e:
            logger.error(f"Data ingestion failed: {e}")
            raise
    
    def _run_data_validation(self):
        """Run data validation stage."""
        try:
            self.pipeline_state['stage'] = 'data_validation'
            logger.info("Starting data validation")
            
            # Schema validation
            is_valid, schema_report = self.schema_validator.validate_schema(self.raw_data)
            if not is_valid:
                logger.warning(f"Schema validation issues found: {len(schema_report['errors'])} errors")
            
            # Data quality assessment
            quality_report = self.quality_checker.run_comprehensive_check(self.raw_data)
            
            # Category validation
            category_valid, category_report = self.schema_validator.validate_merchant_categories(self.raw_data)
            
            # Store validation results
            self.validation_results = {
                'schema_validation': schema_report,
                'quality_assessment': quality_report,
                'category_validation': category_report
            }
            
            # Check if data quality is acceptable for training
            if quality_report['overall_score'] < 70:
                logger.warning(f"Data quality score is low: {quality_report['overall_score']}")
            
            logger.info("Data validation completed")
            
        except Exception as e:
            logger.error(f"Data validation failed: {e}")
            raise
    
    def _run_data_preprocessing(self):
        """Run data preprocessing stage."""
        try:
            self.pipeline_state['stage'] = 'data_preprocessing'
            logger.info("Starting data preprocessing")
            
            # Clean the data
            self.cleaned_data = self.data_cleaner.clean_dataset(
                self.raw_data,
                remove_duplicates=True,
                handle_missing=True,
                handle_outliers=True
            )
            
            # Validate cleaned data
            validation_report = self.data_cleaner.validate_cleaned_data(self.cleaned_data)
            
            if not validation_report['is_valid']:
                logger.warning("Cleaned data validation issues found")
            
            # Prepare for feature engineering
            self.cleaned_data = self.data_cleaner.prepare_for_feature_engineering(self.cleaned_data)
            
            # Store preprocessing results
            self.preprocessing_results = {
                'original_records': len(self.raw_data),
                'cleaned_records': len(self.cleaned_data),
                'cleaning_summary': self.data_cleaner.get_cleaning_summary(self.raw_data, self.cleaned_data),
                'validation_report': validation_report
            }
            
            logger.info(f"Data preprocessing completed: {len(self.cleaned_data)} records after cleaning")
            
        except Exception as e:
            logger.error(f"Data preprocessing failed: {e}")
            raise
    
    def _run_feature_engineering(self):
        """Run feature engineering stage."""
        try:
            self.pipeline_state['stage'] = 'feature_engineering'
            logger.info("Starting feature engineering")
            
            # Prepare data format for feature engineering
            transaction_data = self.cleaned_data.rename(columns={
                'transaction_amount': 'amount',
                'merchant_category': 'category',
                'transaction_date': 'date',
                'merchant_name': 'merchant'
            })
            
            # Engineer features
            self.feature_data = self.feature_engineer.engineer_features(transaction_data)
            
            # Generate feature summary
            feature_summary = self.feature_engineer.generate_feature_summary(self.feature_data)
            
            # Save features to S3
            features_key = f"features_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            self.s3_connector.upload_dataframe(
                self.feature_data, 
                features_key, 
                "processed", 
                "parquet"
            )
            
            self.feature_engineering_results = {
                'feature_summary': feature_summary,
                'features_saved_to': features_key
            }
            
            logger.info(f"Feature engineering completed: {feature_summary['total_features']} features for {feature_summary['total_customers']} customers")
            
        except Exception as e:
            logger.error(f"Feature engineering failed: {e}")
            raise
    
    def _run_model_training(self):
        """Run model training stage."""
        try:
            self.pipeline_state['stage'] = 'model_training'
            logger.info("Starting model training")
            
            # Prepare features for training (exclude customer_id)
            features = self.feature_data.drop(['customer_id'], axis=1, errors='ignore')
            
            # Initialize models
            models_to_train = {
                'random_forest': RandomForestModel(self.config.get('models', {}).get('random_forest', {})),
                'xgboost': XGBoostModel(self.config.get('models', {}).get('xgboost', {})),
                'neural_network': NeuralNetworkModel(self.config.get('models', {}).get('neural_network', {}))
            }
            
            # Train each model
            for model_name, model in models_to_train.items():
                logger.info(f"Training {model_name} model")
                
                try:
                    # Train model
                    model.fit(features)
                    
                    # Store trained model
                    self.models[model_name] = model
                    
                    # Save model to disk
                    model_path = f"data/models/{model_name}_model.joblib"
                    os.makedirs(os.path.dirname(model_path), exist_ok=True)
                    model.save_model(model_path)
                    
                    logger.info(f"{model_name} model training completed")
                    
                except Exception as e:
                    logger.error(f"Failed to train {model_name} model: {e}")
                    continue
            
            if not self.models:
                raise ValueError("No models were successfully trained")
            
            logger.info(f"Model training completed: {len(self.models)} models trained")
            
        except Exception as e:
            logger.error(f"Model training failed: {e}")
            raise
    
    def _run_model_evaluation(self):
        """Run model evaluation stage."""
        try:
            self.pipeline_state['stage'] = 'model_evaluation'
            logger.info("Starting model evaluation")
            
            # Prepare features for evaluation
            features = self.feature_data.drop(['customer_id'], axis=1, errors='ignore')
            
            # Evaluate each model
            evaluation_results = {}
            
            for model_name, model in self.models.items():
                logger.info(f"Evaluating {model_name} model")
                
                try:
                    # Make predictions
                    predictions = model.predict(features)
                    
                    # Evaluate model
                    metrics = self.model_evaluator.evaluate_clustering_model(
                        features, predictions, model_name
                    )
                    
                    evaluation_results[model_name] = metrics
                    
                    logger.info(f"{model_name} evaluation - Silhouette: {metrics.get('silhouette_score', 0):.3f}")
                    
                except Exception as e:
                    logger.error(f"Failed to evaluate {model_name} model: {e}")
                    continue
            
            self.evaluation_results = evaluation_results
            
            logger.info("Model evaluation completed")
            
        except Exception as e:
            logger.error(f"Model evaluation failed: {e}")
            raise
    
    def _run_model_selection(self):
        """Run model selection stage."""
        try:
            self.pipeline_state['stage'] = 'model_selection'
            logger.info("Starting model selection")
            
            # Compare models
            comparison_results = self.model_comparison.compare_models(
                self.models, 
                self.evaluation_results
            )
            
            # Select best model based on comparison
            best_model_name = comparison_results.get('best_model', 'random_forest')
            self.best_model = self.models[best_model_name]
            
            # Save best model
            best_model_path = "data/models/best_model.joblib"
            self.best_model.save_model(best_model_path)
            
            # Save feature engineer
            feature_engineer_path = "data/models/feature_engineer.joblib"
            joblib.dump(self.feature_engineer, feature_engineer_path)
            
            self.model_selection_results = {
                'best_model': best_model_name,
                'comparison_results': comparison_results,
                'model_saved_to': best_model_path
            }
            
            logger.info(f"Model selection completed: {best_model_name} selected as best model")
            
        except Exception as e:
            logger.error(f"Model selection failed: {e}")
            raise
    
    def _run_model_deployment(self):
        """Run model deployment stage."""
        try:
            self.pipeline_state['stage'] = 'model_deployment'
            logger.info("Starting model deployment")
            
            # Upload best model to S3
            model_key = f"models/best_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.joblib"
            self.s3_connector.upload_file(
                "data/models/best_model.joblib",
                model_key,
                "models"
            )
            
            # Upload feature engineer
            feature_key = f"models/feature_engineer_{datetime.now().strftime('%Y%m%d_%H%M%S')}.joblib"
            self.s3_connector.upload_file(
                "data/models/feature_engineer.joblib",
                feature_key,
                "models"
            )
            
            self.deployment_results = {
                'model_deployed_to': model_key,
                'feature_engineer_deployed_to': feature_key,
                'deployment_timestamp': datetime.now()
            }
            
            logger.info("Model deployment completed")
            
        except Exception as e:
            logger.error(f"Model deployment failed: {e}")
            raise
    
    def _generate_pipeline_report(self) -> Dict[str, Any]:
        """Generate comprehensive pipeline report."""
        try:
            duration = (self.pipeline_state['end_time'] - self.pipeline_state['start_time']).total_seconds()
            
            report = {
                'pipeline_id': self.pipeline_id,
                'execution_time': {
                    'start_time': self.pipeline_state['start_time'],
                    'end_time': self.pipeline_state['end_time'],
                    'duration_seconds': duration
                },
                'status': self.pipeline_state['status'],
                'data_summary': {
                    'raw_records': len(self.raw_data) if self.raw_data is not None else 0,
                    'cleaned_records': len(self.cleaned_data) if self.cleaned_data is not None else 0,
                    'customers': len(self.feature_data) if self.feature_data is not None else 0,
                    'features': len(self.feature_data.columns) - 1 if self.feature_data is not None else 0
                }
            }
            
            # Add validation results if available
            if hasattr(self, 'validation_results'):
                report['validation_results'] = self.validation_results
            
            # Add preprocessing results if available
            if hasattr(self, 'preprocessing_results'):
                report['preprocessing_results'] = self.preprocessing_results
            
            # Add feature engineering results if available
            if hasattr(self, 'feature_engineering_results'):
                report['feature_engineering_results'] = self.feature_engineering_results
            
            # Add model results if available
            if hasattr(self, 'evaluation_results'):
                report['model_evaluation'] = self.evaluation_results
            
            if hasattr(self, 'model_selection_results'):
                report['model_selection'] = self.model_selection_results
            
            if hasattr(self, 'deployment_results'):
                report['deployment'] = self.deployment_results
            
            # Save report
            report_path = f"data/reports/pipeline_report_{self.pipeline_id}.yaml"
            os.makedirs(os.path.dirname(report_path), exist_ok=True)
            
            with open(report_path, 'w') as file:
                yaml.dump(report, file, default_flow_style=False)
            
            return report
            
        except Exception as e:
            logger.error(f"Failed to generate pipeline report: {e}")
            return {'error': str(e)}
    
    def run_inference_pipeline(self, customer_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Run inference pipeline for new customer data.
        
        Args:
            customer_data: New customer transaction data
            
        Returns:
            Segmentation predictions
        """
        try:
            logger.info("Running inference pipeline")
            
            # Load best model if not already loaded
            if self.best_model is None:
                model_path = "data/models/best_model.joblib"
                if os.path.exists(model_path):
                    from models.base_model import BaseModel
                    self.best_model = joblib.load(model_path)
                else:
                    raise ValueError("No trained model found for inference")
            
            # Load feature engineer if not already loaded
            if self.feature_engineer is None:
                feature_engineer_path = "data/models/feature_engineer.joblib"
                if os.path.exists(feature_engineer_path):
                    self.feature_engineer = joblib.load(feature_engineer_path)
                else:
                    raise ValueError("No feature engineer found for inference")
            
            # Preprocess data
            cleaned_data = self.data_cleaner.clean_dataset(customer_data, remove_duplicates=False)
            
            # Engineer features
            transaction_data = cleaned_data.rename(columns={
                'transaction_amount': 'amount',
                'merchant_category': 'category',
                'transaction_date': 'date',
                'merchant_name': 'merchant'
            })
            
            features = self.feature_engineer.engineer_features(transaction_data)
            
            # Make predictions
            X = features.drop(['customer_id'], axis=1, errors='ignore')
            predictions = self.best_model.predict(X)
            
            # Format results
            results = []
            for idx, customer_id in enumerate(features['customer_id']):
                results.append({
                    'customer_id': customer_id,
                    'segment_id': int(predictions[idx]),
                    'prediction_timestamp': datetime.now()
                })
            
            logger.info(f"Inference completed for {len(results)} customers")
            return {'predictions': results, 'status': 'success'}
            
        except Exception as e:
            logger.error(f"Inference pipeline failed: {e}")
            return {'error': str(e), 'status': 'failed'}
    
    def get_pipeline_status(self) -> Dict[str, Any]:
        """Get current pipeline status."""
        return self.pipeline_state.copy()
    
    def cleanup_pipeline(self):
        """Clean up temporary files and resources."""
        try:
            # Clear large data objects to free memory
            self.raw_data = None
            self.cleaned_data = None
            self.feature_data = None
            
            logger.info("Pipeline cleanup completed")
            
        except Exception as e:
            logger.error(f"Pipeline cleanup failed: {e}")


def main():
    """Main function to run the pipeline."""
    try:
        # Initialize pipeline
        pipeline = CustomerSegmentationPipeline()
        
        # Run full pipeline
        results = pipeline.run_full_pipeline(
            data_source="local",  # Change to 's3' or 'sftp' as needed
            train_models=True,
            deploy_model=True
        )
        
        print("Pipeline completed successfully!")
        print(f"Pipeline ID: {results['pipeline_id']}")
        print(f"Duration: {results['execution_time']['duration_seconds']:.1f} seconds")
        print(f"Customers processed: {results['data_summary']['customers']}")
        print(f"Features engineered: {results['data_summary']['features']}")
        
        if 'model_selection' in results:
            print(f"Best model: {results['model_selection']['best_model']}")
        
        # Cleanup
        pipeline.cleanup_pipeline()
        
    except Exception as e:
        print(f"Pipeline failed: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())