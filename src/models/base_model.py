"""
Base Model Class for Customer Segmentation
Defines the interface and common functionality for all segmentation models.
"""

import numpy as np
import pandas as pd
import joblib
import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
import yaml
from datetime import datetime
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BaseModel(ABC):
    """
    Abstract base class for customer segmentation models.
    Provides common interface and functionality for all segmentation algorithms.
    """
    
    def __init__(self, config_path: Optional[str] = None, model_name: str = "BaseModel"):
        """
        Initialize the base model.
        
        Args:
            config_path (str, optional): Path to configuration file
            model_name (str): Name of the model
        """
        self.model_name = model_name
        self.config = self._load_config(config_path)
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.is_fitted = False
        self.feature_names = []
        self.n_clusters = self.config.get('models', {}).get('clustering', {}).get('n_clusters', 5)
        
        # Model metadata
        self.training_info = {
            'created_at': None,
            'training_duration': None,
            'n_samples': None,
            'n_features': None,
            'model_version': '1.0.0'
        }
        
        # Performance metrics
        self.performance_metrics = {}
        
        logger.info(f"Initialized {self.model_name} model")
    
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
            'models': {
                'clustering': {
                    'n_clusters': 5,
                    'random_state': 42
                }
            },
            'evaluation': {
                'clustering_metrics': ['silhouette_score', 'davies_bouldin_score', 'calinski_harabasz_score']
            }
        }
    
    @abstractmethod
    def _build_model(self) -> Any:
        """
        Build the specific model architecture.
        Must be implemented by each concrete model class.
        
        Returns:
            The initialized model object
        """
        pass
    
    @abstractmethod
    def _fit_model(self, X: np.ndarray) -> None:
        """
        Fit the specific model to the data.
        Must be implemented by each concrete model class.
        
        Args:
            X (np.ndarray): Feature matrix
        """
        pass
    
    def preprocess_data(self, X: pd.DataFrame, fit_scaler: bool = True) -> np.ndarray:
        """
        Preprocess the input data.
        
        Args:
            X (pd.DataFrame): Input features
            fit_scaler (bool): Whether to fit the scaler (True for training, False for prediction)
        
        Returns:
            np.ndarray: Preprocessed feature matrix
        """
        logger.info("Preprocessing data")
        
        # Store feature names
        if fit_scaler:
            self.feature_names = list(X.columns)
        
        # Handle missing values
        X_processed = X.fillna(0)
        
        # Handle infinite values
        X_processed = X_processed.replace([np.inf, -np.inf], 0)
        
        # Scale features
        if fit_scaler:
            X_scaled = self.scaler.fit_transform(X_processed)
            logger.info("Fitted and transformed features")
        else:
            X_scaled = self.scaler.transform(X_processed)
            logger.info("Transformed features using existing scaler")
        
        return X_scaled
    
    def fit(self, X: pd.DataFrame) -> 'BaseModel':
        """
        Fit the model to the data.
        
        Args:
            X (pd.DataFrame): Feature matrix
        
        Returns:
            self: Fitted model instance
        """
        logger.info(f"Training {self.model_name} model")
        start_time = datetime.now()
        
        # Validate input
        if X.empty:
            raise ValueError("Input data is empty")
        
        # Preprocess data
        X_processed = self.preprocess_data(X, fit_scaler=True)
        
        # Build model if not already built
        if self.model is None:
            self.model = self._build_model()
        
        # Fit model
        self._fit_model(X_processed)
        
        # Update training info
        end_time = datetime.now()
        self.training_info.update({
            'created_at': start_time.isoformat(),
            'training_duration': (end_time - start_time).total_seconds(),
            'n_samples': X.shape[0],
            'n_features': X.shape[1]
        })
        
        self.is_fitted = True
        
        # Calculate performance metrics
        predictions = self.predict(X)
        self.performance_metrics = self.evaluate(X_processed, predictions)
        
        logger.info(f"Model training completed in {self.training_info['training_duration']:.2f} seconds")
        return self
    
    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions on new data.
        Must be implemented by each concrete model class.
        
        Args:
            X (pd.DataFrame): Feature matrix
        
        Returns:
            np.ndarray: Cluster assignments or predictions
        """
        pass
    
    def predict_proba(self, X: pd.DataFrame) -> Optional[np.ndarray]:
        """
        Predict cluster probabilities (if supported by the model).
        
        Args:
            X (pd.DataFrame): Feature matrix
        
        Returns:
            np.ndarray or None: Cluster probabilities if supported
        """
        logger.warning(f"{self.model_name} does not support probability predictions")
        return None
    
    def evaluate(self, X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """
        Evaluate the model using clustering metrics.
        
        Args:
            X (np.ndarray): Feature matrix
            labels (np.ndarray): Cluster assignments
        
        Returns:
            Dict[str, float]: Evaluation metrics
        """
        if len(np.unique(labels)) < 2:
            logger.warning("Cannot evaluate clustering with less than 2 clusters")
            return {}
        
        metrics = {}
        
        try:
            # Silhouette Score
            metrics['silhouette_score'] = silhouette_score(X, labels)
            
            # Davies-Bouldin Score
            metrics['davies_bouldin_score'] = davies_bouldin_score(X, labels)
            
            # Calinski-Harabasz Score
            metrics['calinski_harabasz_score'] = calinski_harabasz_score(X, labels)
            
            # Custom business metrics
            metrics.update(self._calculate_business_metrics(X, labels))
            
            logger.info(f"Model evaluation completed: {metrics}")
            
        except Exception as e:
            logger.error(f"Error during evaluation: {e}")
            metrics = {'error': str(e)}
        
        return metrics
    
    def _calculate_business_metrics(self, X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """
        Calculate business-specific metrics for customer segmentation.
        
        Args:
            X (np.ndarray): Feature matrix
            labels (np.ndarray): Cluster assignments
        
        Returns:
            Dict[str, float]: Business metrics
        """
        metrics = {}
        
        try:
            # Segment size distribution
            unique_labels, counts = np.unique(labels, return_counts=True)
            segment_sizes = counts / len(labels)
            
            metrics['min_segment_size'] = segment_sizes.min()
            metrics['max_segment_size'] = segment_sizes.max()
            metrics['segment_balance'] = 1 - (segment_sizes.max() - segment_sizes.min())
            
            # Within-segment variance
            within_segment_variance = []
            for label in unique_labels:
                segment_data = X[labels == label]
                if len(segment_data) > 1:
                    within_segment_variance.append(np.var(segment_data))
            
            if within_segment_variance:
                metrics['avg_within_segment_variance'] = np.mean(within_segment_variance)
            
            # Between-segment separation
            segment_centers = []
            for label in unique_labels:
                segment_data = X[labels == label]
                if len(segment_data) > 0:
                    segment_centers.append(np.mean(segment_data, axis=0))
            
            if len(segment_centers) > 1:
                segment_centers = np.array(segment_centers)
                distances = []
                for i in range(len(segment_centers)):
                    for j in range(i+1, len(segment_centers)):
                        distances.append(np.linalg.norm(segment_centers[i] - segment_centers[j]))
                metrics['avg_between_segment_distance'] = np.mean(distances)
        
        except Exception as e:
            logger.error(f"Error calculating business metrics: {e}")
        
        return metrics
    
    def get_segment_profiles(self, X: pd.DataFrame, labels: np.ndarray) -> Dict[int, Dict]:
        """
        Generate detailed profiles for each customer segment.
        
        Args:
            X (pd.DataFrame): Feature matrix with original features
            labels (np.ndarray): Cluster assignments
        
        Returns:
            Dict[int, Dict]: Segment profiles with characteristics and recommendations
        """
        profiles = {}
        segment_config = self.config.get('segments', {})
        
        for segment_id in np.unique(labels):
            segment_mask = labels == segment_id
            segment_data = X[segment_mask]
            
            # Get segment configuration
            segment_info = segment_config.get(segment_id, {
                'name': f'Segment {segment_id}',
                'description': 'Custom segment',
                'insurance_recommendations': []
            })
            
            # Calculate segment statistics
            profile = {
                'segment_id': segment_id,
                'name': segment_info.get('name', f'Segment {segment_id}'),
                'description': segment_info.get('description', ''),
                'size': len(segment_data),
                'percentage': len(segment_data) / len(X) * 100,
                'characteristics': segment_info.get('characteristics', []),
                'insurance_recommendations': segment_info.get('insurance_recommendations', []),
                'feature_statistics': {}
            }
            
            # Calculate feature statistics for the segment
            for feature in X.columns:
                if pd.api.types.is_numeric_dtype(X[feature]):
                    profile['feature_statistics'][feature] = {
                        'mean': segment_data[feature].mean(),
                        'median': segment_data[feature].median(),
                        'std': segment_data[feature].std(),
                        'min': segment_data[feature].min(),
                        'max': segment_data[feature].max()
                    }
            
            profiles[segment_id] = profile
        
        return profiles
    
    def save_model(self, filepath: str) -> None:
        """
        Save the trained model to disk.
        
        Args:
            filepath (str): Path to save the model
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before saving")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'model_name': self.model_name,
            'training_info': self.training_info,
            'performance_metrics': self.performance_metrics,
            'n_clusters': self.n_clusters,
            'config': self.config
        }
        
        try:
            joblib.dump(model_data, filepath)
            logger.info(f"Model saved successfully to {filepath}")
        except Exception as e:
            logger.error(f"Error saving model: {e}")
            raise
    
    def load_model(self, filepath: str) -> 'BaseModel':
        """
        Load a trained model from disk.
        
        Args:
            filepath (str): Path to the saved model
        
        Returns:
            self: Loaded model instance
        """
        try:
            model_data = joblib.load(filepath)
            
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.feature_names = model_data['feature_names']
            self.model_name = model_data['model_name']
            self.training_info = model_data['training_info']
            self.performance_metrics = model_data['performance_metrics']
            self.n_clusters = model_data['n_clusters']
            self.config = model_data.get('config', self.config)
            self.is_fitted = True
            
            logger.info(f"Model loaded successfully from {filepath}")
            return self
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def get_model_info(self) -> Dict:
        """
        Get comprehensive information about the model.
        
        Returns:
            Dict: Model information and metadata
        """
        return {
            'model_name': self.model_name,
            'is_fitted': self.is_fitted,
            'n_clusters': self.n_clusters,
            'feature_count': len(self.feature_names),
            'feature_names': self.feature_names,
            'training_info': self.training_info,
            'performance_metrics': self.performance_metrics
        }
    
    def __repr__(self) -> str:
        """String representation of the model."""
        return f"{self.model_name}(fitted={self.is_fitted}, n_clusters={self.n_clusters})"