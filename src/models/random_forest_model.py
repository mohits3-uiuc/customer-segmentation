"""
Random Forest Model for Customer Segmentation
Implements Random Forest-based clustering for customer segmentation.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, Optional, Any
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from .base_model import BaseModel

logger = logging.getLogger(__name__)

class RandomForestSegmentationModel(BaseModel):
    """
    Random Forest model for customer segmentation.
    Uses Random Forest feature importance combined with KMeans clustering.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize Random Forest segmentation model.
        
        Args:
            config_path (str, optional): Path to configuration file
        """
        super().__init__(config_path, "RandomForest")
        self.rf_config = self.config.get('models', {}).get('random_forest', {})
        self.clustering_config = self.config.get('models', {}).get('clustering', {})
        
        # Initialize components
        self.random_forest = None
        self.kmeans = None
        self.pca = None
        self.use_pca = False
        self.feature_importance_ = None
        
    def _build_model(self) -> Dict[str, Any]:
        """
        Build Random Forest and KMeans models.
        
        Returns:
            Dict containing the model components
        """
        # Random Forest for feature learning
        rf_params = {
            'n_estimators': self.rf_config.get('n_estimators', 100),
            'max_depth': self.rf_config.get('max_depth', 10),
            'min_samples_split': self.rf_config.get('min_samples_split', 5),
            'min_samples_leaf': self.rf_config.get('min_samples_leaf', 2),
            'random_state': self.rf_config.get('random_state', 42),
            'n_jobs': self.rf_config.get('n_jobs', -1)
        }
        
        self.random_forest = RandomForestClassifier(**rf_params)
        
        # KMeans for clustering
        kmeans_params = {
            'n_clusters': self.n_clusters,
            'init': self.clustering_config.get('init', 'k-means++'),
            'max_iter': self.clustering_config.get('max_iter', 300),
            'random_state': self.clustering_config.get('random_state', 42),
            'n_init': 10
        }
        
        self.kmeans = KMeans(**kmeans_params)
        
        # PCA for dimensionality reduction (if needed)
        self.pca = PCA(n_components=0.95, random_state=42)  # Preserve 95% variance
        
        logger.info("Random Forest segmentation model components built")
        
        return {
            'random_forest': self.random_forest,
            'kmeans': self.kmeans,
            'pca': self.pca
        }
    
    def _fit_model(self, X: np.ndarray) -> None:
        """
        Fit the Random Forest segmentation model.
        
        Args:
            X (np.ndarray): Preprocessed feature matrix
        """
        logger.info("Fitting Random Forest segmentation model")
        
        # Step 1: Create pseudo-labels using initial clustering
        initial_kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        pseudo_labels = initial_kmeans.fit_predict(X)
        
        # Step 2: Train Random Forest with pseudo-labels
        self.random_forest.fit(X, pseudo_labels)
        self.feature_importance_ = self.random_forest.feature_importances_
        
        # Step 3: Apply feature selection based on importance
        important_features = self._select_important_features(X)\n        \n        # Step 4: Apply PCA if needed (high dimensionality)\n        if important_features.shape[1] > 50:\n            self.use_pca = True\n            important_features = self.pca.fit_transform(important_features)\n            logger.info(f\"Applied PCA, reduced to {important_features.shape[1]} components\")\n        \n        # Step 5: Final clustering with selected features\n        self.kmeans.fit(important_features)\n        \n        logger.info(\"Random Forest segmentation model fitted successfully\")\n    \n    def _select_important_features(self, X: np.ndarray, importance_threshold: float = 0.01) -> np.ndarray:\n        \"\"\"\n        Select important features based on Random Forest feature importance.\n        \n        Args:\n            X (np.ndarray): Feature matrix\n            importance_threshold (float): Minimum importance threshold\n        \n        Returns:\n            np.ndarray: Feature matrix with selected features\n        \"\"\"\n        if self.feature_importance_ is None:\n            return X\n        \n        # Get indices of important features\n        important_indices = np.where(self.feature_importance_ >= importance_threshold)[0]\n        \n        if len(important_indices) == 0:\n            # If no features meet threshold, take top 50% of features\n            n_features = max(1, X.shape[1] // 2)\n            important_indices = np.argsort(self.feature_importance_)[-n_features:]\n        \n        logger.info(f\"Selected {len(important_indices)} important features out of {X.shape[1]}\")\n        \n        return X[:, important_indices]\n    \n    def predict(self, X: pd.DataFrame) -> np.ndarray:\n        \"\"\"\n        Predict cluster assignments for new data.\n        \n        Args:\n            X (pd.DataFrame): Feature matrix\n        \n        Returns:\n            np.ndarray: Cluster assignments\n        \"\"\"\n        if not self.is_fitted:\n            raise ValueError(\"Model must be fitted before prediction\")\n        \n        # Preprocess data\n        X_processed = self.preprocess_data(X, fit_scaler=False)\n        \n        # Apply feature selection\n        X_selected = self._select_important_features(X_processed)\n        \n        # Apply PCA if used during training\n        if self.use_pca:\n            X_selected = self.pca.transform(X_selected)\n        \n        # Predict clusters\n        predictions = self.kmeans.predict(X_selected)\n        \n        return predictions\n    \n    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:\n        \"\"\"\n        Predict cluster probabilities using Random Forest.\n        \n        Args:\n            X (pd.DataFrame): Feature matrix\n        \n        Returns:\n            np.ndarray: Cluster probabilities\n        \"\"\"\n        if not self.is_fitted:\n            raise ValueError(\"Model must be fitted before prediction\")\n        \n        # Preprocess data\n        X_processed = self.preprocess_data(X, fit_scaler=False)\n        \n        # Get probabilities from Random Forest\n        probabilities = self.random_forest.predict_proba(X_processed)\n        \n        return probabilities\n    \n    def get_feature_importance(self) -> Dict[str, float]:\n        \"\"\"\n        Get feature importance scores.\n        \n        Returns:\n            Dict[str, float]: Feature importance mapping\n        \"\"\"\n        if self.feature_importance_ is None or not self.feature_names:\n            return {}\n        \n        importance_dict = dict(zip(self.feature_names, self.feature_importance_))\n        # Sort by importance (descending)\n        return dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))\n    \n    def get_cluster_centers(self) -> np.ndarray:\n        \"\"\"\n        Get cluster centers.\n        \n        Returns:\n            np.ndarray: Cluster centers\n        \"\"\"\n        if not self.is_fitted or self.kmeans is None:\n            raise ValueError(\"Model must be fitted to get cluster centers\")\n        \n        return self.kmeans.cluster_centers_\n    \n    def analyze_segments(self, X: pd.DataFrame) -> Dict[int, Dict]:\n        \"\"\"\n        Analyze customer segments with Random Forest insights.\n        \n        Args:\n            X (pd.DataFrame): Original feature matrix\n        \n        Returns:\n            Dict[int, Dict]: Segment analysis with feature importance\n        \"\"\"\n        predictions = self.predict(X)\n        base_profiles = self.get_segment_profiles(X, predictions)\n        \n        # Add Random Forest specific insights\n        feature_importance = self.get_feature_importance()\n        \n        for segment_id, profile in base_profiles.items():\n            # Add top important features for this segment\n            segment_mask = predictions == segment_id\n            segment_data = X[segment_mask]\n            \n            # Calculate feature impact for this segment\n            feature_impact = {}\n            for feature, importance in list(feature_importance.items())[:10]:  # Top 10 features\n                if feature in segment_data.columns:\n                    segment_mean = segment_data[feature].mean()\n                    overall_mean = X[feature].mean()\n                    impact = (segment_mean - overall_mean) / overall_mean if overall_mean != 0 else 0\n                    feature_impact[feature] = {\n                        'importance': importance,\n                        'segment_mean': segment_mean,\n                        'overall_mean': overall_mean,\n                        'relative_impact': impact\n                    }\n            \n            profile['feature_importance'] = feature_impact\n            profile['top_distinguishing_features'] = sorted(\n                feature_impact.items(),\n                key=lambda x: abs(x[1]['relative_impact']) * x[1]['importance'],\n                reverse=True\n            )[:5]\n        \n        return base_profiles\n    \n    def plot_feature_importance(self, top_n: int = 20) -> None:\n        \"\"\"\n        Plot feature importance (requires matplotlib).\n        \n        Args:\n            top_n (int): Number of top features to plot\n        \"\"\"\n        try:\n            import matplotlib.pyplot as plt\n            \n            feature_importance = self.get_feature_importance()\n            if not feature_importance:\n                logger.warning(\"No feature importance data available\")\n                return\n            \n            # Get top features\n            top_features = dict(list(feature_importance.items())[:top_n])\n            \n            # Create plot\n            plt.figure(figsize=(10, 8))\n            features = list(top_features.keys())\n            importances = list(top_features.values())\n            \n            plt.barh(features, importances)\n            plt.xlabel('Feature Importance')\n            plt.title(f'Top {top_n} Feature Importances - Random Forest Model')\n            plt.tight_layout()\n            plt.show()\n            \n        except ImportError:\n            logger.error(\"Matplotlib not available for plotting\")\n        except Exception as e:\n            logger.error(f\"Error creating plot: {e}\")\n\n# Example usage\nif __name__ == \"__main__\":\n    # Create sample data for testing\n    np.random.seed(42)\n    \n    # Generate synthetic customer data\n    n_customers = 1000\n    n_features = 20\n    \n    sample_data = np.random.randn(n_customers, n_features)\n    feature_names = [f'feature_{i}' for i in range(n_features)]\n    X = pd.DataFrame(sample_data, columns=feature_names)\n    \n    # Initialize and train model\n    model = RandomForestSegmentationModel()\n    model.fit(X)\n    \n    # Make predictions\n    predictions = model.predict(X)\n    probabilities = model.predict_proba(X)\n    \n    # Analyze segments\n    segments = model.analyze_segments(X)\n    \n    # Display results\n    print(f\"Model trained successfully\")\n    print(f\"Predictions shape: {predictions.shape}\")\n    print(f\"Unique clusters: {np.unique(predictions)}\")\n    print(f\"Cluster distribution: {np.bincount(predictions)}\")\n    \n    # Show feature importance\n    importance = model.get_feature_importance()\n    print(f\"\\nTop 5 important features:\")\n    for feature, imp in list(importance.items())[:5]:\n        print(f\"{feature}: {imp:.4f}\")\n    \n    # Performance metrics\n    print(f\"\\nPerformance metrics: {model.performance_metrics}\")