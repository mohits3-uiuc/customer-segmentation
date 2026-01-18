"""
Model Drift Detection System
Monitors model performance and detects data drift in customer segmentation.
"""

import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
import json
import pickle
from scipy import stats
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class DriftDetector:
    """
    Detects data and concept drift in customer segmentation models.
    """
    
    def __init__(self, reference_data: Optional[pd.DataFrame] = None):
        """
        Initialize drift detector.
        
        Args:
            reference_data: Historical reference data for drift comparison
        """
        self.reference_data = reference_data
        self.reference_stats = None
        self.drift_history = []
        
        # Drift detection thresholds
        self.thresholds = {
            'statistical_drift': 0.05,  # p-value threshold for statistical tests
            'distribution_drift': 0.3,   # KL divergence threshold
            'performance_drift': 0.1,    # Performance degradation threshold
            'feature_importance_drift': 0.2  # Feature importance change threshold
        }
        
        # Feature categories for targeted drift detection
        self.feature_categories = {
            'transaction_features': ['total_amount', 'transaction_count', 'avg_amount'],
            'behavioral_features': ['spending_consistency', 'activity_frequency'],
            'category_features': ['grocery_ratio', 'entertainment_ratio', 'travel_ratio'],
            'temporal_features': ['days_since_last_transaction', 'monthly_trend']
        }
        
        if reference_data is not None:
            self._compute_reference_stats()
    
    def set_reference_data(self, data: pd.DataFrame):
        """
        Set reference data for drift detection.
        
        Args:
            data: Reference dataset
        """
        self.reference_data = data.copy()
        self._compute_reference_stats()
        logger.info(f"Reference data set: {len(data)} samples")
    
    def _compute_reference_stats(self):
        """Compute reference statistics for drift detection."""
        try:
            numeric_columns = self.reference_data.select_dtypes(include=[np.number]).columns
            
            self.reference_stats = {
                'mean': self.reference_data[numeric_columns].mean().to_dict(),
                'std': self.reference_data[numeric_columns].std().to_dict(),
                'median': self.reference_data[numeric_columns].median().to_dict(),
                'quantiles': {},
                'correlations': self.reference_data[numeric_columns].corr().to_dict(),
                'distributions': {}
            }
            
            # Compute quantiles and distributions
            for col in numeric_columns:
                self.reference_stats['quantiles'][col] = {
                    'q25': self.reference_data[col].quantile(0.25),
                    'q75': self.reference_data[col].quantile(0.75),
                    'q95': self.reference_data[col].quantile(0.95),
                    'q99': self.reference_data[col].quantile(0.99)
                }
                
                # Store histogram for distribution comparison
                hist, bin_edges = np.histogram(self.reference_data[col].dropna(), bins=50)
                self.reference_stats['distributions'][col] = {
                    'histogram': hist.tolist(),
                    'bin_edges': bin_edges.tolist()
                }
            
            logger.info("Reference statistics computed")
            
        except Exception as e:
            logger.error(f"Error computing reference statistics: {e}")
            raise
    
    def detect_statistical_drift(self, current_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Detect statistical drift using various statistical tests.
        
        Args:
            current_data: Current dataset to compare against reference
            
        Returns:
            Statistical drift detection results
        """
        if self.reference_data is None:
            raise ValueError("Reference data not set")
        
        results = {
            'drift_detected': False,
            'tests': {},
            'drifted_features': [],
            'overall_drift_score': 0.0
        }
        
        numeric_columns = current_data.select_dtypes(include=[np.number]).columns
        drift_scores = []
        
        for col in numeric_columns:
            if col not in self.reference_data.columns:
                continue
            
            ref_values = self.reference_data[col].dropna()
            curr_values = current_data[col].dropna()
            
            if len(ref_values) < 10 or len(curr_values) < 10:
                continue
            
            # Kolmogorov-Smirnov test
            ks_stat, ks_pvalue = stats.ks_2samp(ref_values, curr_values)
            
            # Mann-Whitney U test
            try:
                mw_stat, mw_pvalue = stats.mannwhitneyu(ref_values, curr_values, alternative='two-sided')
            except ValueError:
                mw_stat, mw_pvalue = np.nan, 1.0
            
            # Compute drift score (combination of test statistics)
            drift_score = (1 - ks_pvalue) * 0.6 + (1 - mw_pvalue) * 0.4
            drift_scores.append(drift_score)
            
            # Store test results
            results['tests'][col] = {
                'ks_statistic': ks_stat,
                'ks_pvalue': ks_pvalue,
                'mw_statistic': float(mw_stat) if not np.isnan(mw_stat) else None,
                'mw_pvalue': mw_pvalue,
                'drift_score': drift_score,
                'drift_detected': ks_pvalue < self.thresholds['statistical_drift']
            }
            
            # Check if drift detected
            if ks_pvalue < self.thresholds['statistical_drift']:
                results['drifted_features'].append(col)
        
        # Overall drift assessment
        if drift_scores:
            results['overall_drift_score'] = np.mean(drift_scores)
            results['drift_detected'] = len(results['drifted_features']) > 0
        
        logger.info(f"Statistical drift check: {len(results['drifted_features'])} features drifted")
        return results
    
    def detect_distribution_drift(self, current_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Detect distribution drift using KL divergence and histogram comparison.
        
        Args:
            current_data: Current dataset to compare
            
        Returns:
            Distribution drift detection results
        """
        if self.reference_stats is None:
            raise ValueError("Reference statistics not computed")
        
        results = {
            'drift_detected': False,
            'distributions': {},
            'drifted_features': [],
            'overall_drift_score': 0.0
        }
        
        numeric_columns = current_data.select_dtypes(include=[np.number]).columns
        drift_scores = []
        
        for col in numeric_columns:
            if col not in self.reference_stats['distributions']:
                continue
            
            try:
                # Get current distribution
                curr_values = current_data[col].dropna()
                if len(curr_values) < 10:
                    continue
                
                # Compute histogram with same bins as reference
                ref_bins = self.reference_stats['distributions'][col]['bin_edges']
                curr_hist, _ = np.histogram(curr_values, bins=ref_bins)
                ref_hist = np.array(self.reference_stats['distributions'][col]['histogram'])
                
                # Normalize histograms
                curr_hist_norm = curr_hist / np.sum(curr_hist) if np.sum(curr_hist) > 0 else curr_hist
                ref_hist_norm = ref_hist / np.sum(ref_hist) if np.sum(ref_hist) > 0 else ref_hist
                
                # Compute KL divergence
                kl_div = self._compute_kl_divergence(ref_hist_norm, curr_hist_norm)
                
                # Compute Jensen-Shannon divergence for symmetry
                js_div = self._compute_js_divergence(ref_hist_norm, curr_hist_norm)
                
                # Combined drift score
                drift_score = (kl_div + js_div) / 2
                drift_scores.append(drift_score)
                
                results['distributions'][col] = {
                    'kl_divergence': kl_div,
                    'js_divergence': js_div,
                    'drift_score': drift_score,
                    'drift_detected': drift_score > self.thresholds['distribution_drift']
                }
                
                if drift_score > self.thresholds['distribution_drift']:
                    results['drifted_features'].append(col)
                    
            except Exception as e:
                logger.warning(f"Error computing distribution drift for {col}: {e}")
                continue
        
        # Overall assessment
        if drift_scores:
            results['overall_drift_score'] = np.mean(drift_scores)
            results['drift_detected'] = len(results['drifted_features']) > 0
        
        logger.info(f"Distribution drift check: {len(results['drifted_features'])} features drifted")
        return results
    
    def detect_model_performance_drift(self, 
                                     current_data: pd.DataFrame,
                                     predictions: np.ndarray,
                                     model_name: str = "current_model") -> Dict[str, Any]:
        """
        Detect model performance drift by comparing clustering quality.
        
        Args:
            current_data: Current feature data
            predictions: Model predictions on current data
            model_name: Name of the model
            
        Returns:
            Performance drift detection results
        """
        results = {
            'drift_detected': False,
            'current_performance': {},
            'performance_change': {},
            'drift_score': 0.0
        }
        
        try:
            # Remove non-numeric columns and customer_id
            feature_cols = current_data.select_dtypes(include=[np.number]).columns
            features = current_data[feature_cols].fillna(0)
            
            # Compute current performance metrics
            if len(np.unique(predictions)) > 1:
                silhouette = silhouette_score(features, predictions)
                
                # Compute intra-cluster distance (compactness)
                intra_distances = []
                for cluster_id in np.unique(predictions):
                    cluster_points = features[predictions == cluster_id]
                    if len(cluster_points) > 1:
                        cluster_center = cluster_points.mean()
                        distances = np.sqrt(((cluster_points - cluster_center) ** 2).sum(axis=1))
                        intra_distances.extend(distances)
                
                avg_intra_distance = np.mean(intra_distances) if intra_distances else 0
                
                # Compute inter-cluster distance (separation)
                cluster_centers = []
                for cluster_id in np.unique(predictions):
                    cluster_points = features[predictions == cluster_id]
                    cluster_centers.append(cluster_points.mean())
                
                inter_distances = []
                for i in range(len(cluster_centers)):
                    for j in range(i + 1, len(cluster_centers)):
                        dist = np.sqrt(((cluster_centers[i] - cluster_centers[j]) ** 2).sum())
                        inter_distances.append(dist)
                
                avg_inter_distance = np.mean(inter_distances) if inter_distances else 0
                
                results['current_performance'] = {
                    'silhouette_score': silhouette,
                    'avg_intra_distance': avg_intra_distance,
                    'avg_inter_distance': avg_inter_distance,
                    'num_clusters': len(np.unique(predictions)),
                    'cluster_balance': self._compute_cluster_balance(predictions)
                }
                
                # Compare with historical performance if available
                if hasattr(self, 'reference_performance'):
                    ref_perf = self.reference_performance
                    
                    silhouette_change = abs(silhouette - ref_perf['silhouette_score'])
                    intra_change = abs(avg_intra_distance - ref_perf['avg_intra_distance']) / ref_perf['avg_intra_distance'] if ref_perf['avg_intra_distance'] > 0 else 0
                    inter_change = abs(avg_inter_distance - ref_perf['avg_inter_distance']) / ref_perf['avg_inter_distance'] if ref_perf['avg_inter_distance'] > 0 else 0
                    
                    results['performance_change'] = {
                        'silhouette_change': silhouette_change,
                        'intra_distance_change': intra_change,
                        'inter_distance_change': inter_change
                    }
                    
                    # Compute drift score
                    drift_score = (silhouette_change * 0.5 + intra_change * 0.3 + inter_change * 0.2)
                    results['drift_score'] = drift_score
                    results['drift_detected'] = drift_score > self.thresholds['performance_drift']
                
            else:
                results['current_performance'] = {'error': 'All predictions are the same'}
                
        except Exception as e:
            logger.error(f"Error detecting performance drift: {e}")
            results['error'] = str(e)
        
        return results
    
    def detect_feature_importance_drift(self,
                                      current_data: pd.DataFrame,
                                      model) -> Dict[str, Any]:
        """
        Detect drift in feature importance.
        
        Args:
            current_data: Current feature data
            model: Trained model with feature importance
            
        Returns:
            Feature importance drift results
        """
        results = {
            'drift_detected': False,
            'current_importance': {},
            'importance_changes': {},
            'drift_score': 0.0
        }
        
        try:
            # Get current feature importance
            if hasattr(model, 'feature_importances_'):
                feature_names = current_data.select_dtypes(include=[np.number]).columns
                current_importance = dict(zip(feature_names, model.feature_importances_))
                results['current_importance'] = current_importance
                
                # Compare with reference importance if available
                if hasattr(self, 'reference_importance'):
                    ref_importance = self.reference_importance
                    
                    importance_changes = {}
                    drift_scores = []
                    
                    for feature in current_importance:
                        if feature in ref_importance:
                            change = abs(current_importance[feature] - ref_importance[feature])
                            importance_changes[feature] = {
                                'current': current_importance[feature],
                                'reference': ref_importance[feature],
                                'absolute_change': change,
                                'relative_change': change / ref_importance[feature] if ref_importance[feature] > 0 else 0
                            }
                            drift_scores.append(change)
                    
                    results['importance_changes'] = importance_changes
                    
                    if drift_scores:
                        results['drift_score'] = np.mean(drift_scores)
                        results['drift_detected'] = results['drift_score'] > self.thresholds['feature_importance_drift']
            
        except Exception as e:
            logger.error(f"Error detecting feature importance drift: {e}")
            results['error'] = str(e)
        
        return results
    
    def run_comprehensive_drift_detection(self,
                                        current_data: pd.DataFrame,
                                        predictions: Optional[np.ndarray] = None,
                                        model: Optional[Any] = None) -> Dict[str, Any]:
        """
        Run comprehensive drift detection across all categories.
        
        Args:
            current_data: Current dataset
            predictions: Model predictions (optional)
            model: Trained model (optional)
            
        Returns:
            Comprehensive drift detection results
        """
        comprehensive_results = {
            'detection_timestamp': datetime.now(),
            'overall_drift_detected': False,
            'drift_categories': {},
            'summary': {
                'total_features_checked': 0,
                'drifted_features': [],
                'drift_severity': 'none'
            }
        }
        
        # Statistical drift detection
        try:
            statistical_results = self.detect_statistical_drift(current_data)
            comprehensive_results['drift_categories']['statistical'] = statistical_results
            comprehensive_results['summary']['drifted_features'].extend(statistical_results['drifted_features'])
        except Exception as e:
            logger.error(f"Statistical drift detection failed: {e}")
            comprehensive_results['drift_categories']['statistical'] = {'error': str(e)}
        
        # Distribution drift detection
        try:
            distribution_results = self.detect_distribution_drift(current_data)
            comprehensive_results['drift_categories']['distribution'] = distribution_results
            comprehensive_results['summary']['drifted_features'].extend(distribution_results['drifted_features'])
        except Exception as e:
            logger.error(f"Distribution drift detection failed: {e}")
            comprehensive_results['drift_categories']['distribution'] = {'error': str(e)}
        
        # Performance drift detection (if predictions available)
        if predictions is not None:
            try:
                performance_results = self.detect_model_performance_drift(current_data, predictions)
                comprehensive_results['drift_categories']['performance'] = performance_results
            except Exception as e:
                logger.error(f"Performance drift detection failed: {e}")
                comprehensive_results['drift_categories']['performance'] = {'error': str(e)}
        
        # Feature importance drift (if model available)
        if model is not None:
            try:
                importance_results = self.detect_feature_importance_drift(current_data, model)
                comprehensive_results['drift_categories']['feature_importance'] = importance_results
            except Exception as e:
                logger.error(f"Feature importance drift detection failed: {e}")
                comprehensive_results['drift_categories']['feature_importance'] = {'error': str(e)}
        
        # Overall assessment
        drift_detected_categories = [
            category for category, results in comprehensive_results['drift_categories'].items()
            if results.get('drift_detected', False)
        ]
        
        comprehensive_results['overall_drift_detected'] = len(drift_detected_categories) > 0
        comprehensive_results['summary']['total_features_checked'] = len(current_data.select_dtypes(include=[np.number]).columns)
        comprehensive_results['summary']['drifted_features'] = list(set(comprehensive_results['summary']['drifted_features']))
        
        # Determine drift severity
        num_drifted = len(comprehensive_results['summary']['drifted_features'])
        total_features = comprehensive_results['summary']['total_features_checked']
        
        if num_drifted == 0:
            drift_severity = 'none'
        elif num_drifted / total_features < 0.2:
            drift_severity = 'low'
        elif num_drifted / total_features < 0.5:
            drift_severity = 'medium'
        else:
            drift_severity = 'high'
        
        comprehensive_results['summary']['drift_severity'] = drift_severity
        
        # Store in drift history
        self.drift_history.append(comprehensive_results)
        
        # Keep only last 100 drift detection results
        if len(self.drift_history) > 100:
            self.drift_history = self.drift_history[-100:]
        
        logger.info(f"Comprehensive drift detection completed: {drift_severity} severity, {num_drifted}/{total_features} features drifted")
        return comprehensive_results
    
    def _compute_kl_divergence(self, p: np.ndarray, q: np.ndarray) -> float:
        """Compute KL divergence between two distributions."""
        # Add small epsilon to avoid log(0)
        epsilon = 1e-10
        p = p + epsilon
        q = q + epsilon
        
        # Normalize
        p = p / np.sum(p)
        q = q / np.sum(q)
        
        # Compute KL divergence
        kl = np.sum(p * np.log(p / q))
        return float(kl)
    
    def _compute_js_divergence(self, p: np.ndarray, q: np.ndarray) -> float:
        """Compute Jensen-Shannon divergence between two distributions."""
        epsilon = 1e-10
        p = p + epsilon
        q = q + epsilon
        
        # Normalize
        p = p / np.sum(p)
        q = q / np.sum(q)
        
        # Compute M = (P + Q) / 2
        m = (p + q) / 2
        
        # Compute JS divergence
        js = 0.5 * self._compute_kl_divergence(p, m) + 0.5 * self._compute_kl_divergence(q, m)
        return float(js)
    
    def _compute_cluster_balance(self, predictions: np.ndarray) -> float:
        """Compute cluster balance score (1.0 = perfectly balanced)."""
        unique_labels, counts = np.unique(predictions, return_counts=True)
        if len(unique_labels) <= 1:
            return 1.0
        
        # Compute entropy-based balance score
        proportions = counts / np.sum(counts)
        entropy = -np.sum(proportions * np.log(proportions + 1e-10))
        max_entropy = np.log(len(unique_labels))
        
        balance_score = entropy / max_entropy if max_entropy > 0 else 1.0
        return float(balance_score)
    
    def get_drift_summary(self, days_back: int = 30) -> Dict[str, Any]:
        """
        Get summary of drift detection over specified period.
        
        Args:
            days_back: Number of days to look back
            
        Returns:
            Drift summary
        """
        cutoff_date = datetime.now() - timedelta(days=days_back)
        
        recent_detections = [
            detection for detection in self.drift_history
            if detection['detection_timestamp'] >= cutoff_date
        ]
        
        if not recent_detections:
            return {'error': 'No drift detections in specified period'}
        
        # Aggregate statistics
        drift_counts = {
            'none': 0,
            'low': 0, 
            'medium': 0,
            'high': 0
        }
        
        for detection in recent_detections:
            severity = detection['summary']['drift_severity']
            drift_counts[severity] += 1
        
        most_drifted_features = {}
        for detection in recent_detections:
            for feature in detection['summary']['drifted_features']:
                most_drifted_features[feature] = most_drifted_features.get(feature, 0) + 1
        
        # Sort features by drift frequency
        sorted_features = sorted(most_drifted_features.items(), key=lambda x: x[1], reverse=True)
        
        return {
            'period_days': days_back,
            'total_detections': len(recent_detections),
            'drift_severity_counts': drift_counts,
            'most_drifted_features': dict(sorted_features[:10]),  # Top 10
            'overall_drift_rate': (len(recent_detections) - drift_counts['none']) / len(recent_detections)
        }
    
    def save_drift_state(self, filepath: str):
        """Save drift detector state to file."""
        try:
            state = {
                'reference_stats': self.reference_stats,
                'drift_history': self.drift_history,
                'thresholds': self.thresholds,
                'feature_categories': self.feature_categories
            }
            
            with open(filepath, 'wb') as f:
                pickle.dump(state, f)
            
            logger.info(f"Drift detector state saved to {filepath}")
            
        except Exception as e:
            logger.error(f"Error saving drift detector state: {e}")
            raise
    
    def load_drift_state(self, filepath: str):
        """Load drift detector state from file."""
        try:
            with open(filepath, 'rb') as f:
                state = pickle.load(f)
            
            self.reference_stats = state.get('reference_stats')
            self.drift_history = state.get('drift_history', [])
            self.thresholds = state.get('thresholds', self.thresholds)
            self.feature_categories = state.get('feature_categories', self.feature_categories)
            
            logger.info(f"Drift detector state loaded from {filepath}")
            
        except Exception as e:
            logger.error(f"Error loading drift detector state: {e}")
            raise