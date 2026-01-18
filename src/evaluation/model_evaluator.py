"""
Model Evaluator for Customer Segmentation
Comprehensive evaluation framework for clustering models.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple, Optional, Any
import yaml
from pathlib import Path
from sklearn.metrics import (
    silhouette_score, 
    davies_bouldin_score, 
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)
from scipy.stats import chi2_contingency
import joblib
from datetime import datetime

logger = logging.getLogger(__name__)

class ModelEvaluator:
    """
    Comprehensive model evaluation framework for customer segmentation.
    Evaluates clustering performance using multiple metrics and business KPIs.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the model evaluator.
        
        Args:
            config_path (str, optional): Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.evaluation_results = {}
        self.business_insights = {}
        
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
            'evaluation': {
                'clustering_metrics': ['silhouette_score', 'davies_bouldin_score', 'calinski_harabasz_score'],
                'business_metrics': ['segment_size_distribution', 'within_segment_spending_variance'],
                'thresholds': {
                    'min_silhouette_score': 0.3,
                    'max_davies_bouldin_score': 2.0,
                    'min_segment_size_ratio': 0.05
                }
            }
        }
    
    def evaluate_clustering(self, X: np.ndarray, labels: np.ndarray, 
                          feature_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Comprehensive clustering evaluation.
        
        Args:
            X (np.ndarray): Feature matrix
            labels (np.ndarray): Cluster assignments
            feature_names (List[str], optional): Names of features
        
        Returns:
            Dict[str, Any]: Comprehensive evaluation results
        """
        logger.info("Starting comprehensive clustering evaluation")
        
        evaluation_results = {
            'timestamp': datetime.now().isoformat(),
            'n_samples': len(X),
            'n_features': X.shape[1],
            'n_clusters': len(np.unique(labels)),
            'feature_names': feature_names or [f'feature_{i}' for i in range(X.shape[1])]
        }
        
        # Basic clustering metrics
        evaluation_results['clustering_metrics'] = self._calculate_clustering_metrics(X, labels)
        
        # Business-specific metrics
        evaluation_results['business_metrics'] = self._calculate_business_metrics(X, labels)
        
        # Segment analysis
        evaluation_results['segment_analysis'] = self._analyze_segments(X, labels, feature_names)
        
        # Statistical significance tests
        evaluation_results['statistical_tests'] = self._perform_statistical_tests(X, labels)
        
        # Quality assessment
        evaluation_results['quality_assessment'] = self._assess_clustering_quality(evaluation_results)
        
        # Store results
        self.evaluation_results = evaluation_results
        
        logger.info("Clustering evaluation completed")
        return evaluation_results
    
    def _calculate_clustering_metrics(self, X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """
        Calculate standard clustering metrics.
        
        Args:
            X (np.ndarray): Feature matrix
            labels (np.ndarray): Cluster assignments
        
        Returns:
            Dict[str, float]: Clustering metrics
        """
        metrics = {}
        
        try:
            # Check if we have enough clusters
            n_clusters = len(np.unique(labels))
            if n_clusters < 2:
                logger.warning("Cannot calculate clustering metrics with less than 2 clusters")
                return metrics
            
            # Silhouette Score (higher is better, range: -1 to 1)
            metrics['silhouette_score'] = silhouette_score(X, labels)
            
            # Davies-Bouldin Score (lower is better, range: 0 to inf)
            metrics['davies_bouldin_score'] = davies_bouldin_score(X, labels)
            
            # Calinski-Harabasz Score (higher is better, range: 0 to inf)
            metrics['calinski_harabasz_score'] = calinski_harabasz_score(X, labels)
            
            # Inertia (within-cluster sum of squares)
            metrics['inertia'] = self._calculate_inertia(X, labels)
            
            # Inter-cluster distance
            metrics['inter_cluster_distance'] = self._calculate_inter_cluster_distance(X, labels)
            
            # Cluster separation ratio
            if metrics['inertia'] > 0:
                metrics['separation_ratio'] = metrics['inter_cluster_distance'] / metrics['inertia']
            else:
                metrics['separation_ratio'] = float('inf')
            
            logger.info(f"Calculated clustering metrics: {metrics}")
            
        except Exception as e:
            logger.error(f"Error calculating clustering metrics: {e}")
            metrics['error'] = str(e)
        
        return metrics
    
    def _calculate_inertia(self, X: np.ndarray, labels: np.ndarray) -> float:
        """Calculate within-cluster sum of squares (inertia)."""
        inertia = 0
        for cluster_id in np.unique(labels):
            cluster_points = X[labels == cluster_id]
            if len(cluster_points) > 0:
                centroid = np.mean(cluster_points, axis=0)
                inertia += np.sum((cluster_points - centroid) ** 2)
        return float(inertia)
    
    def _calculate_inter_cluster_distance(self, X: np.ndarray, labels: np.ndarray) -> float:
        """Calculate average distance between cluster centers."""
        centroids = []
        for cluster_id in np.unique(labels):
            cluster_points = X[labels == cluster_id]
            if len(cluster_points) > 0:
                centroid = np.mean(cluster_points, axis=0)
                centroids.append(centroid)
        
        if len(centroids) < 2:
            return 0.0
        
        distances = []
        for i in range(len(centroids)):
            for j in range(i + 1, len(centroids)):
                distance = np.linalg.norm(centroids[i] - centroids[j])
                distances.append(distance)
        
        return float(np.mean(distances))
    
    def _calculate_business_metrics(self, X: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
        """
        Calculate business-specific metrics for customer segmentation.
        
        Args:
            X (np.ndarray): Feature matrix
            labels (np.ndarray): Cluster assignments
        
        Returns:
            Dict[str, Any]: Business metrics
        """
        metrics = {}
        
        try:
            unique_labels, counts = np.unique(labels, return_counts=True)
            total_samples = len(labels)
            
            # Segment size distribution
            segment_sizes = counts / total_samples
            metrics['segment_sizes'] = {
                'absolute': counts.tolist(),
                'relative': segment_sizes.tolist(),
                'min_size': float(segment_sizes.min()),
                'max_size': float(segment_sizes.max()),
                'size_variance': float(np.var(segment_sizes)),
                'balance_score': float(1 - (segment_sizes.max() - segment_sizes.min()))
            }
            
            # Within-segment variance analysis
            within_variances = []
            between_variances = []
            
            for feature_idx in range(X.shape[1]):
                feature_data = X[:, feature_idx]
                
                # Within-segment variance
                within_var = 0
                for label in unique_labels:
                    segment_data = feature_data[labels == label]
                    if len(segment_data) > 1:
                        within_var += np.var(segment_data) * len(segment_data)
                within_var /= total_samples
                within_variances.append(within_var)
                
                # Between-segment variance
                segment_means = []
                segment_weights = []
                for label in unique_labels:
                    segment_data = feature_data[labels == label]
                    if len(segment_data) > 0:
                        segment_means.append(np.mean(segment_data))
                        segment_weights.append(len(segment_data) / total_samples)
                
                overall_mean = np.mean(feature_data)
                between_var = sum([
                    weight * (mean - overall_mean) ** 2 
                    for mean, weight in zip(segment_means, segment_weights)
                ])
                between_variances.append(between_var)
            
            metrics['variance_analysis'] = {
                'within_segment_variance': {
                    'mean': float(np.mean(within_variances)),
                    'std': float(np.std(within_variances)),
                    'by_feature': within_variances
                },
                'between_segment_variance': {
                    'mean': float(np.mean(between_variances)),
                    'std': float(np.std(between_variances)),
                    'by_feature': between_variances
                }
            }
            
            # Calculate F-ratio (between/within variance ratio)
            f_ratios = []
            for within_var, between_var in zip(within_variances, between_variances):
                if within_var > 0:
                    f_ratios.append(between_var / within_var)
                else:
                    f_ratios.append(float('inf'))
            
            metrics['f_ratio'] = {
                'mean': float(np.mean([f for f in f_ratios if np.isfinite(f)])),
                'by_feature': f_ratios
            }
            
            # Segment distinctiveness
            metrics['segment_distinctiveness'] = self._calculate_segment_distinctiveness(X, labels)
            
        except Exception as e:
            logger.error(f"Error calculating business metrics: {e}")
            metrics['error'] = str(e)
        
        return metrics
    
    def _calculate_segment_distinctiveness(self, X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """Calculate how distinct each segment is from others."""
        distinctiveness = {}
        
        try:
            unique_labels = np.unique(labels)
            n_clusters = len(unique_labels)
            
            if n_clusters < 2:
                return distinctiveness
            
            # Calculate pairwise distinctiveness between segments
            pairwise_distances = []
            
            for i, label_i in enumerate(unique_labels):
                for j, label_j in enumerate(unique_labels):
                    if i < j:
                        segment_i = X[labels == label_i]
                        segment_j = X[labels == label_j]
                        
                        if len(segment_i) > 0 and len(segment_j) > 0:
                            # Calculate centroid distance
                            centroid_i = np.mean(segment_i, axis=0)
                            centroid_j = np.mean(segment_j, axis=0)
                            centroid_distance = np.linalg.norm(centroid_i - centroid_j)
                            
                            # Calculate average within-segment distances
                            within_dist_i = np.mean([
                                np.linalg.norm(point - centroid_i) 
                                for point in segment_i
                            ])
                            within_dist_j = np.mean([
                                np.linalg.norm(point - centroid_j) 
                                for point in segment_j
                            ])
                            
                            # Distinctiveness ratio
                            avg_within_dist = (within_dist_i + within_dist_j) / 2
                            if avg_within_dist > 0:
                                distinctiveness_ratio = centroid_distance / avg_within_dist
                                pairwise_distances.append(distinctiveness_ratio)
            
            if pairwise_distances:
                distinctiveness['mean_pairwise_distinctiveness'] = float(np.mean(pairwise_distances))
                distinctiveness['min_pairwise_distinctiveness'] = float(np.min(pairwise_distances))
                distinctiveness['max_pairwise_distinctiveness'] = float(np.max(pairwise_distances))
            
        except Exception as e:
            logger.error(f"Error calculating segment distinctiveness: {e}")
        
        return distinctiveness
    
    def _analyze_segments(self, X: np.ndarray, labels: np.ndarray, 
                         feature_names: Optional[List[str]] = None) -> Dict[int, Dict]:
        """
        Analyze individual segments in detail.
        
        Args:
            X (np.ndarray): Feature matrix
            labels (np.ndarray): Cluster assignments
            feature_names (List[str], optional): Feature names
        
        Returns:
            Dict[int, Dict]: Detailed segment analysis
        """
        segment_analysis = {}
        feature_names = feature_names or [f'feature_{i}' for i in range(X.shape[1])]
        
        for segment_id in np.unique(labels):
            segment_mask = labels == segment_id
            segment_data = X[segment_mask]
            
            if len(segment_data) == 0:
                continue
            
            analysis = {
                'size': len(segment_data),
                'percentage': len(segment_data) / len(X) * 100,
                'feature_statistics': {},
                'feature_importance': {},
                'outliers': {}
            }
            
            # Feature statistics for this segment
            for i, feature_name in enumerate(feature_names):
                feature_data = segment_data[:, i]
                overall_feature_data = X[:, i]
                
                analysis['feature_statistics'][feature_name] = {
                    'mean': float(np.mean(feature_data)),
                    'median': float(np.median(feature_data)),
                    'std': float(np.std(feature_data)),
                    'min': float(np.min(feature_data)),
                    'max': float(np.max(feature_data)),
                    'q25': float(np.percentile(feature_data, 25)),
                    'q75': float(np.percentile(feature_data, 75)),
                    'skewness': float(self._calculate_skewness(feature_data)),
                    'kurtosis': float(self._calculate_kurtosis(feature_data))
                }
                
                # Feature importance (difference from overall mean)
                overall_mean = np.mean(overall_feature_data)
                segment_mean = np.mean(feature_data)
                overall_std = np.std(overall_feature_data)
                
                if overall_std > 0:
                    importance = abs(segment_mean - overall_mean) / overall_std
                    analysis['feature_importance'][feature_name] = float(importance)
                
                # Outlier detection within segment
                if len(feature_data) > 3:
                    q1, q3 = np.percentile(feature_data, [25, 75])
                    iqr = q3 - q1
                    outlier_threshold = 1.5 * iqr
                    outliers = np.sum((feature_data < q1 - outlier_threshold) | 
                                    (feature_data > q3 + outlier_threshold))
                    analysis['outliers'][feature_name] = {
                        'count': int(outliers),
                        'percentage': float(outliers / len(feature_data) * 100)
                    }
            
            # Sort features by importance
            if analysis['feature_importance']:
                analysis['top_distinguishing_features'] = sorted(
                    analysis['feature_importance'].items(),
                    key=lambda x: x[1],
                    reverse=True
                )[:10]
            
            segment_analysis[segment_id] = analysis
        
        return segment_analysis
    
    def _calculate_skewness(self, data: np.ndarray) -> float:
        """Calculate skewness of the data."""
        if len(data) < 3 or np.std(data) == 0:
            return 0.0
        
        mean = np.mean(data)
        std = np.std(data)
        skewness = np.mean(((data - mean) / std) ** 3)
        return skewness
    
    def _calculate_kurtosis(self, data: np.ndarray) -> float:
        """Calculate kurtosis of the data."""
        if len(data) < 4 or np.std(data) == 0:
            return 0.0
        
        mean = np.mean(data)
        std = np.std(data)
        kurtosis = np.mean(((data - mean) / std) ** 4) - 3
        return kurtosis
    
    def _perform_statistical_tests(self, X: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
        """Perform statistical significance tests."""
        tests = {}
        
        try:
            # ANOVA F-test for each feature
            f_statistics = []
            p_values = []
            
            for feature_idx in range(X.shape[1]):
                feature_data = X[:, feature_idx]
                groups = [feature_data[labels == label] for label in np.unique(labels)]
                
                # Remove empty groups
                groups = [group for group in groups if len(group) > 0]
                
                if len(groups) > 1:
                    try:
                        from scipy.stats import f_oneway
                        f_stat, p_val = f_oneway(*groups)
                        f_statistics.append(float(f_stat))
                        p_values.append(float(p_val))
                    except Exception:
                        f_statistics.append(0.0)
                        p_values.append(1.0)
                else:
                    f_statistics.append(0.0)
                    p_values.append(1.0)
            
            tests['anova'] = {
                'f_statistics': f_statistics,
                'p_values': p_values,
                'significant_features': sum([1 for p in p_values if p < 0.05]),
                'highly_significant_features': sum([1 for p in p_values if p < 0.01])
            }
            
            # Chi-square test for segment size uniformity
            unique_labels, counts = np.unique(labels, return_counts=True)
            expected_count = len(labels) / len(unique_labels)
            expected_counts = [expected_count] * len(unique_labels)
            
            try:
                from scipy.stats import chisquare
                chi2_stat, chi2_p = chisquare(counts, expected_counts)
                tests['segment_uniformity'] = {
                    'chi2_statistic': float(chi2_stat),
                    'p_value': float(chi2_p),
                    'is_uniform': chi2_p > 0.05
                }
            except Exception as e:
                logger.warning(f"Could not perform chi-square test: {e}")
            
        except Exception as e:
            logger.error(f"Error performing statistical tests: {e}")
            tests['error'] = str(e)
        
        return tests
    
    def _assess_clustering_quality(self, evaluation_results: Dict[str, Any]) -> Dict[str, Any]:
        """Assess overall clustering quality based on thresholds."""
        quality = {
            'overall_score': 0.0,
            'quality_level': 'Poor',
            'recommendations': [],
            'passed_checks': [],
            'failed_checks': []
        }
        
        try:
            thresholds = self.config.get('evaluation', {}).get('thresholds', {})
            clustering_metrics = evaluation_results.get('clustering_metrics', {})
            business_metrics = evaluation_results.get('business_metrics', {})
            
            score_components = []
            
            # Check silhouette score
            silhouette = clustering_metrics.get('silhouette_score', 0)
            min_silhouette = thresholds.get('min_silhouette_score', 0.3)
            if silhouette >= min_silhouette:
                quality['passed_checks'].append(f'Silhouette score ({silhouette:.3f}) >= {min_silhouette}')
                score_components.append(min(silhouette * 2, 1.0))  # Scale to 0-1
            else:
                quality['failed_checks'].append(f'Silhouette score ({silhouette:.3f}) < {min_silhouette}')
                quality['recommendations'].append('Improve cluster separation')
                score_components.append(silhouette * 2 if silhouette > 0 else 0)
            
            # Check Davies-Bouldin score
            davies_bouldin = clustering_metrics.get('davies_bouldin_score', float('inf'))
            max_davies_bouldin = thresholds.get('max_davies_bouldin_score', 2.0)
            if davies_bouldin <= max_davies_bouldin:
                quality['passed_checks'].append(f'Davies-Bouldin score ({davies_bouldin:.3f}) <= {max_davies_bouldin}')
                score_components.append(max(0, 1 - davies_bouldin / max_davies_bouldin))
            else:
                quality['failed_checks'].append(f'Davies-Bouldin score ({davies_bouldin:.3f}) > {max_davies_bouldin}')
                quality['recommendations'].append('Reduce cluster overlap')
                score_components.append(max(0, 1 - davies_bouldin / max_davies_bouldin))
            
            # Check segment size balance
            segment_sizes = business_metrics.get('segment_sizes', {})
            min_size = segment_sizes.get('min_size', 0)
            min_segment_ratio = thresholds.get('min_segment_size_ratio', 0.05)
            
            if min_size >= min_segment_ratio:
                quality['passed_checks'].append(f'Minimum segment size ({min_size:.3f}) >= {min_segment_ratio}')
                score_components.append(1.0)
            else:
                quality['failed_checks'].append(f'Minimum segment size ({min_size:.3f}) < {min_segment_ratio}')
                quality['recommendations'].append('Consider reducing number of clusters')
                score_components.append(min_size / min_segment_ratio)
            
            # Calculate overall score
            quality['overall_score'] = np.mean(score_components) if score_components else 0.0
            
            # Determine quality level
            if quality['overall_score'] >= 0.8:
                quality['quality_level'] = 'Excellent'
            elif quality['overall_score'] >= 0.6:
                quality['quality_level'] = 'Good'
            elif quality['overall_score'] >= 0.4:
                quality['quality_level'] = 'Fair'
            else:
                quality['quality_level'] = 'Poor'
            
            # Add general recommendations
            if quality['overall_score'] < 0.6:
                quality['recommendations'].extend([
                    'Consider feature engineering',
                    'Experiment with different algorithms',
                    'Adjust hyperparameters'
                ])
            
        except Exception as e:
            logger.error(f"Error assessing clustering quality: {e}")
            quality['error'] = str(e)
        
        return quality
    
    def compare_with_ground_truth(self, predicted_labels: np.ndarray, 
                                 true_labels: np.ndarray) -> Dict[str, float]:
        """
        Compare clustering results with ground truth labels (if available).
        
        Args:
            predicted_labels (np.ndarray): Predicted cluster assignments
            true_labels (np.ndarray): True cluster assignments
        
        Returns:
            Dict[str, float]: Comparison metrics
        """
        comparison = {}
        
        try:
            # Adjusted Rand Index
            comparison['adjusted_rand_score'] = adjusted_rand_score(true_labels, predicted_labels)
            
            # Normalized Mutual Information
            comparison['normalized_mutual_info'] = normalized_mutual_info_score(true_labels, predicted_labels)
            
            # Homogeneity, completeness, and V-measure
            try:
                from sklearn.metrics import homogeneity_completeness_v_measure
                homogeneity, completeness, v_measure = homogeneity_completeness_v_measure(
                    true_labels, predicted_labels
                )
                comparison['homogeneity'] = homogeneity
                comparison['completeness'] = completeness
                comparison['v_measure'] = v_measure
            except ImportError:
                pass
            
            logger.info(f"Ground truth comparison: {comparison}")
            
        except Exception as e:
            logger.error(f"Error comparing with ground truth: {e}")
            comparison['error'] = str(e)
        
        return comparison
    
    def generate_evaluation_report(self, output_path: Optional[str] = None) -> str:
        """
        Generate a comprehensive evaluation report.
        
        Args:
            output_path (str, optional): Path to save the report
        
        Returns:
            str: Evaluation report as text
        """
        if not self.evaluation_results:
            return "No evaluation results available. Run evaluation first."
        
        report_lines = [
            "=" * 80,
            "CUSTOMER SEGMENTATION MODEL EVALUATION REPORT",
            "=" * 80,
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            ""
        ]
        
        # Basic information
        report_lines.extend([
            "DATASET INFORMATION",
            "-" * 20,
            f"Samples: {self.evaluation_results.get('n_samples', 'N/A')}",
            f"Features: {self.evaluation_results.get('n_features', 'N/A')}",
            f"Clusters: {self.evaluation_results.get('n_clusters', 'N/A')}",
            ""
        ])
        
        # Clustering metrics
        clustering_metrics = self.evaluation_results.get('clustering_metrics', {})
        report_lines.extend([
            "CLUSTERING METRICS",
            "-" * 20,
            f"Silhouette Score: {clustering_metrics.get('silhouette_score', 'N/A'):.4f}",
            f"Davies-Bouldin Score: {clustering_metrics.get('davies_bouldin_score', 'N/A'):.4f}",
            f"Calinski-Harabasz Score: {clustering_metrics.get('calinski_harabasz_score', 'N/A'):.4f}",
            f"Inertia: {clustering_metrics.get('inertia', 'N/A'):.4f}",
            f"Inter-cluster Distance: {clustering_metrics.get('inter_cluster_distance', 'N/A'):.4f}",
            ""
        ])
        
        # Quality assessment
        quality = self.evaluation_results.get('quality_assessment', {})
        report_lines.extend([
            "QUALITY ASSESSMENT",
            "-" * 20,
            f"Overall Score: {quality.get('overall_score', 'N/A'):.4f}",
            f"Quality Level: {quality.get('quality_level', 'N/A')}",
            f"Passed Checks: {len(quality.get('passed_checks', []))}",
            f"Failed Checks: {len(quality.get('failed_checks', []))}",
        ])
        
        if quality.get('recommendations'):
            report_lines.extend([
                "",
                "Recommendations:"
            ])
            for rec in quality['recommendations']:
                report_lines.append(f"  - {rec}")
        
        report_lines.append("")
        
        # Segment analysis summary
        segment_analysis = self.evaluation_results.get('segment_analysis', {})
        if segment_analysis:
            report_lines.extend([
                "SEGMENT SUMMARY",
                "-" * 20
            ])
            
            for segment_id, analysis in segment_analysis.items():
                report_lines.extend([
                    f"Segment {segment_id}: {analysis.get('size', 0)} samples ({analysis.get('percentage', 0):.1f}%)"
                ])
        
        report_text = "\n".join(report_lines)
        
        # Save to file if path provided
        if output_path:
            try:
                with open(output_path, 'w') as f:
                    f.write(report_text)
                logger.info(f"Evaluation report saved to {output_path}")
            except Exception as e:
                logger.error(f"Error saving report: {e}")
        
        return report_text
    
    def save_evaluation_results(self, filepath: str) -> None:
        """Save evaluation results to file."""
        try:
            joblib.dump(self.evaluation_results, filepath)
            logger.info(f"Evaluation results saved to {filepath}")
        except Exception as e:
            logger.error(f"Error saving evaluation results: {e}")
            raise
    
    def load_evaluation_results(self, filepath: str) -> Dict[str, Any]:
        """Load evaluation results from file."""
        try:
            self.evaluation_results = joblib.load(filepath)
            logger.info(f"Evaluation results loaded from {filepath}")
            return self.evaluation_results
        except Exception as e:
            logger.error(f"Error loading evaluation results: {e}")
            raise

# Example usage
if __name__ == "__main__":
    # Create sample data for testing
    np.random.seed(42)
    
    n_samples = 1000
    n_features = 20
    n_clusters = 5
    
    # Generate synthetic data with known clusters
    X = np.random.randn(n_samples, n_features)
    labels = np.random.choice(n_clusters, n_samples)
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Perform evaluation
    results = evaluator.evaluate_clustering(X, labels)
    
    # Generate report
    report = evaluator.generate_evaluation_report()
    print(report)