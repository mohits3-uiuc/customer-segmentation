"""
Model Performance Monitor
Tracks and monitors ML model performance metrics over time.
"""

import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
import json
import pickle
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class ModelPerformanceMonitor:
    """
    Monitors model performance metrics and tracks trends over time.
    """
    
    def __init__(self, model_name: str = "customer_segmentation"):
        """
        Initialize performance monitor.
        
        Args:
            model_name: Name of the model to monitor
        """
        self.model_name = model_name
        self.performance_history = []
        self.alerts = []
        self.baseline_performance = None
        
        # Performance thresholds for alerting
        self.thresholds = {
            'silhouette_score': {'warning': 0.3, 'critical': 0.2},
            'calinski_harabasz': {'warning': 100, 'critical': 50},
            'davies_bouldin': {'warning': 2.0, 'critical': 3.0},
            'cluster_balance': {'warning': 0.6, 'critical': 0.4},
            'prediction_confidence': {'warning': 0.7, 'critical': 0.5}
        }
        
        # Metrics tracking
        self.metrics_config = {
            'clustering_metrics': ['silhouette_score', 'calinski_harabasz', 'davies_bouldin'],
            'business_metrics': ['segment_distribution', 'customer_movement', 'revenue_impact'],
            'operational_metrics': ['prediction_latency', 'throughput', 'memory_usage']
        }
    
    def evaluate_model_performance(self, 
                                 features: pd.DataFrame,
                                 predictions: np.ndarray,
                                 customer_data: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """
        Evaluate comprehensive model performance.
        
        Args:
            features: Feature data used for predictions
            predictions: Model predictions
            customer_data: Additional customer data for business metrics
            
        Returns:
            Performance evaluation results
        """
        start_time = datetime.now()
        
        evaluation_results = {
            'timestamp': start_time,
            'model_name': self.model_name,
            'data_size': len(features),
            'clustering_metrics': {},
            'business_metrics': {},
            'operational_metrics': {},
            'alerts_generated': []
        }
        
        try:
            # Clustering performance metrics
            clustering_metrics = self._compute_clustering_metrics(features, predictions)
            evaluation_results['clustering_metrics'] = clustering_metrics
            
            # Business performance metrics
            if customer_data is not None:
                business_metrics = self._compute_business_metrics(predictions, customer_data)
                evaluation_results['business_metrics'] = business_metrics
            
            # Operational metrics
            operational_metrics = self._compute_operational_metrics(features, start_time)
            evaluation_results['operational_metrics'] = operational_metrics
            
            # Check for performance alerts
            alerts = self._check_performance_alerts(evaluation_results)
            evaluation_results['alerts_generated'] = alerts
            
            # Store in performance history
            self.performance_history.append(evaluation_results)
            
            # Maintain history limit
            if len(self.performance_history) > 1000:
                self.performance_history = self.performance_history[-1000:]
            
            # Update baseline if this is first evaluation
            if self.baseline_performance is None:
                self.baseline_performance = clustering_metrics.copy()
            
            logger.info(f"Performance evaluation completed for {len(features)} samples")
            return evaluation_results
            
        except Exception as e:
            logger.error(f"Error evaluating model performance: {e}")
            evaluation_results['error'] = str(e)
            return evaluation_results
    
    def _compute_clustering_metrics(self, features: pd.DataFrame, predictions: np.ndarray) -> Dict[str, Any]:
        """Compute clustering quality metrics."""
        metrics = {}
        
        try:
            # Ensure we have numeric features only
            numeric_features = features.select_dtypes(include=[np.number]).fillna(0)
            
            if len(np.unique(predictions)) > 1:
                # Silhouette Score (higher is better)
                silhouette = silhouette_score(numeric_features, predictions)
                metrics['silhouette_score'] = float(silhouette)
                
                # Calinski-Harabasz Score (higher is better)
                ch_score = calinski_harabasz_score(numeric_features, predictions)
                metrics['calinski_harabasz'] = float(ch_score)
                
                # Davies-Bouldin Score (lower is better)
                db_score = davies_bouldin_score(numeric_features, predictions)
                metrics['davies_bouldin'] = float(db_score)
                
                # Cluster balance (entropy-based)
                balance_score = self._compute_cluster_balance(predictions)
                metrics['cluster_balance'] = balance_score
                
                # Intra-cluster and inter-cluster distances
                intra_dist, inter_dist = self._compute_cluster_distances(numeric_features, predictions)
                metrics['avg_intra_cluster_distance'] = float(intra_dist)
                metrics['avg_inter_cluster_distance'] = float(inter_dist)
                
                # Cluster statistics
                cluster_stats = self._compute_cluster_statistics(numeric_features, predictions)
                metrics['cluster_statistics'] = cluster_stats
                
            else:
                metrics['error'] = 'All predictions are identical - no clustering achieved'
                metrics['silhouette_score'] = -1.0
                metrics['cluster_balance'] = 0.0
            
        except Exception as e:
            logger.error(f"Error computing clustering metrics: {e}")
            metrics['error'] = str(e)
        
        return metrics
    
    def _compute_business_metrics(self, predictions: np.ndarray, customer_data: pd.DataFrame) -> Dict[str, Any]:
        """Compute business-relevant metrics."""
        metrics = {}
        
        try:
            # Segment distribution
            unique_segments, counts = np.unique(predictions, return_counts=True)
            segment_distribution = {
                f'segment_{i}': {'count': int(count), 'percentage': float(count / len(predictions) * 100)}
                for i, count in zip(unique_segments, counts)
            }
            metrics['segment_distribution'] = segment_distribution
            
            # Customer value by segment (if transaction amount available)
            if 'transaction_amount' in customer_data.columns:
                segment_values = []
                for segment in unique_segments:
                    segment_customers = customer_data[predictions == segment]
                    avg_value = segment_customers['transaction_amount'].mean()
                    total_value = segment_customers['transaction_amount'].sum()
                    segment_values.append({
                        'segment': int(segment),
                        'avg_customer_value': float(avg_value),
                        'total_segment_value': float(total_value),
                        'customer_count': int(np.sum(predictions == segment))
                    })
                
                metrics['segment_values'] = segment_values
            
            # Category distribution by segment
            if 'merchant_category' in customer_data.columns:
                category_distribution = {}
                for segment in unique_segments:
                    segment_data = customer_data[predictions == segment]
                    category_counts = segment_data['merchant_category'].value_counts()
                    category_distribution[f'segment_{segment}'] = {
                        category: int(count) for category, count in category_counts.head(5).items()
                    }
                
                metrics['category_distribution_by_segment'] = category_distribution
            
            # Segment stability (if historical predictions available)
            if hasattr(self, 'previous_predictions'):
                stability_score = self._compute_segment_stability(predictions, self.previous_predictions)
                metrics['segment_stability'] = stability_score
            
            # Store current predictions for next stability calculation
            self.previous_predictions = predictions.copy()
            
        except Exception as e:
            logger.error(f"Error computing business metrics: {e}")
            metrics['error'] = str(e)
        
        return metrics
    
    def _compute_operational_metrics(self, features: pd.DataFrame, start_time: datetime) -> Dict[str, Any]:
        """Compute operational performance metrics."""
        metrics = {}
        
        try:
            # Processing time
            processing_time = (datetime.now() - start_time).total_seconds()
            metrics['processing_time_seconds'] = processing_time
            
            # Throughput (samples per second)
            throughput = len(features) / processing_time if processing_time > 0 else 0
            metrics['throughput_samples_per_second'] = throughput
            
            # Data quality indicators
            missing_data_percentage = features.isnull().sum().sum() / (len(features) * len(features.columns)) * 100
            metrics['missing_data_percentage'] = float(missing_data_percentage)
            
            # Feature statistics
            numeric_features = features.select_dtypes(include=[np.number])
            metrics['feature_statistics'] = {
                'mean_values': numeric_features.mean().to_dict(),
                'std_values': numeric_features.std().to_dict(),
                'zero_variance_features': [col for col in numeric_features.columns if numeric_features[col].std() == 0]
            }
            
        except Exception as e:
            logger.error(f"Error computing operational metrics: {e}")
            metrics['error'] = str(e)
        
        return metrics
    
    def _compute_cluster_balance(self, predictions: np.ndarray) -> float:
        """Compute cluster balance using entropy."""
        unique_labels, counts = np.unique(predictions, return_counts=True)
        if len(unique_labels) <= 1:
            return 0.0
        
        # Compute entropy
        proportions = counts / np.sum(counts)
        entropy = -np.sum(proportions * np.log(proportions + 1e-10))
        max_entropy = np.log(len(unique_labels))
        
        # Normalize entropy to [0, 1]
        balance_score = entropy / max_entropy if max_entropy > 0 else 0.0
        return float(balance_score)
    
    def _compute_cluster_distances(self, features: pd.DataFrame, predictions: np.ndarray) -> Tuple[float, float]:
        """Compute average intra-cluster and inter-cluster distances."""
        try:
            # Intra-cluster distances
            intra_distances = []
            cluster_centers = []
            
            for cluster_id in np.unique(predictions):
                cluster_points = features[predictions == cluster_id]
                if len(cluster_points) > 1:
                    cluster_center = cluster_points.mean()
                    distances = np.sqrt(((cluster_points - cluster_center) ** 2).sum(axis=1))
                    intra_distances.extend(distances)
                    cluster_centers.append(cluster_center)
            
            avg_intra_distance = np.mean(intra_distances) if intra_distances else 0.0
            
            # Inter-cluster distances
            inter_distances = []
            for i in range(len(cluster_centers)):
                for j in range(i + 1, len(cluster_centers)):
                    dist = np.sqrt(((cluster_centers[i] - cluster_centers[j]) ** 2).sum())
                    inter_distances.append(dist)
            
            avg_inter_distance = np.mean(inter_distances) if inter_distances else 0.0
            
            return avg_intra_distance, avg_inter_distance
            
        except Exception as e:
            logger.error(f"Error computing cluster distances: {e}")
            return 0.0, 0.0
    
    def _compute_cluster_statistics(self, features: pd.DataFrame, predictions: np.ndarray) -> Dict[str, Any]:
        """Compute detailed cluster statistics."""
        stats = {}
        
        try:
            for cluster_id in np.unique(predictions):
                cluster_data = features[predictions == cluster_id]
                
                cluster_stats = {
                    'size': len(cluster_data),
                    'percentage': len(cluster_data) / len(features) * 100,
                    'feature_means': cluster_data.mean().to_dict(),
                    'feature_stds': cluster_data.std().to_dict()
                }
                
                stats[f'cluster_{cluster_id}'] = cluster_stats
                
        except Exception as e:
            logger.error(f"Error computing cluster statistics: {e}")
            stats['error'] = str(e)
        
        return stats
    
    def _compute_segment_stability(self, current_predictions: np.ndarray, previous_predictions: np.ndarray) -> float:
        """Compute stability of segment assignments between runs."""
        if len(current_predictions) != len(previous_predictions):
            return 0.0
        
        # Compute percentage of customers that stayed in same segment
        stable_customers = np.sum(current_predictions == previous_predictions)
        stability_score = stable_customers / len(current_predictions)
        
        return float(stability_score)
    
    def _check_performance_alerts(self, evaluation_results: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Check if performance metrics trigger alerts."""
        alerts = []
        
        clustering_metrics = evaluation_results.get('clustering_metrics', {})
        
        # Check each metric against thresholds
        for metric_name, thresholds in self.thresholds.items():
            if metric_name in clustering_metrics:
                value = clustering_metrics[metric_name]
                
                # Handle different threshold directions
                if metric_name == 'davies_bouldin':
                    # Lower is better for Davies-Bouldin
                    if value > thresholds['critical']:
                        alerts.append({
                            'level': 'critical',
                            'metric': metric_name,
                            'value': value,
                            'threshold': thresholds['critical'],
                            'message': f'{metric_name} is critically high: {value:.3f} > {thresholds["critical"]}'
                        })
                    elif value > thresholds['warning']:
                        alerts.append({
                            'level': 'warning',
                            'metric': metric_name,
                            'value': value,
                            'threshold': thresholds['warning'],
                            'message': f'{metric_name} is above warning threshold: {value:.3f} > {thresholds["warning"]}'
                        })
                else:
                    # Higher is better for other metrics
                    if value < thresholds['critical']:
                        alerts.append({
                            'level': 'critical',
                            'metric': metric_name,
                            'value': value,
                            'threshold': thresholds['critical'],
                            'message': f'{metric_name} is critically low: {value:.3f} < {thresholds["critical"]}'
                        })
                    elif value < thresholds['warning']:
                        alerts.append({
                            'level': 'warning',
                            'metric': metric_name,
                            'value': value,
                            'threshold': thresholds['warning'],
                            'message': f'{metric_name} is below warning threshold: {value:.3f} < {thresholds["warning"]}'
                        })
        
        # Store alerts
        for alert in alerts:
            alert['timestamp'] = datetime.now()
            alert['model_name'] = self.model_name
            self.alerts.append(alert)
        
        # Limit alerts history
        if len(self.alerts) > 500:
            self.alerts = self.alerts[-500:]
        
        return alerts
    
    def get_performance_trends(self, days_back: int = 30) -> Dict[str, Any]:
        """
        Get performance trends over specified period.
        
        Args:
            days_back: Number of days to analyze
            
        Returns:
            Performance trends analysis
        """
        cutoff_date = datetime.now() - timedelta(days=days_back)
        
        # Filter recent performance data
        recent_performance = [
            perf for perf in self.performance_history
            if perf['timestamp'] >= cutoff_date
        ]
        
        if not recent_performance:
            return {'error': 'No performance data in specified period'}
        
        trends = {
            'period_days': days_back,
            'total_evaluations': len(recent_performance),
            'metric_trends': {},
            'alert_summary': {},
            'performance_stability': {}
        }
        
        # Analyze metric trends
        for metric_category in ['clustering_metrics', 'business_metrics', 'operational_metrics']:
            category_trends = {}
            
            # Extract metric values over time
            for metric_name in self.metrics_config.get(metric_category, []):
                values = []
                timestamps = []
                
                for perf in recent_performance:
                    if metric_name in perf.get(metric_category, {}):
                        values.append(perf[metric_category][metric_name])
                        timestamps.append(perf['timestamp'])
                
                if len(values) > 1:
                    # Compute trend statistics
                    trend_stats = self._compute_trend_statistics(values, timestamps)
                    category_trends[metric_name] = trend_stats
            
            trends['metric_trends'][metric_category] = category_trends
        
        # Alert summary
        recent_alerts = [
            alert for alert in self.alerts
            if alert['timestamp'] >= cutoff_date
        ]
        
        alert_counts = {'critical': 0, 'warning': 0}
        for alert in recent_alerts:
            alert_counts[alert['level']] += 1
        
        trends['alert_summary'] = {
            'total_alerts': len(recent_alerts),
            'alert_counts': alert_counts,
            'most_frequent_alerts': self._get_most_frequent_alerts(recent_alerts)
        }
        
        return trends
    
    def _compute_trend_statistics(self, values: List[float], timestamps: List[datetime]) -> Dict[str, Any]:
        """Compute trend statistics for a metric."""
        values_array = np.array(values)
        
        return {
            'current_value': float(values[-1]),
            'previous_value': float(values[0]) if len(values) > 1 else float(values[0]),
            'mean_value': float(np.mean(values_array)),
            'std_value': float(np.std(values_array)),
            'min_value': float(np.min(values_array)),
            'max_value': float(np.max(values_array)),
            'trend_direction': 'increasing' if values[-1] > values[0] else 'decreasing',
            'change_percentage': float((values[-1] - values[0]) / values[0] * 100) if values[0] != 0 else 0.0,
            'volatility': float(np.std(values_array) / np.mean(values_array)) if np.mean(values_array) != 0 else 0.0
        }
    
    def _get_most_frequent_alerts(self, alerts: List[Dict[str, Any]]) -> Dict[str, int]:
        """Get most frequently triggered alerts."""
        alert_counts = {}
        
        for alert in alerts:
            metric = alert['metric']
            alert_counts[metric] = alert_counts.get(metric, 0) + 1
        
        # Sort by frequency
        sorted_alerts = sorted(alert_counts.items(), key=lambda x: x[1], reverse=True)
        return dict(sorted_alerts[:5])  # Top 5
    
    def generate_performance_report(self, 
                                  output_dir: str = "reports/performance",
                                  include_plots: bool = True) -> str:
        """
        Generate comprehensive performance report.
        
        Args:
            output_dir: Directory to save report
            include_plots: Whether to include performance plots
            
        Returns:
            Path to generated report
        """
        try:
            # Create output directory
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            
            # Generate report data
            report_data = {
                'model_name': self.model_name,
                'report_timestamp': datetime.now(),
                'total_evaluations': len(self.performance_history),
                'baseline_performance': self.baseline_performance,
                'current_performance': self.performance_history[-1] if self.performance_history else None,
                'performance_trends': self.get_performance_trends(30),
                'recent_alerts': self.alerts[-10:] if self.alerts else [],
                'summary': self._generate_performance_summary()
            }
            
            # Save report as JSON
            report_filename = f"performance_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            report_path = Path(output_dir) / report_filename
            
            with open(report_path, 'w') as f:
                json.dump(report_data, f, indent=2, default=str)
            
            # Generate plots if requested
            if include_plots and self.performance_history:
                self._generate_performance_plots(output_dir)
            
            logger.info(f"Performance report generated: {report_path}")
            return str(report_path)
            
        except Exception as e:
            logger.error(f"Error generating performance report: {e}")
            raise
    
    def _generate_performance_summary(self) -> Dict[str, Any]:
        """Generate performance summary."""
        if not self.performance_history:
            return {'error': 'No performance history available'}
        
        current_perf = self.performance_history[-1]
        
        summary = {
            'current_status': 'healthy',
            'key_metrics': {},
            'trend_summary': {},
            'recommendations': []
        }
        
        # Extract key metrics
        clustering_metrics = current_perf.get('clustering_metrics', {})
        if 'silhouette_score' in clustering_metrics:
            summary['key_metrics']['silhouette_score'] = clustering_metrics['silhouette_score']
            
            if clustering_metrics['silhouette_score'] < 0.3:
                summary['current_status'] = 'warning'
                summary['recommendations'].append('Consider model retraining - silhouette score is low')
        
        if 'cluster_balance' in clustering_metrics:
            summary['key_metrics']['cluster_balance'] = clustering_metrics['cluster_balance']
            
            if clustering_metrics['cluster_balance'] < 0.6:
                summary['recommendations'].append('Clusters are imbalanced - review segmentation strategy')
        
        # Recent alerts
        recent_alerts = [alert for alert in self.alerts if alert['timestamp'] > datetime.now() - timedelta(days=7)]
        if recent_alerts:
            summary['current_status'] = 'warning' if any(a['level'] == 'critical' for a in recent_alerts) else 'caution'
            summary['recent_alert_count'] = len(recent_alerts)
        
        return summary
    
    def _generate_performance_plots(self, output_dir: str):
        """Generate performance trend plots."""
        try:
            if len(self.performance_history) < 2:
                return
            
            # Extract data for plotting
            timestamps = [perf['timestamp'] for perf in self.performance_history[-50:]]  # Last 50 evaluations
            silhouette_scores = [
                perf['clustering_metrics'].get('silhouette_score', np.nan) 
                for perf in self.performance_history[-50:]
            ]
            cluster_balance = [
                perf['clustering_metrics'].get('cluster_balance', np.nan)
                for perf in self.performance_history[-50:]
            ]
            
            # Create subplots
            fig, axes = plt.subplots(2, 1, figsize=(12, 8))
            
            # Silhouette score trend
            axes[0].plot(timestamps, silhouette_scores, marker='o', linewidth=2)
            axes[0].set_title('Silhouette Score Trend')
            axes[0].set_ylabel('Silhouette Score')
            axes[0].grid(True, alpha=0.3)
            axes[0].axhline(y=self.thresholds['silhouette_score']['warning'], 
                           color='orange', linestyle='--', alpha=0.7, label='Warning')
            axes[0].axhline(y=self.thresholds['silhouette_score']['critical'], 
                           color='red', linestyle='--', alpha=0.7, label='Critical')
            axes[0].legend()
            
            # Cluster balance trend
            axes[1].plot(timestamps, cluster_balance, marker='s', linewidth=2, color='green')
            axes[1].set_title('Cluster Balance Trend')
            axes[1].set_ylabel('Balance Score')
            axes[1].set_xlabel('Time')
            axes[1].grid(True, alpha=0.3)
            axes[1].axhline(y=self.thresholds['cluster_balance']['warning'],
                           color='orange', linestyle='--', alpha=0.7, label='Warning')
            axes[1].axhline(y=self.thresholds['cluster_balance']['critical'],
                           color='red', linestyle='--', alpha=0.7, label='Critical')
            axes[1].legend()
            
            plt.tight_layout()
            plt.xticks(rotation=45)
            
            # Save plot
            plot_filename = f"performance_trends_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            plot_path = Path(output_dir) / plot_filename
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Performance plots saved to {plot_path}")
            
        except Exception as e:
            logger.error(f"Error generating performance plots: {e}")
    
    def save_monitor_state(self, filepath: str):
        """Save monitor state to file."""
        try:
            state = {
                'model_name': self.model_name,
                'performance_history': self.performance_history,
                'alerts': self.alerts,
                'baseline_performance': self.baseline_performance,
                'thresholds': self.thresholds
            }
            
            with open(filepath, 'wb') as f:
                pickle.dump(state, f)
            
            logger.info(f"Monitor state saved to {filepath}")
            
        except Exception as e:
            logger.error(f"Error saving monitor state: {e}")
            raise
    
    def load_monitor_state(self, filepath: str):
        """Load monitor state from file."""
        try:
            with open(filepath, 'rb') as f:
                state = pickle.load(f)
            
            self.model_name = state.get('model_name', self.model_name)
            self.performance_history = state.get('performance_history', [])
            self.alerts = state.get('alerts', [])
            self.baseline_performance = state.get('baseline_performance')
            self.thresholds = state.get('thresholds', self.thresholds)
            
            logger.info(f"Monitor state loaded from {filepath}")
            
        except Exception as e:
            logger.error(f"Error loading monitor state: {e}")
            raise