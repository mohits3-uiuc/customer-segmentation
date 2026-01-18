"""
Pipeline Orchestration Utilities
Provides utilities for managing pipeline execution flow.
"""

import logging
import time
import traceback
from datetime import datetime
from typing import Dict, Any, Callable, List, Optional
from contextlib import contextmanager
import psutil
import threading

logger = logging.getLogger(__name__)

class PipelineExecutor:
    """
    Manages pipeline stage execution with monitoring and error handling.
    """
    
    def __init__(self):
        """Initialize pipeline executor."""
        self.stage_results = {}
        self.execution_stats = {}
        self._start_time = None
        self._current_stage = None
    
    def execute_stage(self, 
                     stage_name: str, 
                     stage_function: Callable,
                     *args, 
                     **kwargs) -> Any:
        """
        Execute a pipeline stage with monitoring.
        
        Args:
            stage_name: Name of the pipeline stage
            stage_function: Function to execute for this stage
            *args: Arguments to pass to stage function
            **kwargs: Keyword arguments to pass to stage function
            
        Returns:
            Result of stage execution
        """
        start_time = time.time()
        start_memory = psutil.Process().memory_info().rss / 1024 / 1024  # MB
        
        self._current_stage = stage_name
        logger.info(f"Starting stage: {stage_name}")
        
        try:
            # Execute the stage
            result = stage_function(*args, **kwargs)
            
            # Record success
            end_time = time.time()
            end_memory = psutil.Process().memory_info().rss / 1024 / 1024  # MB
            
            stage_stats = {
                'status': 'success',
                'start_time': datetime.fromtimestamp(start_time),
                'end_time': datetime.fromtimestamp(end_time),
                'duration_seconds': end_time - start_time,
                'memory_start_mb': start_memory,
                'memory_end_mb': end_memory,
                'memory_used_mb': end_memory - start_memory
            }
            
            self.stage_results[stage_name] = result
            self.execution_stats[stage_name] = stage_stats
            
            logger.info(f"Stage {stage_name} completed in {stage_stats['duration_seconds']:.1f}s")
            return result
            
        except Exception as e:
            # Record failure
            end_time = time.time()
            end_memory = psutil.Process().memory_info().rss / 1024 / 1024  # MB
            
            stage_stats = {
                'status': 'failed',
                'start_time': datetime.fromtimestamp(start_time),
                'end_time': datetime.fromtimestamp(end_time),
                'duration_seconds': end_time - start_time,
                'memory_start_mb': start_memory,
                'memory_end_mb': end_memory,
                'memory_used_mb': end_memory - start_memory,
                'error': str(e),
                'traceback': traceback.format_exc()
            }
            
            self.execution_stats[stage_name] = stage_stats
            
            logger.error(f"Stage {stage_name} failed after {stage_stats['duration_seconds']:.1f}s: {e}")
            raise
    
    def get_execution_summary(self) -> Dict[str, Any]:
        """Get summary of pipeline execution."""
        total_duration = sum(
            stats['duration_seconds'] 
            for stats in self.execution_stats.values()
        )
        
        successful_stages = [
            name for name, stats in self.execution_stats.items() 
            if stats['status'] == 'success'
        ]
        
        failed_stages = [
            name for name, stats in self.execution_stats.items() 
            if stats['status'] == 'failed'
        ]
        
        return {
            'total_stages': len(self.execution_stats),
            'successful_stages': len(successful_stages),
            'failed_stages': len(failed_stages),
            'total_duration_seconds': total_duration,
            'successful_stage_names': successful_stages,
            'failed_stage_names': failed_stages,
            'stage_details': self.execution_stats
        }


class PipelineMonitor:
    """
    Monitors pipeline execution with real-time metrics.
    """
    
    def __init__(self):
        """Initialize pipeline monitor."""
        self._monitoring = False
        self._monitor_thread = None
        self._metrics = {
            'cpu_usage': [],
            'memory_usage': [],
            'disk_io': [],
            'timestamps': []
        }
    
    def start_monitoring(self, interval: float = 10.0):
        """
        Start monitoring system resources.
        
        Args:
            interval: Monitoring interval in seconds
        """
        if self._monitoring:
            return
        
        self._monitoring = True
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop,
            args=(interval,),
            daemon=True
        )
        self._monitor_thread.start()
        logger.info(f"Started pipeline monitoring (interval: {interval}s)")
    
    def stop_monitoring(self):
        """Stop monitoring."""
        self._monitoring = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=5.0)
        logger.info("Stopped pipeline monitoring")
    
    def _monitor_loop(self, interval: float):
        """Monitor loop running in separate thread."""
        while self._monitoring:
            try:
                process = psutil.Process()
                
                # Get metrics
                cpu_percent = process.cpu_percent()
                memory_mb = process.memory_info().rss / 1024 / 1024
                io_counters = process.io_counters()
                disk_io_mb = (io_counters.read_bytes + io_counters.write_bytes) / 1024 / 1024
                
                # Store metrics
                self._metrics['cpu_usage'].append(cpu_percent)
                self._metrics['memory_usage'].append(memory_mb)
                self._metrics['disk_io'].append(disk_io_mb)
                self._metrics['timestamps'].append(datetime.now())
                
                # Keep only last 100 readings to prevent memory bloat
                for key in self._metrics:
                    if len(self._metrics[key]) > 100:
                        self._metrics[key] = self._metrics[key][-100:]
                
                time.sleep(interval)
                
            except Exception as e:
                logger.error(f"Monitoring error: {e}")
                time.sleep(interval)
    
    def get_current_metrics(self) -> Dict[str, Any]:
        """Get current system metrics."""
        try:
            process = psutil.Process()
            
            return {
                'timestamp': datetime.now(),
                'cpu_percent': process.cpu_percent(),
                'memory_mb': process.memory_info().rss / 1024 / 1024,
                'memory_percent': process.memory_percent(),
                'num_threads': process.num_threads(),
                'num_fds': process.num_fds() if hasattr(process, 'num_fds') else None,
                'disk_io_mb': (process.io_counters().read_bytes + process.io_counters().write_bytes) / 1024 / 1024
            }
            
        except Exception as e:
            logger.error(f"Error getting current metrics: {e}")
            return {'error': str(e)}
    
    def get_monitoring_summary(self) -> Dict[str, Any]:
        """Get summary of monitoring data."""
        if not self._metrics['cpu_usage']:
            return {'error': 'No monitoring data available'}
        
        return {
            'monitoring_duration': len(self._metrics['timestamps']),
            'cpu_usage': {
                'avg': sum(self._metrics['cpu_usage']) / len(self._metrics['cpu_usage']),
                'max': max(self._metrics['cpu_usage']),
                'min': min(self._metrics['cpu_usage'])
            },
            'memory_usage': {
                'avg_mb': sum(self._metrics['memory_usage']) / len(self._metrics['memory_usage']),
                'max_mb': max(self._metrics['memory_usage']),
                'min_mb': min(self._metrics['memory_usage'])
            },
            'disk_io': {
                'max_mb': max(self._metrics['disk_io']),
                'total_mb': self._metrics['disk_io'][-1] if self._metrics['disk_io'] else 0
            }
        }
    
    @contextmanager
    def monitor_context(self, interval: float = 10.0):
        """Context manager for monitoring."""
        try:
            self.start_monitoring(interval)
            yield self
        finally:
            self.stop_monitoring()


class PipelineHealthChecker:
    """
    Checks pipeline health and provides diagnostics.
    """
    
    def __init__(self):
        """Initialize health checker."""
        self.health_checks = []
    
    def add_health_check(self, name: str, check_function: Callable) -> None:
        """
        Add a health check function.
        
        Args:
            name: Name of the health check
            check_function: Function that returns True if healthy, False otherwise
        """
        self.health_checks.append({
            'name': name,
            'function': check_function
        })
    
    def run_health_checks(self) -> Dict[str, Any]:
        """
        Run all registered health checks.
        
        Returns:
            Health check results
        """
        results = {
            'overall_healthy': True,
            'checks': {},
            'check_time': datetime.now()
        }
        
        for check in self.health_checks:
            try:
                start_time = time.time()
                is_healthy = check['function']()
                duration = time.time() - start_time
                
                results['checks'][check['name']] = {
                    'status': 'healthy' if is_healthy else 'unhealthy',
                    'duration_seconds': duration
                }
                
                if not is_healthy:
                    results['overall_healthy'] = False
                    
            except Exception as e:
                results['checks'][check['name']] = {
                    'status': 'error',
                    'error': str(e)
                }
                results['overall_healthy'] = False
        
        return results
    
    def check_system_resources(self) -> bool:
        """Check if system has adequate resources."""
        try:
            # Check memory
            memory = psutil.virtual_memory()
            if memory.available < 1024 * 1024 * 1024:  # Less than 1GB available
                return False
            
            # Check disk space
            disk = psutil.disk_usage('/')
            if disk.free < 5 * 1024 * 1024 * 1024:  # Less than 5GB free
                return False
            
            # Check CPU
            cpu_percent = psutil.cpu_percent(interval=1)
            if cpu_percent > 90:  # CPU usage over 90%
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error checking system resources: {e}")
            return False
    
    def check_data_directories(self) -> bool:
        """Check if required data directories exist."""
        required_dirs = [
            'data/raw',
            'data/processed', 
            'data/models',
            'data/reports',
            'logs'
        ]
        
        for directory in required_dirs:
            if not os.path.exists(directory):
                logger.warning(f"Required directory missing: {directory}")
                return False
        
        return True
    
    def check_dependencies(self) -> bool:
        """Check if required dependencies are available."""
        try:
            import pandas
            import numpy
            import sklearn
            import xgboost
            import tensorflow
            import boto3
            return True
            
        except ImportError as e:
            logger.error(f"Missing required dependency: {e}")
            return False