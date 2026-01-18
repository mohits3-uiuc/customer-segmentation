"""
Evaluation Package for Customer Segmentation
Provides comprehensive model evaluation and comparison tools.
"""

__version__ = "1.0.0"
__author__ = "Customer Segmentation Team"

from .model_evaluator import ModelEvaluator
from .model_comparison import ModelComparison

__all__ = [
    'ModelEvaluator',
    'ModelComparison'
]