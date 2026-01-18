"""
Models Package for Customer Segmentation
Implements various ML algorithms for customer clustering and segmentation.
"""

__version__ = "1.0.0"
__author__ = "Customer Segmentation Team"

from .base_model import BaseModel
from .random_forest_model import RandomForestSegmentationModel
from .xgboost_model import XGBoostSegmentationModel
from .neural_network_model import NeuralNetworkSegmentationModel

__all__ = [
    'BaseModel',
    'RandomForestSegmentationModel', 
    'XGBoostSegmentationModel',
    'NeuralNetworkSegmentationModel'
]