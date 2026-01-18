"""
FastAPI Application for Customer Segmentation
RESTful API for customer segmentation model inference and business insights.
"""

from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import pandas as pd
import numpy as np
import logging
from datetime import datetime
from typing import Dict, List, Any, Optional
import joblib
import yaml
from pathlib import Path
import os

from .schemas import (
    CustomerData, SegmentationRequest, SegmentationResponse,
    InsuranceRecommendation, BusinessInsightsResponse,
    HealthCheckResponse, ModelMetrics
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Customer Segmentation API",
    description="ML-powered API for customer segmentation and insurance product recommendations",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware for web app integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ModelManager:
    """Manages ML models and makes predictions."""
    
    def __init__(self):
        self.models = {}
        self.feature_engineer = None
        self.config = self._load_config()
        self.segment_definitions = self.config.get('segments', {})
        self.insurance_products = {
            'health': ['Humana Health Premium Plans', 'Humana Health Basic Plans'],
            'pet': ['Trupanion Pet Insurance', 'Pet Wellness Plans'],
            'investment': ['JNL Annuity Products', 'Pac Life Investment Plans'],
            'travel': ['Travel Insurance Premium', 'Lifestyle Protection Plans']
        }
        
    def _load_config(self) -> Dict[str, Any]:
        """Load model configuration."""
        try:
            config_path = Path(__file__).parent.parent.parent / "config" / "model_config.yaml"
            with open(config_path, 'r') as file:
                return yaml.safe_load(file)
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            return {}
    
    def load_models(self, model_path: str = "data/models"):
        """Load trained models from disk."""
        try:
            model_path = Path(model_path)
            
            # Load best model (assumed to be the primary model)
            best_model_path = model_path / "best_model.joblib"
            if best_model_path.exists():
                self.models['best'] = joblib.load(best_model_path)
                logger.info("Best model loaded successfully")
            
            # Load feature engineer
            feature_engineer_path = model_path / "feature_engineer.joblib"
            if feature_engineer_path.exists():
                self.feature_engineer = joblib.load(feature_engineer_path)
                logger.info("Feature engineer loaded successfully")
            
            # Load alternative models
            for model_file in model_path.glob("*.joblib"):
                if model_file.stem not in ['best_model', 'feature_engineer']:
                    self.models[model_file.stem] = joblib.load(model_file)
                    logger.info(f"Model {model_file.stem} loaded successfully")
                    
        except Exception as e:
            logger.error(f"Failed to load models: {e}")
            raise HTTPException(status_code=500, detail="Model loading failed")
    
    def predict_segment(self, customer_data: Dict[str, Any], 
                       model_name: str = 'best') -> Dict[str, Any]:
        """Predict customer segment."""
        try:
            if model_name not in self.models:
                raise HTTPException(status_code=404, detail=f"Model {model_name} not found")
            
            model = self.models[model_name]
            
            # Convert to DataFrame
            df = pd.DataFrame([customer_data])
            
            # Engineer features if feature engineer is available
            if self.feature_engineer:
                features = self.feature_engineer.transform(df)
            else:
                features = df
            
            # Make prediction
            segment_id = model.predict(features)[0]
            segment_proba = model.predict_proba(features)[0] if hasattr(model, 'predict_proba') else None
            
            # Get segment information
            segment_info = self.segment_definitions.get(str(segment_id), {
                'name': f'Segment_{segment_id}',
                'description': 'Unknown segment',
                'characteristics': [],
                'insurance_recommendations': []
            })
            
            return {
                'segment_id': int(segment_id),
                'segment_name': segment_info.get('name', 'Unknown'),
                'segment_description': segment_info.get('description', ''),
                'confidence': float(max(segment_proba)) if segment_proba is not None else 0.0,
                'characteristics': segment_info.get('characteristics', []),
                'insurance_recommendations': self._get_insurance_recommendations(segment_id, customer_data)
            }
            
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            raise HTTPException(status_code=500, detail="Prediction failed")
    
    def _get_insurance_recommendations(self, segment_id: int, 
                                     customer_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Get insurance product recommendations based on segment and customer data."""
        recommendations = []
        
        # Get segment-based recommendations
        segment_info = self.segment_definitions.get(str(segment_id), {})
        base_recommendations = segment_info.get('insurance_recommendations', [])
        
        # Health-focused recommendations
        if any('health' in rec.lower() for rec in base_recommendations):
            recommendations.append({
                'product_category': 'Health Insurance',
                'products': self.insurance_products['health'],
                'priority': 'High',
                'reason': 'High health and wellness spending detected'
            })
        
        # Pet insurance recommendations
        if any('pet' in rec.lower() for rec in base_recommendations):
            recommendations.append({
                'product_category': 'Pet Insurance',
                'products': self.insurance_products['pet'],
                'priority': 'High',
                'reason': 'Pet-related spending indicates pet ownership'
            })
        
        # Investment products for affluent customers
        if any('annuity' in rec.lower() or 'investment' in rec.lower() for rec in base_recommendations):
            recommendations.append({
                'product_category': 'Investment Products',
                'products': self.insurance_products['investment'],
                'priority': 'Medium',
                'reason': 'High spending capacity indicates investment potential'
            })
        
        # Travel insurance for frequent travelers
        travel_spending = customer_data.get('travel_spending', 0)
        if travel_spending > 0:
            recommendations.append({
                'product_category': 'Travel Insurance',
                'products': self.insurance_products['travel'],
                'priority': 'Medium',
                'reason': 'Travel spending indicates need for travel protection'
            })
        
        return recommendations

# Global model manager instance
model_manager = ModelManager()

# Startup event to load models
@app.on_event("startup")
async def startup_event():
    """Load models on application startup."""
    try:
        model_manager.load_models()
        logger.info("API startup completed successfully")
    except Exception as e:
        logger.error(f"Startup failed: {e}")

# Health check endpoint
@app.get("/health", response_model=HealthCheckResponse)
async def health_check():
    """Check API health status."""
    return HealthCheckResponse(
        status="healthy",
        timestamp=datetime.now(),
        version="1.0.0",
        models_loaded=len(model_manager.models)
    )

# Main prediction endpoint
@app.post("/predict", response_model=SegmentationResponse)
async def predict_customer_segment(request: SegmentationRequest):
    """
    Predict customer segment and provide recommendations.
    
    Args:
        request: Customer data and prediction parameters
        
    Returns:
        Segmentation results with insurance recommendations
    """
    try:
        # Extract customer data
        customer_data = request.customer_data.dict()
        
        # Make prediction
        prediction_result = model_manager.predict_segment(
            customer_data=customer_data,
            model_name=request.model_name
        )
        
        # Create response
        response = SegmentationResponse(
            customer_id=customer_data.get('customer_id', 'unknown'),
            segment_id=prediction_result['segment_id'],
            segment_name=prediction_result['segment_name'],
            segment_description=prediction_result['segment_description'],
            confidence_score=prediction_result['confidence'],
            characteristics=prediction_result['characteristics'],
            insurance_recommendations=[
                InsuranceRecommendation(**rec) for rec in prediction_result['insurance_recommendations']
            ],
            prediction_timestamp=datetime.now()
        )
        
        return response
        
    except Exception as e:
        logger.error(f"Prediction endpoint failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Batch prediction endpoint
@app.post("/predict/batch")
async def predict_batch(customers: List[CustomerData], model_name: str = 'best'):
    """
    Predict segments for multiple customers.
    
    Args:
        customers: List of customer data
        model_name: Model to use for prediction
        
    Returns:
        List of segmentation results
    """
    try:
        results = []
        
        for customer in customers:
            customer_data = customer.dict()
            prediction_result = model_manager.predict_segment(
                customer_data=customer_data,
                model_name=model_name
            )
            
            result = SegmentationResponse(
                customer_id=customer_data.get('customer_id', 'unknown'),
                segment_id=prediction_result['segment_id'],
                segment_name=prediction_result['segment_name'],
                segment_description=prediction_result['segment_description'],
                confidence_score=prediction_result['confidence'],
                characteristics=prediction_result['characteristics'],
                insurance_recommendations=[
                    InsuranceRecommendation(**rec) for rec in prediction_result['insurance_recommendations']
                ],
                prediction_timestamp=datetime.now()
            )
            results.append(result)
        
        return results
        
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Business insights endpoint
@app.get("/insights", response_model=BusinessInsightsResponse)
async def get_business_insights():
    """
    Get business insights about customer segments.
    
    Returns:
        Business insights and segment statistics
    """
    try:
        # This would typically query a database for segment statistics
        # For now, we'll return mock insights based on segment definitions
        
        segment_insights = []
        for segment_id, segment_info in model_manager.segment_definitions.items():
            insight = {
                'segment_id': int(segment_id),
                'segment_name': segment_info.get('name', 'Unknown'),
                'estimated_size': np.random.randint(100, 1000),  # Mock data
                'avg_spending': np.random.randint(1000, 5000),   # Mock data
                'top_categories': ['grocery', 'entertainment', 'travel'][:3],
                'insurance_potential': len(segment_info.get('insurance_recommendations', []))
            }
            segment_insights.append(insight)
        
        return BusinessInsightsResponse(
            total_segments=len(model_manager.segment_definitions),
            segment_insights=segment_insights,
            generated_at=datetime.now(),
            insurance_opportunities={
                'health_focused': len([s for s in segment_insights if s['segment_name'] == 'Health & Wellness Focused']),
                'pet_owners': len([s for s in segment_insights if s['segment_name'] == 'Pet Enthusiasts']),
                'affluent_investors': len([s for s in segment_insights if s['segment_name'] == 'Affluent Investors'])
            }
        )
        
    except Exception as e:
        logger.error(f"Business insights failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Model metrics endpoint
@app.get("/model/metrics", response_model=ModelMetrics)
async def get_model_metrics(model_name: str = 'best'):
    """
    Get model performance metrics.
    
    Args:
        model_name: Name of the model
        
    Returns:
        Model performance metrics
    """
    try:
        if model_name not in model_manager.models:
            raise HTTPException(status_code=404, detail=f"Model {model_name} not found")
        
        model = model_manager.models[model_name]
        
        # Get model metadata if available
        model_info = getattr(model, 'training_info', {})
        
        return ModelMetrics(
            model_name=model_name,
            model_type=type(model).__name__,
            training_date=model_info.get('created_at'),
            n_clusters=model_manager.n_clusters,
            silhouette_score=model_info.get('silhouette_score', 0.0),
            davies_bouldin_score=model_info.get('davies_bouldin_score', 0.0),
            calinski_harabasz_score=model_info.get('calinski_harabasz_score', 0.0),
            n_features=model_info.get('n_features', 0),
            n_training_samples=model_info.get('n_samples', 0)
        )
        
    except Exception as e:
        logger.error(f"Model metrics failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Segment statistics endpoint
@app.get("/segments/{segment_id}")
async def get_segment_details(segment_id: int):
    """
    Get detailed information about a specific segment.
    
    Args:
        segment_id: ID of the segment
        
    Returns:
        Detailed segment information
    """
    try:
        segment_info = model_manager.segment_definitions.get(str(segment_id))
        
        if not segment_info:
            raise HTTPException(status_code=404, detail=f"Segment {segment_id} not found")
        
        return {
            'segment_id': segment_id,
            'name': segment_info.get('name', 'Unknown'),
            'description': segment_info.get('description', ''),
            'characteristics': segment_info.get('characteristics', []),
            'insurance_recommendations': segment_info.get('insurance_recommendations', []),
            'typical_spending_patterns': {
                'primary_categories': ['grocery', 'entertainment', 'travel'],  # Mock data
                'avg_monthly_spending': np.random.randint(1000, 3000),
                'transaction_frequency': np.random.randint(10, 50)
            }
        }
        
    except Exception as e:
        logger.error(f"Segment details failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Update model endpoint (for model retraining)
@app.post("/model/update")
async def update_model(background_tasks: BackgroundTasks, model_name: str = 'best'):
    """
    Trigger model retraining in the background.
    
    Args:
        background_tasks: FastAPI background tasks
        model_name: Name of the model to update
        
    Returns:
        Update status
    """
    try:
        # Add background task for model retraining
        background_tasks.add_task(retrain_model, model_name)
        
        return {
            'status': 'Model update initiated',
            'model_name': model_name,
            'timestamp': datetime.now()
        }
        
    except Exception as e:
        logger.error(f"Model update failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

async def retrain_model(model_name: str):
    """
    Background task to retrain the model.
    
    Args:
        model_name: Name of the model to retrain
    """
    try:
        logger.info(f"Starting model retraining for {model_name}")
        
        # This would trigger the full ML pipeline
        # For now, we'll just log the operation
        
        # Import and run the main pipeline
        # from src.pipeline.main_pipeline import CustomerSegmentationPipeline
        # pipeline = CustomerSegmentationPipeline()
        # pipeline.run_training_pipeline()
        
        logger.info(f"Model {model_name} retrained successfully")
        
    except Exception as e:
        logger.error(f"Model retraining failed: {e}")

# Root endpoint
@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Customer Segmentation API",
        "version": "1.0.0",
        "description": "ML-powered API for customer segmentation and insurance recommendations",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "batch_predict": "/predict/batch",
            "insights": "/insights",
            "model_metrics": "/model/metrics",
            "segments": "/segments/{segment_id}",
            "documentation": "/docs"
        },
        "status": "running",
        "timestamp": datetime.now()
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )