"""
Pydantic Schemas for Customer Segmentation API
Defines request/response models for the FastAPI application.
"""

from pydantic import BaseModel, Field
from datetime import datetime
from typing import List, Optional, Dict, Any
from enum import Enum

class SegmentType(str, Enum):
    """Customer segment types."""
    BUDGET_CONSCIOUS = "Budget Conscious"
    HEALTH_WELLNESS = "Health & Wellness Focused"
    PET_ENTHUSIASTS = "Pet Enthusiasts"
    ENTERTAINMENT_TRAVEL = "Entertainment & Travel"
    AFFLUENT_INVESTORS = "Affluent Investors"

class InsuranceProductCategory(str, Enum):
    """Insurance product categories."""
    HEALTH = "Health Insurance"
    PET = "Pet Insurance"
    INVESTMENT = "Investment Products"
    TRAVEL = "Travel Insurance"
    LIFE = "Life Insurance"

class PriorityLevel(str, Enum):
    """Priority levels for recommendations."""
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"

# Request Models
class CustomerData(BaseModel):
    """Customer transaction and profile data."""
    customer_id: str = Field(..., description="Unique customer identifier")
    
    # Basic spending features
    total_spending: float = Field(..., ge=0, description="Total spending amount")
    avg_transaction_amount: float = Field(..., ge=0, description="Average transaction amount")
    transaction_count: int = Field(..., ge=0, description="Number of transactions")
    
    # Category spending (optional with defaults)
    grocery_spending: Optional[float] = Field(0.0, ge=0, description="Grocery spending amount")
    entertainment_spending: Optional[float] = Field(0.0, ge=0, description="Entertainment spending amount")
    travel_spending: Optional[float] = Field(0.0, ge=0, description="Travel spending amount")
    education_spending: Optional[float] = Field(0.0, ge=0, description="Education spending amount")
    restaurant_spending: Optional[float] = Field(0.0, ge=0, description="Restaurant spending amount")
    shopping_spending: Optional[float] = Field(0.0, ge=0, description="Shopping spending amount")
    utilities_spending: Optional[float] = Field(0.0, ge=0, description="Utilities spending amount")
    
    # Special categories for insurance recommendations
    health_medical_spending: Optional[float] = Field(0.0, ge=0, description="Health/medical spending amount")
    pet_treatment_spending: Optional[float] = Field(0.0, ge=0, description="Pet treatment spending amount")
    fitness_spending: Optional[float] = Field(0.0, ge=0, description="Fitness spending amount")
    
    # Behavioral features
    transaction_frequency: Optional[float] = Field(None, ge=0, description="Transactions per day")
    merchant_diversity: Optional[int] = Field(None, ge=0, description="Number of unique merchants")
    category_diversity: Optional[int] = Field(None, ge=0, description="Number of spending categories")
    spending_volatility: Optional[float] = Field(None, ge=0, description="Spending volatility measure")
    
    # Time-based features
    weekend_spending_ratio: Optional[float] = Field(None, ge=0, le=1, description="Ratio of weekend spending")
    monthly_spending_volatility: Optional[float] = Field(None, ge=0, description="Monthly spending variation")
    
    # Customer demographics (optional)
    age: Optional[int] = Field(None, ge=18, le=100, description="Customer age")
    income_bracket: Optional[str] = Field(None, description="Income bracket")
    location: Optional[str] = Field(None, description="Customer location")
    
    class Config:
        schema_extra = {
            "example": {
                "customer_id": "CUST001",
                "total_spending": 2500.00,
                "avg_transaction_amount": 85.50,
                "transaction_count": 30,
                "grocery_spending": 800.00,
                "entertainment_spending": 400.00,
                "travel_spending": 600.00,
                "health_medical_spending": 200.00,
                "pet_treatment_spending": 150.00,
                "fitness_spending": 100.00,
                "transaction_frequency": 1.2,
                "merchant_diversity": 15,
                "category_diversity": 8,
                "spending_volatility": 0.3,
                "weekend_spending_ratio": 0.35,
                "age": 32,
                "income_bracket": "middle",
                "location": "urban"
            }
        }

class SegmentationRequest(BaseModel):
    """Request for customer segmentation prediction."""
    customer_data: CustomerData = Field(..., description="Customer transaction data")
    model_name: str = Field("best", description="Model to use for prediction")
    include_recommendations: bool = Field(True, description="Include insurance recommendations")
    
    class Config:
        schema_extra = {
            "example": {
                "customer_data": {
                    "customer_id": "CUST001",
                    "total_spending": 2500.00,
                    "avg_transaction_amount": 85.50,
                    "transaction_count": 30,
                    "grocery_spending": 800.00,
                    "entertainment_spending": 400.00,
                    "travel_spending": 600.00,
                    "health_medical_spending": 200.00,
                    "pet_treatment_spending": 150.00
                },
                "model_name": "best",
                "include_recommendations": True
            }
        }

# Response Models
class InsuranceRecommendation(BaseModel):
    """Insurance product recommendation."""
    product_category: InsuranceProductCategory = Field(..., description="Category of insurance product")
    products: List[str] = Field(..., description="Specific product recommendations")
    priority: PriorityLevel = Field(..., description="Recommendation priority level")
    reason: str = Field(..., description="Reason for recommendation")
    estimated_value: Optional[float] = Field(None, description="Estimated value/savings")
    
    class Config:
        schema_extra = {
            "example": {
                "product_category": "Health Insurance",
                "products": ["Humana Health Premium Plans", "Humana Health Basic Plans"],
                "priority": "High",
                "reason": "High health and wellness spending detected",
                "estimated_value": 1200.0
            }
        }

class SegmentationResponse(BaseModel):
    """Response with segmentation results and recommendations."""
    customer_id: str = Field(..., description="Customer identifier")
    segment_id: int = Field(..., description="Predicted segment ID")
    segment_name: str = Field(..., description="Segment name")
    segment_description: str = Field(..., description="Segment description")
    confidence_score: float = Field(..., ge=0, le=1, description="Prediction confidence")
    
    characteristics: List[str] = Field(default_factory=list, description="Segment characteristics")
    insurance_recommendations: List[InsuranceRecommendation] = Field(
        default_factory=list, 
        description="Personalized insurance recommendations"
    )
    
    prediction_timestamp: datetime = Field(..., description="When prediction was made")
    
    # Additional insights
    spending_profile: Optional[Dict[str, float]] = Field(None, description="Spending breakdown by category")
    risk_score: Optional[float] = Field(None, ge=0, le=1, description="Customer risk score")
    
    class Config:
        schema_extra = {
            "example": {
                "customer_id": "CUST001",
                "segment_id": 1,
                "segment_name": "Health & Wellness Focused",
                "segment_description": "High spending on health, fitness, and medical categories",
                "confidence_score": 0.85,
                "characteristics": [
                    "High health/medical spending",
                    "Regular fitness/wellness purchases",
                    "Health-conscious lifestyle"
                ],
                "insurance_recommendations": [
                    {
                        "product_category": "Health Insurance",
                        "products": ["Humana Health Premium Plans"],
                        "priority": "High",
                        "reason": "High health spending indicates health consciousness",
                        "estimated_value": 1200.0
                    }
                ],
                "prediction_timestamp": "2024-01-16T10:30:00Z"
            }
        }

class HealthCheckResponse(BaseModel):
    """API health check response."""
    status: str = Field(..., description="API status")
    timestamp: datetime = Field(..., description="Health check timestamp")
    version: str = Field(..., description="API version")
    models_loaded: int = Field(..., description="Number of loaded models")
    
    class Config:
        schema_extra = {
            "example": {
                "status": "healthy",
                "timestamp": "2024-01-16T10:30:00Z",
                "version": "1.0.0",
                "models_loaded": 3
            }
        }

class SegmentInsight(BaseModel):
    """Business insights for a customer segment."""
    segment_id: int = Field(..., description="Segment identifier")
    segment_name: str = Field(..., description="Segment name")
    estimated_size: int = Field(..., description="Estimated number of customers in segment")
    avg_spending: float = Field(..., description="Average spending per customer")
    top_categories: List[str] = Field(..., description="Top spending categories")
    insurance_potential: int = Field(..., description="Number of insurance opportunities")
    growth_trend: Optional[str] = Field(None, description="Segment growth trend")
    
    class Config:
        schema_extra = {
            "example": {
                "segment_id": 1,
                "segment_name": "Health & Wellness Focused",
                "estimated_size": 450,
                "avg_spending": 2800.0,
                "top_categories": ["health_medical", "fitness", "grocery"],
                "insurance_potential": 2,
                "growth_trend": "increasing"
            }
        }

class BusinessInsightsResponse(BaseModel):
    """Business insights across all segments."""
    total_segments: int = Field(..., description="Total number of segments")
    segment_insights: List[SegmentInsight] = Field(..., description="Insights per segment")
    generated_at: datetime = Field(..., description="When insights were generated")
    
    insurance_opportunities: Dict[str, int] = Field(
        ..., 
        description="Insurance opportunities by category"
    )
    
    market_trends: Optional[Dict[str, Any]] = Field(None, description="Market trend analysis")
    
    class Config:
        schema_extra = {
            "example": {
                "total_segments": 5,
                "segment_insights": [
                    {
                        "segment_id": 1,
                        "segment_name": "Health & Wellness Focused",
                        "estimated_size": 450,
                        "avg_spending": 2800.0,
                        "top_categories": ["health_medical", "fitness"],
                        "insurance_potential": 2
                    }
                ],
                "generated_at": "2024-01-16T10:30:00Z",
                "insurance_opportunities": {
                    "health_focused": 450,
                    "pet_owners": 220,
                    "affluent_investors": 180
                }
            }
        }

class ModelMetrics(BaseModel):
    """Model performance metrics."""
    model_name: str = Field(..., description="Model name")
    model_type: str = Field(..., description="Type of model algorithm")
    training_date: Optional[datetime] = Field(None, description="When model was trained")
    
    # Clustering metrics
    n_clusters: int = Field(..., description="Number of clusters/segments")
    silhouette_score: float = Field(..., description="Silhouette score")
    davies_bouldin_score: float = Field(..., description="Davies-Bouldin score")
    calinski_harabasz_score: float = Field(..., description="Calinski-Harabasz score")
    
    # Training data info
    n_features: int = Field(..., description="Number of features used")
    n_training_samples: int = Field(..., description="Number of training samples")
    
    # Performance info
    training_duration: Optional[float] = Field(None, description="Training time in seconds")
    memory_usage: Optional[float] = Field(None, description="Model memory usage in MB")
    
    class Config:
        schema_extra = {
            "example": {
                "model_name": "best",
                "model_type": "XGBoostModel",
                "training_date": "2024-01-15T08:00:00Z",
                "n_clusters": 5,
                "silhouette_score": 0.72,
                "davies_bouldin_score": 0.85,
                "calinski_harabasz_score": 1250.5,
                "n_features": 45,
                "n_training_samples": 5000,
                "training_duration": 120.5,
                "memory_usage": 15.2
            }
        }

class BatchPredictionRequest(BaseModel):
    """Batch prediction request for multiple customers."""
    customers: List[CustomerData] = Field(..., description="List of customers")
    model_name: str = Field("best", description="Model to use")
    include_recommendations: bool = Field(True, description="Include recommendations")
    
    class Config:
        schema_extra = {
            "example": {
                "customers": [
                    {
                        "customer_id": "CUST001",
                        "total_spending": 2500.00,
                        "avg_transaction_amount": 85.50,
                        "transaction_count": 30
                    },
                    {
                        "customer_id": "CUST002", 
                        "total_spending": 1200.00,
                        "avg_transaction_amount": 45.20,
                        "transaction_count": 25
                    }
                ],
                "model_name": "best",
                "include_recommendations": True
            }
        }

class ErrorResponse(BaseModel):
    """Error response model."""
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    timestamp: datetime = Field(..., description="Error timestamp")
    request_id: Optional[str] = Field(None, description="Request identifier")
    
    class Config:
        schema_extra = {
            "example": {
                "error": "ValidationError",
                "message": "Invalid customer data provided",
                "timestamp": "2024-01-16T10:30:00Z",
                "request_id": "req_12345"
            }
        }

# Configuration Models
class ModelConfig(BaseModel):
    """Model configuration."""
    name: str = Field(..., description="Model name")
    algorithm: str = Field(..., description="Algorithm type")
    hyperparameters: Dict[str, Any] = Field(..., description="Model hyperparameters")
    features: List[str] = Field(..., description="Feature list")
    
class DeploymentConfig(BaseModel):
    """Deployment configuration."""
    environment: str = Field(..., description="Deployment environment")
    model_version: str = Field(..., description="Model version")
    api_version: str = Field(..., description="API version")
    scaling_config: Dict[str, Any] = Field(..., description="Scaling configuration")