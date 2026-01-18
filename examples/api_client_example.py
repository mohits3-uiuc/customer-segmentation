"""
Example: API Usage Examples
Demonstrates how to interact with the Customer Segmentation API.
"""

import requests
import json
import time
from typing import Dict, List, Any
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# API Configuration
API_BASE_URL = "http://localhost:8000"  # Change for production deployment
API_TIMEOUT = 30


class CustomerSegmentationAPIClient:
    """Client for interacting with Customer Segmentation API."""
    
    def __init__(self, base_url: str = API_BASE_URL):
        """Initialize API client."""
        self.base_url = base_url.rstrip('/')
        self.session = requests.Session()
        self.session.headers.update({
            'Content-Type': 'application/json',
            'Accept': 'application/json'
        })
    
    def health_check(self) -> Dict[str, Any]:
        """Check API health status."""
        try:
            response = self.session.get(
                f"{self.base_url}/health",
                timeout=API_TIMEOUT
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            raise
    
    def predict_single_customer(self, customer_data: Dict[str, Any]) -> Dict[str, Any]:
        """Predict segmentation for single customer."""
        try:
            response = self.session.post(
                f"{self.base_url}/predict",
                json=customer_data,
                timeout=API_TIMEOUT
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"Single prediction failed: {e}")
            raise
    
    def predict_batch_customers(self, batch_data: Dict[str, Any]) -> Dict[str, Any]:
        """Predict segmentation for multiple customers."""
        try:
            response = self.session.post(
                f"{self.base_url}/predict/batch",
                json=batch_data,
                timeout=API_TIMEOUT * 2  # Longer timeout for batch
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"Batch prediction failed: {e}")
            raise
    
    def get_segment_details(self, segment_id: int) -> Dict[str, Any]:
        """Get details for a specific segment."""
        try:
            response = self.session.get(
                f"{self.base_url}/segments/{segment_id}",
                timeout=API_TIMEOUT
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"Get segment details failed: {e}")
            raise
    
    def get_customer_insights(self, customer_id: str) -> Dict[str, Any]:
        """Get insights for a specific customer."""
        try:
            response = self.session.get(
                f"{self.base_url}/insights/customer/{customer_id}",
                timeout=API_TIMEOUT
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"Get customer insights failed: {e}")
            raise
    
    def get_segments_overview(self) -> Dict[str, Any]:
        """Get overview of all segments."""
        try:
            response = self.session.get(
                f"{self.base_url}/insights/segments",
                timeout=API_TIMEOUT
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"Get segments overview failed: {e}")
            raise
    
    def get_insurance_recommendations(self, recommendation_data: Dict[str, Any]) -> Dict[str, Any]:
        """Get insurance product recommendations."""
        try:
            response = self.session.post(
                f"{self.base_url}/recommendations/insurance",
                json=recommendation_data,
                timeout=API_TIMEOUT
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"Get insurance recommendations failed: {e}")
            raise


def create_sample_customer_data():
    """Create sample customer data for testing."""
    
    # Single customer with multiple transactions
    single_customer = {
        "customer_id": "CUST001",
        "transactions": [
            {
                "amount": 125.50,
                "merchant_category": "grocery",
                "transaction_date": "2024-01-15",
                "merchant_name": "Whole Foods Market"
            },
            {
                "amount": 89.99,
                "merchant_category": "entertainment",
                "transaction_date": "2024-01-16",
                "merchant_name": "Netflix Subscription"
            },
            {
                "amount": 45.30,
                "merchant_category": "health",
                "transaction_date": "2024-01-17",
                "merchant_name": "CVS Pharmacy"
            }
        ]
    }
    
    # Batch of customers
    batch_customers = {
        "customers": [
            {
                "customer_id": "CUST002",
                "transactions": [
                    {
                        "amount": 450.00,
                        "merchant_category": "travel",
                        "transaction_date": "2024-01-18",
                        "merchant_name": "Delta Airlines"
                    },
                    {
                        "amount": 120.75,
                        "merchant_category": "education",
                        "transaction_date": "2024-01-19",
                        "merchant_name": "Coursera Course"
                    }
                ]
            },
            {
                "customer_id": "CUST003",
                "transactions": [
                    {
                        "amount": 235.80,
                        "merchant_category": "pet_treatment",
                        "transaction_date": "2024-01-20",
                        "merchant_name": "PetSmart Veterinary"
                    },
                    {
                        "amount": 67.45,
                        "merchant_category": "grocery",
                        "transaction_date": "2024-01-21",
                        "merchant_name": "Safeway"
                    }
                ]
            }
        ]
    }
    
    return single_customer, batch_customers


def demonstrate_api_usage():
    """Demonstrate various API usage scenarios."""
    
    logger.info("Starting API Usage Examples")
    
    # Initialize API client
    client = CustomerSegmentationAPIClient()
    
    try:
        # 1. Health Check
        logger.info("=== Health Check ===")
        health = client.health_check()
        logger.info(f"API Status: {health.get('status', 'Unknown')}")
        logger.info(f"Model Status: {health.get('model_status', 'Unknown')}")
        
        # 2. Single Customer Prediction
        logger.info("\n=== Single Customer Prediction ===")
        single_customer, batch_customers = create_sample_customer_data()
        
        prediction = client.predict_single_customer(single_customer)
        logger.info(f"Customer: {prediction['customer_id']}")
        logger.info(f"Segment: {prediction['segment_id']}")
        logger.info(f"Confidence: {prediction.get('confidence', 'N/A')}")
        
        # Display insurance recommendations
        if 'insurance_recommendations' in prediction:
            logger.info("Insurance Recommendations:")
            for rec in prediction['insurance_recommendations']:
                logger.info(f"  - {rec['product_name']} (Score: {rec['recommendation_score']:.2f})")
        
        # 3. Batch Customer Prediction
        logger.info("\n=== Batch Customer Prediction ===")
        batch_results = client.predict_batch_customers(batch_customers)
        
        logger.info(f"Processed {len(batch_results['predictions'])} customers")
        for pred in batch_results['predictions']:
            logger.info(f"Customer {pred['customer_id']}: Segment {pred['segment_id']}")
        
        # 4. Segment Details
        logger.info("\n=== Segment Details ===")
        segment_id = prediction['segment_id']
        segment_details = client.get_segment_details(segment_id)
        
        logger.info(f"Segment {segment_id} Details:")
        logger.info(f"  - Name: {segment_details.get('name', 'Unknown')}")
        logger.info(f"  - Description: {segment_details.get('description', 'N/A')}")
        logger.info(f"  - Size: {segment_details.get('size', 'N/A')} customers")
        
        # Display segment characteristics
        if 'characteristics' in segment_details:
            logger.info("  - Key Characteristics:")
            for char in segment_details['characteristics'][:3]:  # Show top 3
                logger.info(f"    • {char}")
        
        # 5. Customer Insights
        logger.info("\n=== Customer Insights ===")
        customer_id = single_customer['customer_id']
        try:
            insights = client.get_customer_insights(customer_id)
            
            logger.info(f"Customer {customer_id} Insights:")
            logger.info(f"  - Total Transactions: {insights.get('total_transactions', 'N/A')}")
            logger.info(f"  - Total Amount: ${insights.get('total_amount', 0):.2f}")
            logger.info(f"  - Primary Category: {insights.get('primary_category', 'N/A')}")
            
            # Top spending categories
            if 'spending_by_category' in insights:
                logger.info("  - Top Spending Categories:")
                for category, amount in list(insights['spending_by_category'].items())[:3]:
                    logger.info(f"    • {category}: ${amount:.2f}")
            
        except Exception as e:
            logger.warning(f"Customer insights not available: {e}")
        
        # 6. Segments Overview
        logger.info("\n=== Segments Overview ===")
        try:
            segments = client.get_segments_overview()
            
            logger.info("All Segments:")
            for segment in segments.get('segments', []):
                logger.info(f"  - Segment {segment['id']}: {segment['name']} ({segment['size']} customers)")
        
        except Exception as e:
            logger.warning(f"Segments overview not available: {e}")
        
        # 7. Insurance Recommendations
        logger.info("\n=== Insurance Recommendations ===")
        recommendation_request = {
            "customer_id": customer_id,
            "segment_id": segment_id,
            "spending_categories": ["health", "pet_treatment", "travel"],
            "total_spending": 500.0,
            "age_group": "25-35"
        }
        
        try:
            recommendations = client.get_insurance_recommendations(recommendation_request)
            
            logger.info(f"Insurance Recommendations for Customer {customer_id}:")
            for rec in recommendations.get('recommendations', []):
                logger.info(f"  - {rec['product_name']} by {rec['provider']}")
                logger.info(f"    Score: {rec['recommendation_score']:.2f}")
                logger.info(f"    Reason: {rec['recommendation_reason']}")
                logger.info(f"    Estimated Premium: ${rec.get('estimated_premium', 'N/A')}")
                logger.info("")
        
        except Exception as e:
            logger.warning(f"Insurance recommendations not available: {e}")
        
        logger.info("API usage examples completed successfully!")
        
    except Exception as e:
        logger.error(f"API example failed: {e}")
        raise


def performance_test():
    """Simple performance test for the API."""
    
    logger.info("\n=== Performance Test ===")
    
    client = CustomerSegmentationAPIClient()
    single_customer, _ = create_sample_customer_data()
    
    # Test single prediction performance
    num_requests = 10
    total_time = 0
    
    logger.info(f"Testing {num_requests} single predictions...")
    
    for i in range(num_requests):
        start_time = time.time()
        try:
            prediction = client.predict_single_customer(single_customer)
            end_time = time.time()
            total_time += (end_time - start_time)
            logger.info(f"Request {i+1}: {(end_time - start_time)*1000:.0f}ms")
        except Exception as e:
            logger.error(f"Request {i+1} failed: {e}")
    
    avg_time = total_time / num_requests
    logger.info(f"Average response time: {avg_time*1000:.0f}ms")
    logger.info(f"Requests per second: {1/avg_time:.1f}")


def main():
    """Main function to run all API examples."""
    
    try:
        # Run main demonstration
        demonstrate_api_usage()
        
        # Run performance test
        performance_test()
        
        print("\nAll API examples completed successfully!")
        
    except requests.ConnectionError:
        logger.error("Failed to connect to API. Make sure the server is running on http://localhost:8000")
    except Exception as e:
        logger.error(f"API examples failed: {e}")


if __name__ == "__main__":
    main()