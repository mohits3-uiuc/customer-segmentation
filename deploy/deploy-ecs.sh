#!/bin/bash
# AWS ECS Deployment Script for Customer Segmentation ML Pipeline

set -e

# Configuration
AWS_REGION=${AWS_REGION:-us-east-1}
ECR_REPOSITORY=${ECR_REPOSITORY:-customer-segmentation}
ECS_CLUSTER=${ECS_CLUSTER:-ml-production}
ECS_SERVICE=${ECS_SERVICE:-customer-segmentation-service}
TASK_DEFINITION=${TASK_DEFINITION:-customer-segmentation-task}
IMAGE_TAG=${IMAGE_TAG:-latest}

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check prerequisites
check_prerequisites() {
    log_info "Checking prerequisites..."
    
    # Check if AWS CLI is installed
    if ! command -v aws &> /dev/null; then
        log_error "AWS CLI is not installed. Please install it first."
        exit 1
    fi
    
    # Check if Docker is installed
    if ! command -v docker &> /dev/null; then
        log_error "Docker is not installed. Please install it first."
        exit 1
    fi
    
    # Check AWS credentials
    if ! aws sts get-caller-identity &> /dev/null; then
        log_error "AWS credentials not configured. Please run 'aws configure'"
        exit 1
    fi
    
    log_info "Prerequisites check passed"
}

# Create ECR repository if it doesn't exist
create_ecr_repository() {
    log_info "Creating ECR repository if it doesn't exist..."
    
    aws ecr describe-repositories --repository-names $ECR_REPOSITORY --region $AWS_REGION &> /dev/null || {
        log_info "Creating ECR repository: $ECR_REPOSITORY"
        aws ecr create-repository \
            --repository-name $ECR_REPOSITORY \
            --region $AWS_REGION \
            --image-scanning-configuration scanOnPush=true
    }
    
    # Get ECR login token
    aws ecr get-login-password --region $AWS_REGION | docker login --username AWS --password-stdin $(aws sts get-caller-identity --query Account --output text).dkr.ecr.$AWS_REGION.amazonaws.com
}

# Build and push Docker image
build_and_push_image() {
    log_info "Building Docker image..."
    
    ECR_URI=$(aws sts get-caller-identity --query Account --output text).dkr.ecr.$AWS_REGION.amazonaws.com/$ECR_REPOSITORY
    
    # Build image
    docker build -t $ECR_REPOSITORY:$IMAGE_TAG .
    docker tag $ECR_REPOSITORY:$IMAGE_TAG $ECR_URI:$IMAGE_TAG
    docker tag $ECR_REPOSITORY:$IMAGE_TAG $ECR_URI:latest
    
    log_info "Pushing image to ECR..."
    docker push $ECR_URI:$IMAGE_TAG
    docker push $ECR_URI:latest
    
    echo $ECR_URI:$IMAGE_TAG
}

# Create ECS cluster
create_ecs_cluster() {
    log_info "Creating ECS cluster if it doesn't exist..."
    
    aws ecs describe-clusters --clusters $ECS_CLUSTER --region $AWS_REGION &> /dev/null || {
        log_info "Creating ECS cluster: $ECS_CLUSTER"
        aws ecs create-cluster \
            --cluster-name $ECS_CLUSTER \
            --capacity-providers FARGATE \
            --default-capacity-provider-strategy capacityProvider=FARGATE,weight=1 \
            --region $AWS_REGION
    }
}

# Register task definition
register_task_definition() {
    local image_uri=$1
    log_info "Registering ECS task definition..."
    
    # Create task definition JSON
    cat > task-definition.json << EOF
{
    "family": "$TASK_DEFINITION",
    "networkMode": "awsvpc",
    "requiresCompatibilities": ["FARGATE"],
    "cpu": "1024",
    "memory": "2048",
    "executionRoleArn": "arn:aws:iam::$(aws sts get-caller-identity --query Account --output text):role/ecsTaskExecutionRole",
    "taskRoleArn": "arn:aws:iam::$(aws sts get-caller-identity --query Account --output text):role/ecsTaskRole",
    "containerDefinitions": [
        {
            "name": "customer-segmentation-api",
            "image": "$image_uri",
            "portMappings": [
                {
                    "containerPort": 8000,
                    "protocol": "tcp"
                }
            ],
            "essential": true,
            "environment": [
                {"name": "AWS_REGION", "value": "$AWS_REGION"},
                {"name": "MODEL_ENV", "value": "production"}
            ],
            "logConfiguration": {
                "logDriver": "awslogs",
                "options": {
                    "awslogs-group": "/ecs/customer-segmentation",
                    "awslogs-region": "$AWS_REGION",
                    "awslogs-stream-prefix": "ecs"
                }
            },
            "healthCheck": {
                "command": ["CMD-SHELL", "curl -f http://localhost:8000/health || exit 1"],
                "interval": 30,
                "timeout": 5,
                "retries": 3,
                "startPeriod": 60
            }
        }
    ]
}
EOF

    # Register task definition
    aws ecs register-task-definition \
        --cli-input-json file://task-definition.json \
        --region $AWS_REGION
    
    # Clean up
    rm task-definition.json
}

# Create or update ECS service
create_or_update_service() {
    log_info "Creating or updating ECS service..."
    
    # Check if service exists
    if aws ecs describe-services --cluster $ECS_CLUSTER --services $ECS_SERVICE --region $AWS_REGION | grep -q "serviceName"; then
        log_info "Updating existing service..."
        aws ecs update-service \
            --cluster $ECS_CLUSTER \
            --service $ECS_SERVICE \
            --task-definition $TASK_DEFINITION \
            --region $AWS_REGION
    else
        log_info "Creating new service..."
        
        # Get default VPC and subnets
        VPC_ID=$(aws ec2 describe-vpcs --filters "Name=is-default,Values=true" --query "Vpcs[0].VpcId" --output text --region $AWS_REGION)
        SUBNET_IDS=$(aws ec2 describe-subnets --filters "Name=vpc-id,Values=$VPC_ID" --query "Subnets[*].SubnetId" --output text --region $AWS_REGION)
        
        # Create security group for ECS service
        SECURITY_GROUP_ID=$(aws ec2 create-security-group \
            --group-name customer-segmentation-sg \
            --description "Security group for customer segmentation service" \
            --vpc-id $VPC_ID \
            --region $AWS_REGION \
            --query "GroupId" --output text)
        
        # Add inbound rule for API access
        aws ec2 authorize-security-group-ingress \
            --group-id $SECURITY_GROUP_ID \
            --protocol tcp \
            --port 8000 \
            --cidr 0.0.0.0/0 \
            --region $AWS_REGION
        
        # Create service
        aws ecs create-service \
            --cluster $ECS_CLUSTER \
            --service-name $ECS_SERVICE \
            --task-definition $TASK_DEFINITION \
            --desired-count 2 \
            --launch-type FARGATE \
            --network-configuration "awsvpcConfiguration={subnets=[$SUBNET_IDS],securityGroups=[$SECURITY_GROUP_ID],assignPublicIp=ENABLED}" \
            --region $AWS_REGION
    fi
}

# Create CloudWatch Log Group
create_log_group() {
    log_info "Creating CloudWatch Log Group..."
    
    aws logs create-log-group \
        --log-group-name "/ecs/customer-segmentation" \
        --region $AWS_REGION 2>/dev/null || true
}

# Create IAM roles
create_iam_roles() {
    log_info "Creating IAM roles..."
    
    # ECS Task Execution Role
    cat > trust-policy.json << EOF
{
    "Version": "2012-10-17",
    "Statement": [
        {
            "Effect": "Allow",
            "Principal": {
                "Service": "ecs-tasks.amazonaws.com"
            },
            "Action": "sts:AssumeRole"
        }
    ]
}
EOF

    # Create execution role
    aws iam create-role \
        --role-name ecsTaskExecutionRole \
        --assume-role-policy-document file://trust-policy.json 2>/dev/null || true
    
    # Attach managed policy
    aws iam attach-role-policy \
        --role-name ecsTaskExecutionRole \
        --policy-arn arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy 2>/dev/null || true
    
    # Create task role with S3 and other permissions
    cat > task-role-policy.json << EOF
{
    "Version": "2012-10-17",
    "Statement": [
        {
            "Effect": "Allow",
            "Action": [
                "s3:GetObject",
                "s3:PutObject",
                "s3:DeleteObject",
                "s3:ListBucket"
            ],
            "Resource": "*"
        },
        {
            "Effect": "Allow",
            "Action": [
                "sagemaker:InvokeEndpoint",
                "sagemaker:DescribeEndpoint"
            ],
            "Resource": "*"
        },
        {
            "Effect": "Allow",
            "Action": [
                "cloudwatch:PutMetricData",
                "logs:CreateLogStream",
                "logs:PutLogEvents"
            ],
            "Resource": "*"
        }
    ]
}
EOF

    # Create task role
    aws iam create-role \
        --role-name ecsTaskRole \
        --assume-role-policy-document file://trust-policy.json 2>/dev/null || true
    
    # Put task role policy
    aws iam put-role-policy \
        --role-name ecsTaskRole \
        --policy-name CustomerSegmentationTaskPolicy \
        --policy-document file://task-role-policy.json 2>/dev/null || true
    
    # Clean up
    rm trust-policy.json task-role-policy.json
}

# Wait for service to be stable
wait_for_service() {
    log_info "Waiting for service to be stable..."
    
    aws ecs wait services-stable \
        --cluster $ECS_CLUSTER \
        --services $ECS_SERVICE \
        --region $AWS_REGION
    
    log_info "Service is stable!"
}

# Get service endpoint
get_service_endpoint() {
    log_info "Getting service endpoint..."
    
    # Get task ARNs
    TASK_ARNS=$(aws ecs list-tasks --cluster $ECS_CLUSTER --service-name $ECS_SERVICE --region $AWS_REGION --query "taskArns" --output text)
    
    if [ -n "$TASK_ARNS" ]; then
        for TASK_ARN in $TASK_ARNS; do
            # Get task details
            TASK_DETAILS=$(aws ecs describe-tasks --cluster $ECS_CLUSTER --tasks $TASK_ARN --region $AWS_REGION)
            
            # Extract public IP
            PUBLIC_IP=$(echo $TASK_DETAILS | grep -o '"publicIp":"[^"]*' | grep -o '[^"]*$')
            
            if [ -n "$PUBLIC_IP" ]; then
                log_info "Service endpoint: http://$PUBLIC_IP:8000"
                log_info "Health check: http://$PUBLIC_IP:8000/health"
                log_info "API docs: http://$PUBLIC_IP:8000/docs"
                break
            fi
        done
    else
        log_warn "No running tasks found"
    fi
}

# Main deployment function
deploy() {
    log_info "Starting deployment to AWS ECS..."
    
    check_prerequisites
    create_iam_roles
    create_log_group
    create_ecr_repository
    IMAGE_URI=$(build_and_push_image)
    create_ecs_cluster
    register_task_definition $IMAGE_URI
    create_or_update_service
    wait_for_service
    get_service_endpoint
    
    log_info "Deployment completed successfully!"
}

# Rollback function
rollback() {
    log_info "Rolling back to previous task definition..."
    
    # Get previous task definition revision
    CURRENT_REVISION=$(aws ecs describe-services --cluster $ECS_CLUSTER --services $ECS_SERVICE --region $AWS_REGION --query "services[0].taskDefinition" --output text | grep -o '[0-9]*$')
    PREVIOUS_REVISION=$((CURRENT_REVISION - 1))
    
    if [ $PREVIOUS_REVISION -lt 1 ]; then
        log_error "No previous revision to rollback to"
        exit 1
    fi
    
    PREVIOUS_TASK_DEF="$TASK_DEFINITION:$PREVIOUS_REVISION"
    
    log_info "Rolling back to: $PREVIOUS_TASK_DEF"
    
    aws ecs update-service \
        --cluster $ECS_CLUSTER \
        --service $ECS_SERVICE \
        --task-definition $PREVIOUS_TASK_DEF \
        --region $AWS_REGION
    
    wait_for_service
    
    log_info "Rollback completed!"
}

# Scale function
scale() {
    local desired_count=$1
    
    if [ -z "$desired_count" ]; then
        log_error "Please specify desired count"
        exit 1
    fi
    
    log_info "Scaling service to $desired_count instances..."
    
    aws ecs update-service \
        --cluster $ECS_CLUSTER \
        --service $ECS_SERVICE \
        --desired-count $desired_count \
        --region $AWS_REGION
    
    wait_for_service
    
    log_info "Service scaled to $desired_count instances"
}

# Status function
status() {
    log_info "Getting service status..."
    
    aws ecs describe-services \
        --cluster $ECS_CLUSTER \
        --services $ECS_SERVICE \
        --region $AWS_REGION \
        --query "services[0].{Status:status,Running:runningCount,Desired:desiredCount,Pending:pendingCount}"
}

# Cleanup function
cleanup() {
    log_warn "This will delete the ECS service and cluster. Are you sure? (y/N)"
    read -r response
    
    if [[ "$response" =~ ^([yY][eE][sS]|[yY])$ ]]; then
        log_info "Cleaning up resources..."
        
        # Delete service
        aws ecs update-service \
            --cluster $ECS_CLUSTER \
            --service $ECS_SERVICE \
            --desired-count 0 \
            --region $AWS_REGION 2>/dev/null || true
        
        aws ecs delete-service \
            --cluster $ECS_CLUSTER \
            --service $ECS_SERVICE \
            --region $AWS_REGION 2>/dev/null || true
        
        # Delete cluster
        aws ecs delete-cluster \
            --cluster $ECS_CLUSTER \
            --region $AWS_REGION 2>/dev/null || true
        
        log_info "Cleanup completed"
    else
        log_info "Cleanup cancelled"
    fi
}

# Main script logic
case "${1:-deploy}" in
    deploy)
        deploy
        ;;
    rollback)
        rollback
        ;;
    scale)
        scale $2
        ;;
    status)
        status
        ;;
    cleanup)
        cleanup
        ;;
    *)
        echo "Usage: $0 {deploy|rollback|scale <count>|status|cleanup}"
        echo ""
        echo "Commands:"
        echo "  deploy    - Deploy application to ECS"
        echo "  rollback  - Rollback to previous version"
        echo "  scale     - Scale service to specified count"
        echo "  status    - Get service status"
        echo "  cleanup   - Delete service and cluster"
        echo ""
        echo "Environment variables:"
        echo "  AWS_REGION - AWS region (default: us-east-1)"
        echo "  ECR_REPOSITORY - ECR repository name (default: customer-segmentation)"
        echo "  ECS_CLUSTER - ECS cluster name (default: ml-production)"
        echo "  ECS_SERVICE - ECS service name (default: customer-segmentation-service)"
        exit 1
        ;;
esac