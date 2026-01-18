#!/bin/bash
# CloudFormation Stack Deployment Script

set -e

# Configuration
STACK_NAME=${STACK_NAME:-customer-segmentation-infrastructure}
TEMPLATE_FILE=${TEMPLATE_FILE:-cloudformation-infrastructure.yaml}
PARAMETERS_FILE=${PARAMETERS_FILE:-parameters.json}
AWS_REGION=${AWS_REGION:-us-east-1}
PROJECT_NAME=${PROJECT_NAME:-customer-segmentation}
ENVIRONMENT=${ENVIRONMENT:-production}

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Create parameters file if it doesn't exist
create_parameters_file() {
    if [ ! -f "$PARAMETERS_FILE" ]; then
        log_info "Creating parameters file: $PARAMETERS_FILE"
        
        # Prompt for database password
        echo -n "Enter database password (min 8 characters): "
        read -s DB_PASSWORD
        echo
        
        cat > "$PARAMETERS_FILE" << EOF
[
    {
        "ParameterKey": "ProjectName",
        "ParameterValue": "$PROJECT_NAME"
    },
    {
        "ParameterKey": "Environment",
        "ParameterValue": "$ENVIRONMENT"
    },
    {
        "ParameterKey": "DatabasePassword",
        "ParameterValue": "$DB_PASSWORD"
    }
]
EOF
        
        log_info "Parameters file created"
    else
        log_info "Using existing parameters file: $PARAMETERS_FILE"
    fi
}

# Validate CloudFormation template
validate_template() {
    log_info "Validating CloudFormation template..."
    
    aws cloudformation validate-template \
        --template-body file://$TEMPLATE_FILE \
        --region $AWS_REGION
    
    log_info "Template validation successful"
}

# Deploy stack
deploy_stack() {
    log_info "Deploying CloudFormation stack: $STACK_NAME"
    
    # Check if stack exists
    if aws cloudformation describe-stacks --stack-name $STACK_NAME --region $AWS_REGION &> /dev/null; then
        log_info "Stack exists, updating..."
        OPERATION="update-stack"
    else
        log_info "Stack doesn't exist, creating..."
        OPERATION="create-stack"
    fi
    
    # Deploy stack
    aws cloudformation $OPERATION \
        --stack-name $STACK_NAME \
        --template-body file://$TEMPLATE_FILE \
        --parameters file://$PARAMETERS_FILE \
        --capabilities CAPABILITY_NAMED_IAM \
        --region $AWS_REGION
    
    log_info "Stack deployment initiated"
}

# Wait for stack completion
wait_for_stack() {
    log_info "Waiting for stack deployment to complete..."
    
    if aws cloudformation describe-stacks --stack-name $STACK_NAME --region $AWS_REGION | grep -q "CREATE_IN_PROGRESS\|UPDATE_IN_PROGRESS"; then
        aws cloudformation wait stack-create-complete \
            --stack-name $STACK_NAME \
            --region $AWS_REGION 2>/dev/null || \
        aws cloudformation wait stack-update-complete \
            --stack-name $STACK_NAME \
            --region $AWS_REGION
    fi
    
    # Check final status
    STATUS=$(aws cloudformation describe-stacks \
        --stack-name $STACK_NAME \
        --region $AWS_REGION \
        --query "Stacks[0].StackStatus" \
        --output text)
    
    if [[ "$STATUS" == "CREATE_COMPLETE" || "$STATUS" == "UPDATE_COMPLETE" ]]; then
        log_info "Stack deployment completed successfully"
    else
        log_error "Stack deployment failed with status: $STATUS"
        exit 1
    fi
}

# Get stack outputs
get_stack_outputs() {
    log_info "Getting stack outputs..."
    
    aws cloudformation describe-stacks \
        --stack-name $STACK_NAME \
        --region $AWS_REGION \
        --query "Stacks[0].Outputs[*].[OutputKey,OutputValue]" \
        --output table
}

# Create deployment configuration
create_deployment_config() {
    log_info "Creating deployment configuration..."
    
    # Get stack outputs as JSON
    OUTPUTS=$(aws cloudformation describe-stacks \
        --stack-name $STACK_NAME \
        --region $AWS_REGION \
        --query "Stacks[0].Outputs" \
        --output json)
    
    # Extract key values
    ECR_URI=$(echo "$OUTPUTS" | jq -r '.[] | select(.OutputKey=="ECRRepositoryURI") | .OutputValue')
    ECS_CLUSTER=$(echo "$OUTPUTS" | jq -r '.[] | select(.OutputKey=="ECSClusterName") | .OutputValue')
    TARGET_GROUP_ARN=$(echo "$OUTPUTS" | jq -r '.[] | select(.OutputKey=="TargetGroupArn") | .OutputValue')
    ECS_SECURITY_GROUP=$(echo "$OUTPUTS" | jq -r '.[] | select(.OutputKey=="ECSSecurityGroupId") | .OutputValue')
    PRIVATE_SUBNETS=$(echo "$OUTPUTS" | jq -r '.[] | select(.OutputKey=="PrivateSubnetIds") | .OutputValue')
    DATABASE_ENDPOINT=$(echo "$OUTPUTS" | jq -r '.[] | select(.OutputKey=="DatabaseEndpoint") | .OutputValue')
    REDIS_ENDPOINT=$(echo "$OUTPUTS" | jq -r '.[] | select(.OutputKey=="RedisEndpoint") | .OutputValue')
    EXECUTION_ROLE_ARN=$(echo "$OUTPUTS" | jq -r '.[] | select(.OutputKey=="ECSTaskExecutionRoleArn") | .OutputValue')
    TASK_ROLE_ARN=$(echo "$OUTPUTS" | jq -r '.[] | select(.OutputKey=="ECSTaskRoleArn") | .OutputValue')
    
    # Create deployment config
    cat > deployment-config.json << EOF
{
    "ecrRepositoryUri": "$ECR_URI",
    "ecsCluster": "$ECS_CLUSTER",
    "targetGroupArn": "$TARGET_GROUP_ARN",
    "securityGroups": ["$ECS_SECURITY_GROUP"],
    "subnets": ["$(echo $PRIVATE_SUBNETS | sed 's/,/", "/g')"],
    "databaseEndpoint": "$DATABASE_ENDPOINT",
    "redisEndpoint": "$REDIS_ENDPOINT",
    "executionRoleArn": "$EXECUTION_ROLE_ARN",
    "taskRoleArn": "$TASK_ROLE_ARN",
    "region": "$AWS_REGION",
    "environment": "$ENVIRONMENT"
}
EOF
    
    log_info "Deployment configuration saved to deployment-config.json"
}

# Delete stack
delete_stack() {
    log_warn "This will delete the entire infrastructure stack. Are you sure? (y/N)"
    read -r response
    
    if [[ "$response" =~ ^([yY][eE][sS]|[yY])$ ]]; then
        log_info "Deleting CloudFormation stack: $STACK_NAME"
        
        aws cloudformation delete-stack \
            --stack-name $STACK_NAME \
            --region $AWS_REGION
        
        log_info "Waiting for stack deletion..."
        aws cloudformation wait stack-delete-complete \
            --stack-name $STACK_NAME \
            --region $AWS_REGION
        
        log_info "Stack deleted successfully"
    else
        log_info "Stack deletion cancelled"
    fi
}

# Get stack status
get_stack_status() {
    if aws cloudformation describe-stacks --stack-name $STACK_NAME --region $AWS_REGION &> /dev/null; then
        STATUS=$(aws cloudformation describe-stacks \
            --stack-name $STACK_NAME \
            --region $AWS_REGION \
            --query "Stacks[0].StackStatus" \
            --output text)
        
        log_info "Stack Status: $STATUS"
        
        # Show recent events
        log_info "Recent stack events:"
        aws cloudformation describe-stack-events \
            --stack-name $STACK_NAME \
            --region $AWS_REGION \
            --max-items 10 \
            --query "StackEvents[*].[Timestamp,LogicalResourceId,ResourceStatus,ResourceStatusReason]" \
            --output table
    else
        log_info "Stack $STACK_NAME does not exist"
    fi
}

# Main function
deploy() {
    log_info "Starting infrastructure deployment..."
    
    create_parameters_file
    validate_template
    deploy_stack
    wait_for_stack
    get_stack_outputs
    create_deployment_config
    
    log_info "Infrastructure deployment completed!"
    log_info "Next steps:"
    log_info "1. Use deployment-config.json for application deployment"
    log_info "2. Run ./deploy-ecs.sh to deploy the application"
}

# Script logic
case "${1:-deploy}" in
    deploy)
        deploy
        ;;
    delete)
        delete_stack
        ;;
    status)
        get_stack_status
        ;;
    outputs)
        get_stack_outputs
        ;;
    validate)
        validate_template
        ;;
    config)
        create_deployment_config
        ;;
    *)
        echo "Usage: $0 {deploy|delete|status|outputs|validate|config}"
        echo ""
        echo "Commands:"
        echo "  deploy    - Deploy infrastructure stack"
        echo "  delete    - Delete infrastructure stack"
        echo "  status    - Get stack status and recent events"
        echo "  outputs   - Show stack outputs"
        echo "  validate  - Validate CloudFormation template"
        echo "  config    - Create deployment configuration from stack outputs"
        echo ""
        echo "Environment variables:"
        echo "  STACK_NAME - CloudFormation stack name"
        echo "  AWS_REGION - AWS region"
        echo "  PROJECT_NAME - Project name"
        echo "  ENVIRONMENT - Environment (development/staging/production)"
        exit 1
        ;;
esac