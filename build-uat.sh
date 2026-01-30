#!/bin/bash
# build ./build-uat.sh
# Build and Deploy Script for UAT Environment
# Usage: ./build-uat.sh [VERSION] [--no-cache]
#   VERSION: Optional version tag (e.g., 1.0.0, v1.2.3)
#   --no-cache: Build without using cache

set -e  # Exit on error

ENVIRONMENT="uat"
COMPOSE_FILE="docker-compose.uat.yaml"
IMAGE_NAME="ai-liveness:uat"
CONTAINER_NAME="ai-liveness-app-uat"

# Parse arguments
VERSION=""
BUILD_ARGS=""
NO_CACHE_FLAG=""

for arg in "$@"; do
    case $arg in
        --no-cache)
            NO_CACHE_FLAG="--no-cache"
            BUILD_ARGS="--no-cache"
            ;;
        *)
            if [[ ! "$arg" =~ ^-- ]]; then
                VERSION="$arg"
            fi
            ;;
    esac
done

# If no version provided, use timestamp
if [ -z "$VERSION" ]; then
    VERSION=$(date +%Y%m%d-%H%M%S)
    echo "ℹ️  No version specified, using timestamp: $VERSION"
fi

# Validate version format (optional: alphanumeric, dots, dashes, underscores)
if [[ ! "$VERSION" =~ ^[a-zA-Z0-9._-]+$ ]]; then
    echo "⚠️  Warning: Version format may be invalid: $VERSION"
fi 
 
if [ ! -f .env.uat ]; then
     if [ -f .env.example ]; then
        cp .env.example .env.uat 
    else 
        exit 1
    fi
fi

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then 
    exit 1
fi

# Display build info
echo "📦 Version: $VERSION"
if [ -n "$NO_CACHE_FLAG" ]; then
    echo "🔨 Building with --no-cache flag..."
fi
 
docker-compose -f $COMPOSE_FILE down || true 
  
BUILD_DATE=$(date -u +'%Y-%m-%dT%H:%M:%SZ')
VCS_REF=$(git rev-parse --short HEAD 2>/dev/null || echo "unknown")

docker-compose -f $COMPOSE_FILE build \
    --build-arg ENVIRONMENT=$ENVIRONMENT \
    --build-arg BUILD_DATE="$BUILD_DATE" \
    --build-arg VCS_REF="$VCS_REF" \
    $NO_CACHE_FLAG

# Tag the image with version
VERSION_TAG="ai-liveness:$VERSION"
LATEST_TAG="ai-liveness:uat-latest" 
docker tag $IMAGE_NAME $VERSION_TAG || true
docker tag $IMAGE_NAME $LATEST_TAG || true
 
docker-compose -f $COMPOSE_FILE up -d

# Wait for health check
echo " Waiting for services to be healthy..."
sleep 10

# Check container status
if docker ps | grep -q $CONTAINER_NAME; then
    echo " deployment successful!" 
    docker ps | grep ai-liveness
    echo ""
    echo "Logs:"
    echo "   View logs with: docker-compose -f $COMPOSE_FILE logs -f"
    echo ""
    # Get BASE_URL from .env.uat or use default
    if [ -f .env.uat ]; then
        BASE_URL=$(grep "^BASE_URL=" .env.uat | cut -d '=' -f2 | tr -d '"' | tr -d "'" || echo "uat-ekyc-platform")
    else
        BASE_URL="uat-ekyc-platform"
    fi
    echo "Services:"
    echo "   Application: http://${BASE_URL}"
    # echo "   Nginx: http://localhost:8080"
    echo "Image Tags:"
    echo "   Version: $VERSION_TAG"
    echo "   Latest: $LATEST_TAG"
else
    echo "Error: Container failed to start. Check logs with:"
    echo "   docker-compose -f $COMPOSE_FILE logs"
    exit 1
fi
 