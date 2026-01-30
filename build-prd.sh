#!/bin/bash

# Build and Deploy Script for PRD Environment
# Usage: ./build-prd.sh [VERSION] [--no-cache] [--confirm]
#   VERSION: Optional version tag (e.g., 1.0.0, v1.2.3)
#   --no-cache: Build without using cache
#   --confirm: Skip confirmation prompt

set -e  # Exit on error

ENVIRONMENT="prd"
COMPOSE_FILE="docker-compose.prd.yaml"
IMAGE_NAME="ai-liveness:prd"
CONTAINER_NAME="ai-liveness-app-prd"

# Parse arguments
VERSION=""
NO_CACHE=""
CONFIRM_FLAG=""

for arg in "$@"; do
    case $arg in
        --no-cache)
            NO_CACHE="--no-cache"
            ;;
        --confirm)
            CONFIRM_FLAG="--confirm"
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

echo "=========================================="
echo "Building and Deploying to PRD Environment"
echo "=========================================="

# Safety check for PRD
if [ -z "$CONFIRM_FLAG" ]; then
    echo "⚠️  WARNING: You are about to deploy to PRODUCTION!"
    echo "⚠️  Version: $VERSION"
    echo "⚠️  This will affect live users."
    echo ""
    read -p "Are you sure you want to continue? (yes/no): " confirm
    if [ "$confirm" != "yes" ]; then
        echo "❌ Deployment cancelled."
        exit 1
    fi
fi

# Check if .env.prd exists
if [ ! -f .env.prd ]; then
    echo "⚠️  Warning: .env.prd file not found. Creating from .env.example..."
    if [ -f .env.example ]; then
        cp .env.example .env.prd
        echo "✅ Created .env.prd from .env.example"
        echo "❌ ERROR: .env.prd must be configured with production values!"
        echo "   Please update .env.prd before deploying to production."
        exit 1
    else
        echo "❌ Error: .env.example not found. Please create .env.prd manually."
        exit 1
    fi
fi

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo "❌ Error: Docker is not running. Please start Docker and try again."
    exit 1
fi

# Display build info
echo "📦 Version: $VERSION"
if [ -n "$NO_CACHE" ]; then
    echo "🔨 Building with --no-cache flag..."
fi

# Create backup of current running container
if docker ps | grep -q $CONTAINER_NAME; then
    echo "💾 Creating backup of current PRD deployment..."
    BACKUP_TAG="ai-liveness:prd-backup-$(date +%Y%m%d-%H%M%S)"
    docker commit $CONTAINER_NAME $BACKUP_TAG || true
    echo "✅ Backup created: $BACKUP_TAG"
fi

# Stop existing containers gracefully
echo "🛑 Stopping existing PRD containers..."
docker-compose -f $COMPOSE_FILE down --timeout 30 || true

# Build the image with version
echo "🔨 Building Docker image for PRD (version: $VERSION)..."
BUILD_DATE=$(date -u +'%Y-%m-%dT%H:%M:%SZ')
VCS_REF=$(git rev-parse --short HEAD 2>/dev/null || echo "unknown")

docker-compose -f $COMPOSE_FILE build \
    --build-arg ENVIRONMENT=$ENVIRONMENT \
    --build-arg BUILD_DATE="$BUILD_DATE" \
    --build-arg VCS_REF="$VCS_REF" \
    $NO_CACHE

# Tag the image with version
VERSION_TAG="ai-liveness:$VERSION"
LATEST_TAG="ai-liveness:prd-latest"
echo "🏷️  Tagging image as $VERSION_TAG..."
docker tag $IMAGE_NAME $VERSION_TAG || true
docker tag $IMAGE_NAME $LATEST_TAG || true

# Start the services
echo "🚀 Starting PRD services..."
docker-compose -f $COMPOSE_FILE up -d

# Wait for health check
echo "⏳ Waiting for services to be healthy..."
sleep 15

# Check container status
MAX_RETRIES=10
RETRY_COUNT=0
while [ $RETRY_COUNT -lt $MAX_RETRIES ]; do
    if docker ps | grep -q $CONTAINER_NAME; then
        HEALTH_STATUS=$(docker inspect --format='{{.State.Health.Status}}' $CONTAINER_NAME 2>/dev/null || echo "unknown")
        if [ "$HEALTH_STATUS" == "healthy" ] || [ "$HEALTH_STATUS" == "starting" ]; then
            echo "✅ PRD deployment successful!"
            break
        fi
    fi
    RETRY_COUNT=$((RETRY_COUNT + 1))
    echo "   Waiting for health check... ($RETRY_COUNT/$MAX_RETRIES)"
    sleep 5
done

if [ $RETRY_COUNT -eq $MAX_RETRIES ]; then
    echo "❌ Error: Container health check failed. Rolling back..."
    if [ -n "$BACKUP_TAG" ]; then
        echo "🔄 Attempting rollback to backup..."
        docker-compose -f $COMPOSE_FILE down
        docker tag $BACKUP_TAG $IMAGE_NAME
        docker-compose -f $COMPOSE_FILE up -d
    fi
    echo "❌ Check logs with: docker-compose -f $COMPOSE_FILE logs"
    exit 1
fi

echo ""
echo "📊 Container Status:"
docker ps | grep ai-liveness
echo ""
echo "📝 Logs:"
echo "   View logs with: docker-compose -f $COMPOSE_FILE logs -f"
echo ""
# Get BASE_URL from .env.prd or use default
if [ -f .env.prd ]; then
    BASE_URL=$(grep "^BASE_URL=" .env.prd | cut -d '=' -f2 | tr -d '"' | tr -d "'" || echo "ekyc-platform")
else
    BASE_URL="ekyc-platform"
fi
echo "🌐 Services:"
echo "   Application: http://${BASE_URL}"
echo "   Nginx: http://localhost:80"
echo ""
echo "📦 Image Tags:"
echo "   Version: $VERSION_TAG"
echo "   Latest: $LATEST_TAG"
if [ -n "$BACKUP_TAG" ]; then
    echo "   Backup: $BACKUP_TAG"
fi
echo "=========================================="
echo "PRD Deployment Complete! (Version: $VERSION)"
echo "=========================================="

