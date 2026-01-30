# Use Ubuntu base image for better package support
FROM ubuntu:20.04

# Avoid interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive

# Install Python 3.9 and pip
RUN apt-get update && apt-get install -y \
    python3.9 \
    python3.9-dev \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgcc-s1 \
    wget \
    curl \
    build-essential \
    cmake \
    pkg-config \
    libjpeg-dev \
    libtiff5-dev \
    libpng-dev \
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev \
    libv4l-dev \
    libxvidcore-dev \
    libx264-dev \
    libgtk-3-dev \
    libatlas-base-dev \
    gfortran \
    && rm -rf /var/lib/apt/lists/*

# Build arguments for environment configuration
ARG ENVIRONMENT=dev
ARG BUILD_DATE
ARG VCS_REF

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies with increased timeout and retries
# Split installation to handle large packages better
RUN python3.9 -m pip install --no-cache-dir --upgrade pip && \
    python3.9 -m pip install --no-cache-dir \
    --timeout=300 \
    --retries=10 \
    --default-timeout=300 \
    torch>=1.9.0 \
    torchvision>=0.10.0 && \
    python3.9 -m pip install --no-cache-dir \
    --timeout=300 \
    --retries=10 \
    --default-timeout=300 \
    opencv-python>=4.5.0 \
    Pillow>=8.0.0 \
    numpy>=1.21.0 \
    scipy>=1.7.0 && \
    python3.9 -m pip install --no-cache-dir \
    --timeout=300 \
    --retries=10 \
    --default-timeout=300 \
    mediapipe>=0.8.0 && \
    python3.9 -m pip install --no-cache-dir \
    --timeout=300 \
    --retries=10 \
    --default-timeout=300 \
    torchfile>=0.1.0 \
    fastapi>=0.68.0 \
    uvicorn>=0.15.0 \
    websockets>=10.0 && \
    python3.9 -m pip install --no-cache-dir \
    --timeout=300 \
    --retries=10 \
    --default-timeout=300 \
    dlib>=19.0.0

# Copy application code
COPY . .



# Expose port
EXPOSE 8088

# Set environment variables
# Set environment variables
ENV PYTHONPATH=/app/src
ENV PYTHONUNBUFFERED=1
ENV ENVIRONMENT=${ENVIRONMENT}
ENV BUILD_DATE=${BUILD_DATE}
ENV VCS_REF=${VCS_REF}

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python3 -c "import requests; requests.get('http://localhost:8088/health', timeout=5)" || exit 1

# Run the application
CMD ["python3.9", "-m", "main"]
