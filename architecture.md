# AI Liveness System Architecture

## 1. System Overview
The **AI Liveness** system is a real-time facial analysis service designed to detect liveness and head pose from video frames. It exposes a WebSocket interface that accepts image frames (Base64 encoded) and returns analysis metrics including head orientation (yaw, pitch, roll), blink detection (EAR), and smile detection (MAR).

## 2. Technology Stack

### Core Frameworks & Languages
- **Language**: Python 3.x
- **Web Framework**: [FastAPI](https://fastapi.tiangolo.com/) (High-performance async framwork)
- **Server**: Uvicorn (ASGI server)
- **Communication Protocol**: WebSocket (Real-time data streaming)

### Computer Vision & Machine Learning
- **Face Detection**: [MediaPipe](https://google.github.io/mediapipe/) (Fast, lightweight face detection)
- **Head Pose Estimation**: **Hopenet** (ResNet-based PyTorch model)
- **Facial Landmarks & Expressions**: [Dlib](http://dlib.net/) (68-point landmark detector)
- **Image Processing**: OpenCV (`opencv-python`), PIL (`Pillow`)
- **Deep Learning Runtime**: PyTorch (`torch`, `torchvision`)

### Infrastructure & Deployment
- **Containerization**: Docker
- **Orchestration**: Docker Compose
- **Reverse Proxy**: Nginx (Optional component in compose)

## 3. System Architecture Diagram

```mermaid
graph TD
    Client[Client Application]
    LB[Nginx (Reverse Proxy)]
    Server[AI Liveness Service (FastAPI)]
    
    subgraph "Inference Pipeline (ThreadPoolExecutor)"
        Pre[Preprocessing]
        FaceDet[MediaPipe Face Detection]
        Pose[Hopenet Head Pose]
        Dlib[Dlib Expression Detector]
    end
    
    Client -- "WebSocket (JSON {image: b64})" --> LB
    LB -- Proxy --> Server
    Server -- "Async Dispatch" --> Pre
    Pre --> FaceDet
    FaceDet -- "Face BBox" --> Pose
    FaceDet -- "Face BBox" --> Dlib
    Pose -- "Yaw, Pitch, Roll" --> Agg[Result Aggregator]
    Dlib -- "EAR, MAR, Blink" --> Agg
    Agg -- "JSON Result" --> Server
    Server -- "WebSocket Response" --> Client
```

## 4. Component Details

### 4.1. WebSocket Interface (`/ws`)
- **Endpoint**: `ws://<host>:<port>/ws`
- **Input Format**: JSON object containing Base64 image.
  ```json
  {
      "image": "data:image/jpeg;base64,/9j/4AAQSw..."
  }
  ```
- **Output Format**: JSON object with inference results.
  ```json
  {
      "found": true,
      "box": [x1, y1, x2, y2],
      "yaw": 10.5,
      "pitch": -5.2,
      "roll": 2.1,
      "is_blinking": false,
      "is_smiling": true,
      "ear": 0.35,
      "mar": 0.45,
      "quality": 0.85
  }
  ```

### 4.2. Inference Pipeline
The inference logic runs in a `ThreadPoolExecutor` to avoid blocking the main asyncio event loop.

1.  **Face Detection (MediaPipe)**:
    -   Detects faces in the frame.
    -   Selects the largest face based on area.
    -   Returns bounding box coordinates.

2.  **Head Pose Estimation (Hopenet)**:
    -   **Model**: Hopenet (ResNet-based with Softmax regression).
    -   **Input**: Crop of the detected face, resized to 224x224 and normalized.
    -   **Output**: 66-bin classification converted to continuous angles (Yaw, Pitch, Roll).

3.  **Expression Detection (Dlib)**:
    -   **Model**: shape_predictor_68_face_landmarks.dat.
    -   **Metrics**:
        -   **EAR (Eye Aspect Ratio)**: Used to detect blinking. Uses adaptive thresholding based on running baseline.
        -   **MAR (Mouth Aspect Ratio)**: Used to detect smiling.
    -   **Quality**: Sample face quality score based on size and position.

### 4.3. Concurrency Strategy
-   **AsyncIO**: Handles WebSocket connections and network I/O efficiently.
-   **Threading**: CPU-bound inference tasks (PyTorch/OpenCV operations) are offloaded to a thread pool (default 4 workers) to ensure the WebSocket server remains responsive to pings and new connections.

## 5. Deployment

### Docker Configuration
-   **Base Image**: Python 3.8/3.9 (implied).
-   **Environment Variables**:
    -   `BASE_URL`: Service URL.
    -   `SERVER_PORT`: app port (default 8088).
    -   `MIN_FACE_SIZE`: Minimum face size to process.
    -   `PYTHONPATH`: Set to `/app`.

### Volumes
-   `./models`: Maps local model files into the container.
-   `./output`: Maps output directory for logs or debug images.

### Health Check
-   Endpoint: `GET /health`
-   Returns service status and computation device (CPU/CUDA).

## 6. Directory Structure
```
ai-liveness/
├── server/
│   ├── app.py                # Main FastAPI application & WebSocket entry point
│   └── code/
│       ├── dlib_expressions.py   # Dlib-based logic for EAR/MAR
│       ├── hopenet.py            # PyTorch model definition
│       └── ...
├── models/                   # ML Model weights (Hopenet .pkl, Dlib .dat)
├── Dockerfile                # Container definition
├── docker-compose.yaml       # Service orchestration
└── requirements.txt          # Python dependencies
```
