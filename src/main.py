import os
import asyncio
import base64
import json
import signal
import sys
from contextlib import asynccontextmanager
from typing import Any, Dict

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import torch
import torch.nn.functional as F
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
import torchvision
import math
import mediapipe as mp

from models import hopenet
from services.expression_detector import DlibFacialExpressionDetector
from config import settings

SNAPSHOT = settings.HOPENET_SNAPSHOT
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MIN_FACE_SIZE = settings.MIN_FACE_SIZE
BASE_URL = settings.BASE_URL
SERVER_PORT = settings.SERVER_PORT

mp_face_detection = mp.solutions.face_detection
face_detection = None
executor = None
model = None
expression_detector = None
idx_tensor = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global executor, model, expression_detector, idx_tensor, face_detection

    print("🚀 Starting Deep Head Server...")

    face_detection = mp_face_detection.FaceDetection(
        model_selection=0, min_detection_confidence=0.3
    )

    executor = ThreadPoolExecutor(max_workers=4)
    print("✅ ThreadPoolExecutor initialized")

    print(f"📦 Loading Hopenet model on device: {DEVICE}")
    model = hopenet.Hopenet(torchvision.models.resnet.Bottleneck, [3, 4, 6, 3], 66)
    state = torch.load(SNAPSHOT, map_location=DEVICE)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()
    print("✅ Hopenet model loaded")

    print("📦 Initializing dlib facial expression detector...")
    expression_detector = DlibFacialExpressionDetector(settings.DLIB_PREDICTOR_PATH)
    print("✅ dlib facial expression detector initialized")

    idx_tensor = torch.FloatTensor([i for i in range(66)]).to(DEVICE)

    print("✅ Server ready!")
    print(f"🌐 WebSocket endpoint: ws://{BASE_URL}/ws")
    print(f"🏥 Health check: http://{BASE_URL}/health")

    yield

    print("\n🛑 Shutting down server...")

    if face_detection is not None:
        face_detection.close()
        print("✅ MediaPipe resources closed")

    if executor is not None:
        executor.shutdown(wait=True)
        print("✅ ThreadPoolExecutor shutdown")

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
        print("✅ CUDA cache cleared")

    print("✅ Server shutdown complete")


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

import torchvision.transforms as transforms

transformations = transforms.Compose(
    [
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def decode_base64_image(b64str: str) -> np.ndarray:
    header_removed = b64str.split(",", 1)[-1]
    img_bytes = base64.b64decode(header_removed)
    arr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def preprocess_face(bgr_face: np.ndarray):
    rgb = cv2.cvtColor(bgr_face, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    tensor = transformations(pil)
    tensor = tensor.unsqueeze(0).to(DEVICE)
    return tensor


def calculate_improved_head_pose(landmarks):
    try:
        if landmarks is None or len(landmarks) < 68:
            return 0.0, 0.0, 0.0

        nose_tip = landmarks[30]
        nose_bridge = landmarks[27]
        nose_left = landmarks[31]
        nose_right = landmarks[35]

        left_eye_center = (
            (landmarks[36][0] + landmarks[39][0]) / 2,
            (landmarks[36][1] + landmarks[39][1]) / 2,
        )
        right_eye_center = (
            (landmarks[42][0] + landmarks[45][0]) / 2,
            (landmarks[42][1] + landmarks[45][1]) / 2,
        )

        chin = landmarks[8]
        jaw_left = landmarks[4]
        jaw_right = landmarks[12]

        eye_center = (
            (left_eye_center[0] + right_eye_center[0]) / 2,
            (left_eye_center[1] + right_eye_center[1]) / 2,
        )
        nose_to_eye_center = nose_tip[0] - eye_center[0]
        eye_distance = abs(right_eye_center[0] - left_eye_center[0])

        if eye_distance > 0:
            yaw = math.degrees(math.atan2(nose_to_eye_center, eye_distance))
            yaw = yaw * 2.0
            yaw = max(-60, min(60, yaw))
        else:
            yaw = 0.0

        nose_to_chin = nose_tip[1] - chin[1]
        face_height = abs(chin[1] - eye_center[1])

        if face_height > 0:
            pitch = math.degrees(math.atan2(nose_to_chin, face_height))
            pitch = max(-45, min(45, pitch))
        else:
            pitch = 0.0

        eye_vector = (
            right_eye_center[0] - left_eye_center[0],
            right_eye_center[1] - left_eye_center[1],
        )

        if eye_vector[0] != 0:
            roll = math.degrees(math.atan2(eye_vector[1], eye_vector[0]))
            roll = max(-30, min(30, roll))
        else:
            roll = 0.0

        return yaw, pitch, roll

    except Exception as e:
        print(f"Improved head pose calculation error: {e}")
        return 0.0, 0.0, 0.0


def infer_single_frame(frame_bgr: np.ndarray) -> Dict[str, Any]:
    global model, expression_detector, face_detection, idx_tensor

    try:
        if frame_bgr is None or frame_bgr.size == 0:
            return {"found": False, "error": "Empty frame"}

        if model is None or expression_detector is None or face_detection is None:
            return {"found": False, "error": "Server not ready"}

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = face_detection.process(frame_rgb)

        if not results.detections:
            return {"found": False, "error": "No face detected"}

        largest_face = None
        largest_area = 0

        for detection in results.detections:
            bbox = detection.location_data.relative_bounding_box
            h, w, _ = frame_bgr.shape
            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)
            face_w = int(bbox.width * w)
            face_h = int(bbox.height * h)
            area = face_w * face_h

            if (
                area > largest_area
                and face_w >= MIN_FACE_SIZE
                and face_h >= MIN_FACE_SIZE
            ):
                largest_area = area
                largest_face = (x, y, face_w, face_h)

        if largest_face is None:
            return {"found": False, "error": "No suitable face detected"}

        x, y, w, h = largest_face
        pad_w = int(0.5 * w)
        pad_h = int(0.5 * h)
        x1 = max(0, x - pad_w // 2)
        y1 = max(0, y - pad_h // 2)
        x2 = min(frame_bgr.shape[1], x + w + pad_w // 2)
        y2 = min(frame_bgr.shape[0], y + h + pad_h // 2)
        face = frame_bgr[y1:y2, x1:x2]
        if face.size == 0:
            return {"found": False}

        tensor = preprocess_face(face)
        with torch.no_grad():
            yaw_out, pitch_out, roll_out = model(tensor)

            if yaw_out.size(0) == 0 or pitch_out.size(0) == 0 or roll_out.size(0) == 0:
                return {"found": False, "error": "Empty model output"}

            yaw_sm = F.softmax(yaw_out, dim=1)
            pitch_sm = F.softmax(pitch_out, dim=1)
            roll_sm = F.softmax(roll_out, dim=1)

            yaw_pred = float(torch.sum(yaw_sm[0] * idx_tensor) * 3 - 99)
            pitch_pred = float(torch.sum(pitch_sm[0] * idx_tensor) * 3 - 99)
            roll_pred = float(torch.sum(roll_sm[0] * idx_tensor) * 3 - 99)

        expression_data = expression_detector.process_frame(frame_bgr)

        yaw_final = max(-90, min(90, yaw_pred))
        pitch_final = max(-90, min(90, pitch_pred))
        roll_final = max(-90, min(90, roll_pred))

        result = {
            "found": True,
            "box": [int(x1), int(y1), int(x2), int(y2)],
            "yaw": yaw_final,
            "pitch": pitch_final,
            "roll": roll_final,
        }

        if expression_data.get("face_detected", False):
            result.update(
                {
                    "ear": float(expression_data.get("ear", 0.0)),
                    "total_blinks": int(expression_data.get("total_blinks", 0)),
                    "is_blinking": bool(expression_data.get("is_blinking", False)),
                    "mar": float(expression_data.get("mar", 0.0)),
                    "is_smiling": bool(expression_data.get("is_smiling", False)),
                    "quality": float(expression_data.get("face_quality", 0.0)),
                    "adaptive_ear_threshold": float(
                        expression_data.get("adaptive_ear_threshold", 0.0)
                    ),
                    "adaptive_mar_threshold": float(
                        expression_data.get("adaptive_mar_threshold", 0.0)
                    ),
                }
            )
        else:
            result.update(
                {
                    "ear": 0.0,
                    "total_blinks": 0,
                    "is_blinking": False,
                    "mar": 0.0,
                    "is_smiling": False,
                    "quality": 0.0,
                    "adaptive_ear_threshold": 0.0,
                    "adaptive_mar_threshold": 0.0,
                }
            )

        return result
    except Exception as e:
        print(f"Error in infer_single_frame: {e}")
        return {
            "found": False,
            "error": str(e),
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            "ear": 0.0,
            "total_blinks": 0,
            "is_blinking": False,
            "mar": 0.0,
            "is_smiling": False,
            "quality": 0.0,
            "adaptive_ear_threshold": 0.0,
            "adaptive_mar_threshold": 0.0,
        }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    global executor

    await websocket.accept()
    print("Client connected")
    try:
        while True:
            msg = await websocket.receive_text()
            data = json.loads(msg)
            b64 = data.get("image")
            if b64 is None:
                await websocket.send_text(json.dumps({"error": "no image"}))
                continue
            try:
                frame_bgr = decode_base64_image(b64)
                print(
                    f"Decoded image shape: {frame_bgr.shape if frame_bgr is not None else 'None'}"
                )
            except Exception as ex:
                print(f"Image decode error: {ex}")
                await websocket.send_text(
                    json.dumps({"error": "decode failed", "detail": str(ex)})
                )
                continue

            if executor is None:
                await websocket.send_text(json.dumps({"error": "Server not ready"}))
                continue

            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(executor, infer_single_frame, frame_bgr)

            if "yaw" not in result:
                result["yaw"] = 0.0
            if "pitch" not in result:
                result["pitch"] = 0.0
            if "roll" not in result:
                result["roll"] = 0.0
            if "ear" not in result:
                result["ear"] = 0.0
            if "total_blinks" not in result:
                result["total_blinks"] = 0
            if "is_blinking" not in result:
                result["is_blinking"] = False
            if "mar" not in result:
                result["mar"] = 0.0
            if "is_smiling" not in result:
                result["is_smiling"] = False
            if "quality" not in result:
                result["quality"] = 0.0
            if "adaptive_ear_threshold" not in result:
                result["adaptive_ear_threshold"] = 0.0
            if "adaptive_mar_threshold" not in result:
                result["adaptive_mar_threshold"] = 0.0

            print(f"✅ Improved Result: {result}")
            await websocket.send_text(json.dumps(result))
    except WebSocketDisconnect:
        print("Client disconnected")
    except Exception as e:
        print("WebSocket error:", e)
        try:
            await websocket.close()
        except:
            pass


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "ai-liveness", "device": str(DEVICE)}


def signal_handler(sig, frame):
    """Handle shutdown signals gracefully"""
    print("\n⚠️  Received shutdown signal, closing server...")
    sys.exit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        uvicorn.run(
            "main:app",
            host="0.0.0.0",
            port=SERVER_PORT,
            reload=False,
            log_level="info",
        )
    except KeyboardInterrupt:
        print("\n⚠️  Keyboard interrupt received, shutting down...")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)
