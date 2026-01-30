import os


class Settings:
    BASE_URL = os.getenv("BASE_URL", "localhost:8088")
    SERVER_PORT = int(os.getenv("SERVER_PORT", "8088"))
    MIN_FACE_SIZE = int(os.getenv("MIN_FACE_SIZE", "30"))

    # Determining the project root directory
    # Assuming this file is at src/ai_liveness/config.py
    # We want to go up 3 levels: src/ai_liveness/ -> src/ -> root/
    ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Models are expected to be in the 'models' directory at the project root
    MODEL_DIR = os.path.join(ROOT_DIR, "models")

    HOPENET_SNAPSHOT = os.path.join(MODEL_DIR, "hopenet_robust_alpha1.pkl")
    DLIB_PREDICTOR_PATH = os.path.join(
        MODEL_DIR, "shape_predictor_68_face_landmarks.dat"
    )


settings = Settings()
