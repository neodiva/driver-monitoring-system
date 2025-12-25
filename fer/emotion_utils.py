import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load model ONCE
MODEL_PATH = "fer/emotion_model.h5"
emotion_model = load_model(MODEL_PATH, compile=False)

emotion_labels = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

def predict_emotion(face_gray):
    # Resize to MODEL EXPECTED SIZE (64x64)
    face_gray = cv2.resize(face_gray, (64, 64))

    # Normalize
    face_gray = face_gray.astype("float32") / 255.0
    face_gray = face_gray - 0.5
    face_gray = face_gray * 2.0

    # Shape: (1, 64, 64, 1)
    face_gray = np.expand_dims(face_gray, axis=0)
    face_gray = np.expand_dims(face_gray, axis=-1)

    preds = emotion_model.predict(face_gray, verbose=0)
    return emotion_labels[np.argmax(preds)]
