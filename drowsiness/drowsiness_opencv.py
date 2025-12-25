import cv2
import time

# Haar cascades (OpenCV built-in paths)
FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
EYE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

# Drowsiness parameters
EYE_AR_THRESHOLD = 0.18      # lower = eye closed
EYE_CLOSED_FRAMES = 15       # number of consecutive frames
counter = 0


def is_drowsy(frame):
    """
    Returns True if drowsiness detected, else False
    """
    global counter

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]

        eyes = EYE_CASCADE.detectMultiScale(roi_gray, 1.1, 3)

        if len(eyes) == 0:
            counter += 1
        else:
            eye_ratios = []
            for (ex, ey, ew, eh) in eyes[:2]:
                ratio = eh / float(ew)
                eye_ratios.append(ratio)

            avg_ratio = sum(eye_ratios) / len(eye_ratios)

            if avg_ratio < EYE_AR_THRESHOLD:
                counter += 1
            else:
                counter = 0

        if counter >= EYE_CLOSED_FRAMES:
            return True

    return False
