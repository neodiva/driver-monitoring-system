import cv2
from fer.emotion_utils import predict_emotion
from drowsiness.drowsiness_opencv import is_drowsy

# Face detector (shared)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)
frame_count = 0
emotion = "Neutral" 

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face_gray = gray[y:y+h, x:x+w]

        # 🔁 Run FER every 3 frames (optimization)
        if frame_count % 3 == 0:
            emotion = predict_emotion(face_gray)

        drowsy = is_drowsy(frame)

        # Draw UI
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, emotion, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)

        if drowsy:
            cv2.putText(frame, "DROWSY!", (x, y+h+30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)

    frame_count += 1
    cv2.imshow("Driver Monitoring System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
