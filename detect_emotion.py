import cv2
import numpy as np
import time
from collections import Counter
from tensorflow.keras.models import load_model
from recommend_song import recommend_song

# Load model
emotion_model = load_model("emotion_model.h5")

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

emotions = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

cap = cv2.VideoCapture(0)

emotion_buffer = []
start_time = time.time()

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x,y,w,h) in faces:
        roi = gray[y:y+h, x:x+w]
        roi = cv2.resize(roi, (48,48))
        roi = roi / 255.0
        roi = np.reshape(roi, (1,48,48,1))

        prediction = emotion_model.predict(roi, verbose=0)
        confidence = np.max(prediction)

        if confidence > 0.6:
            emotion = emotions[np.argmax(prediction)]
            emotion_buffer.append(emotion)
        else:
            emotion = "Neutral"

        cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),2)
        cv2.putText(frame, emotion, (x,y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255,0,0), 2)

    # Vote emotion every 3 seconds
    if time.time() - start_time >= 3 and len(emotion_buffer) > 0:
        final_emotion = Counter(emotion_buffer).most_common(1)[0][0]
        song = recommend_song(final_emotion)

        print("🎭 Final Emotion:", final_emotion)
        print("🎧 Suggested Song:", song)
        print("-"*40)

        emotion_buffer = []
        start_time = time.time()

    cv2.imshow("Emotion Based Music Recommender", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
