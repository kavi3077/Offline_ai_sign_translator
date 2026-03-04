import cv2
import mediapipe as mp
import numpy as np
import joblib
from speak import speak
import time  # needed for timing

# Load your trained model
model = joblib.load("model/sign_model.pkl")

cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

last_prediction = ""
gesture_start_time = 0
hold_duration = 2  # seconds to hold before speaking

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    prediction = ""

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.append(lm.x)
                landmarks.append(lm.y)

            prediction = model.predict([landmarks])[0]

    # Display prediction
    if prediction != "":
        cv2.putText(frame, prediction, (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)

    # 🔥 Speak only if gesture held for hold_duration seconds
    if prediction != "":
        if prediction == last_prediction:
            # gesture is continuing
            if gesture_start_time == 0:
                gesture_start_time = time.time()  # start timer
            elif time.time() - gesture_start_time >= hold_duration:
                print("Speaking:", prediction)
                speak(prediction)
                gesture_start_time = 0  # reset timer so it doesn't repeat immediately
        else:
            # new gesture detected, reset timer
            last_prediction = prediction
            gesture_start_time = time.time()
    else:
        # no hand detected, reset everything
        last_prediction = ""
        gesture_start_time = 0

    cv2.imshow("Sign Translator", frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()