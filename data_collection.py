import cv2
import mediapipe as mp
import numpy as np
import os

# Create dataset folder
if not os.path.exists("dataset"):
    os.makedirs("dataset")

# ======= GET MULTIPLE LABELS =======
num_labels = int(input("How many signs do you want to collect?: "))
labels = []

for i in range(num_labels):
    name = input(f"Enter name of sign {i+1}: ").upper()
    labels.append(name)

# ======= SETUP CAMERA & MEDIAPIPE =======
cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

print("\nInstructions:")
print("Press 's' to save frame data")
print("Press 'n' to switch to next sign")
print("Press 'q' to quit\n")

current_label_index = 0
data = []

while current_label_index < len(labels):

    label = labels[current_label_index]
    print(f"\nCollecting data for: {label}")

    samples_to_collect = int(input(f"How many samples for {label}? : "))
    collected = 0
    data = []

    while collected < samples_to_collect:
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        landmarks = None

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                landmarks = []
                for lm in hand_landmarks.landmark:
                    landmarks.append(lm.x)
                    landmarks.append(lm.y)

        cv2.putText(frame, f"Sign: {label}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.putText(frame, f"Collected: {collected}/{samples_to_collect}",
                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0, 255, 255), 2)

        cv2.imshow("Collect Data", frame)
        key = cv2.waitKey(1)

        if key == ord('s') and landmarks is not None:
            data.append(landmarks)
            collected += 1
            print(f"Saved sample {collected}")

        elif key == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            exit()

    # Save data for this label
    np.save(f"dataset/{label}.npy", np.array(data))
    print(f"{label} data saved successfully!")

    current_label_index += 1

cap.release()
cv2.destroyAllWindows()
print("\nAll data collection completed successfully!")