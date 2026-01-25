# This code detects the motion using a bar graph and shows it. We know how to change the still motion parametress. 


"""
This script uses OpenCV and MediaPipe Pose to monitor a person's activity level
from a webcam feed and logs their state (Awake-Moving, Awake-Still, Sleeping/Not visible)
to a CSV file. A motion level bar is displayed on the video feed for tuning the threshold.
"""

import time
import csv
import numpy as np
import cv2
import mediapipe as mp

# --- MediaPipe Pose Setup ---
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Drawing utilities (optional, for visualizing landmarks on the frame).
mp_drawing = mp.solutions.drawing_utils

# --- CSV Logging Setup ---
CSV_FILE = "patient_activity_log.csv"
with open(CSV_FILE, mode="w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Timestamp", "State"])

# --- Helper Function to Calculate Motion ---
def calculate_motion(prev_landmarks, curr_landmarks):
    if prev_landmarks is None or curr_landmarks is None:
        return 0
    diffs = np.linalg.norm(np.array(curr_landmarks) - np.array(prev_landmarks), axis=1)
    return np.mean(diffs)

# --- Main Program Logic ---
cap = cv2.VideoCapture(0)

prev_landmarks = None
last_state = None
last_logged_time = time.time()

# Threshold for motion classification
MOTION_THRESHOLD = 0.009

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame, exiting...")
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb_frame)

    curr_landmarks = None
    if result.pose_landmarks:
        curr_landmarks = [(lm.x, lm.y, lm.z) for lm in result.pose_landmarks.landmark]
        mp_drawing.draw_landmarks(frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    motion_level = calculate_motion(prev_landmarks, curr_landmarks) if curr_landmarks else 0

    # Classify state
    if curr_landmarks is None:
        state = "Sleeping/Not visible"
    elif motion_level < MOTION_THRESHOLD:
        state = "Awake-Still"
    else:
        state = "Awake-Moving"

    # Display state
    cv2.putText(frame, f"State: {state}", (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # --- Motion Bar Visualization ---
    cv2.putText(frame, f"Motion: {motion_level:.5f}", (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    bar_length = int(min(motion_level * 10000, 400))  # scale motion to pixels
    bar_x, bar_y = 30, 120

    # Background bar
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + 400, bar_y + 20), (50, 50, 50), -1)
    # Motion level bar
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_length, bar_y + 20), (255, 0, 0), -1)
    # Threshold marker
    threshold_px = int(MOTION_THRESHOLD * 10000)
    cv2.line(frame, (bar_x + threshold_px, bar_y),
             (bar_x + threshold_px, bar_y + 20), (0, 0, 255), 2)

    # Log state every 2 seconds or on change
    current_time = time.time()
    if state != last_state or (current_time - last_logged_time) > 2:
        with open(CSV_FILE, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), state])
        last_state = state
        last_logged_time = current_time

    # Show frame
    cv2.imshow("Patient Monitoring", frame)
    prev_landmarks = curr_landmarks

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
