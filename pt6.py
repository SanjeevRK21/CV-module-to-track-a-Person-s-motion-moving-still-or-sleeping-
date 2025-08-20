# perfected code

"""
Patient Monitoring System with:
1. Adaptive motion threshold (calibrated per patient/camera).
2. Sustained eye closure before labeling as "Sleeping".
"""

import time
import csv
import numpy as np
import cv2
import mediapipe as mp
from collections import deque

# --- MediaPipe Pose Setup ---
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# --- MediaPipe Face Mesh Setup (for eyes) ---
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True,
                                  min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)

# Drawing utilities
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

# --- Helper Function to Calculate Eye Aspect Ratio (EAR) ---
def calculate_ear(landmarks, eye_indices, w, h):
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in eye_indices]
    vert1 = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
    vert2 = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
    vertical = (vert1 + vert2) / 2.0
    horizontal = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))
    return vertical / horizontal if horizontal > 0 else 0

# Eye landmark indices
LEFT_EYE = [33, 159, 158, 133, 153, 145]
RIGHT_EYE = [362, 386, 385, 263, 374, 373]

# --- Main Program Logic ---
cap = cv2.VideoCapture(0)

prev_landmarks = None
last_state = None
last_logged_time = time.time()

# Thresholds (defaults; motion threshold will be recalibrated)
MOTION_THRESHOLD = 0.002
EAR_THRESHOLD = 0.2   # below this → eyes closed
SLEEP_DURATION = 10   # seconds of continuous closed eyes = sleeping

# Eye closure tracking
eyes_closed_start = None

# --- Motion smoothing ---
MOTION_WINDOW = 10  # rolling window size (frames)
motion_history = deque(maxlen=MOTION_WINDOW)

# --- Adaptive Motion Calibration ---
CALIBRATION_TIME = 5  # seconds to calibrate baseline noise
calibration_values = []
calibrated = False

# Hysteresis: require N frames of stable classification before switching state
STABILITY_FRAMES = 5
state_buffer = deque(maxlen=STABILITY_FRAMES)

calibration_start = time.time()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame, exiting...")
        break

    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Pose detection
    result_pose = pose.process(rgb_frame)

    curr_landmarks = None
    if result_pose.pose_landmarks:
        curr_landmarks = [(lm.x, lm.y, lm.z) for lm in result_pose.pose_landmarks.landmark]
        mp_drawing.draw_landmarks(frame, result_pose.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    motion_level = calculate_motion(prev_landmarks, curr_landmarks) if curr_landmarks else 0
    motion_history.append(motion_level)
    smoothed_motion = np.mean(motion_history) if motion_history else 0

    # --- Calibration Phase ---
    if not calibrated:
        calibration_values.append(smoothed_motion)
        if time.time() - calibration_start >= CALIBRATION_TIME:
            baseline = np.mean(calibration_values) if calibration_values else 0.01
            MOTION_THRESHOLD = baseline * 1.5  # adaptive multiplier
            calibrated = True
            print(f"[Calibration] Motion threshold set to {MOTION_THRESHOLD:.5f}")

    # Face/eye detection
    result_face = face_mesh.process(rgb_frame)
    ear = None
    eyes_open = True
    if result_face.multi_face_landmarks:
        face_landmarks = result_face.multi_face_landmarks[0].landmark
        left_ear = calculate_ear(face_landmarks, LEFT_EYE, w, h)
        right_ear = calculate_ear(face_landmarks, RIGHT_EYE, w, h)
        ear = (left_ear + right_ear) / 2.0
        eyes_open = ear > EAR_THRESHOLD

        cv2.putText(frame, f"EAR: {ear:.3f}", (30, 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        state_eye = "Eyes Open" if eyes_open else "Eyes Closed"
        cv2.putText(frame, f"{state_eye}", (30, 190),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

    # Determine provisional state
    if not eyes_open:
        if eyes_closed_start is None:
            eyes_closed_start = time.time()
        duration_closed = time.time() - eyes_closed_start
        if duration_closed >= SLEEP_DURATION:
            provisional_state = "Sleeping"
        else:
            provisional_state = "Eyes Closed"
    else:
        eyes_closed_start = None
        if curr_landmarks is None:
            provisional_state = "Not Visible"
        elif smoothed_motion < MOTION_THRESHOLD:
            provisional_state = "Awake-Still"
        else:
            provisional_state = "Awake-Moving"


    # --- Hysteresis: confirm state only after stable frames ---
    state_buffer.append(provisional_state)
    if len(state_buffer) == STABILITY_FRAMES and all(s == state_buffer[0] for s in state_buffer):
        state = state_buffer[0]
    else:
        state = last_state if last_state else provisional_state

    # Display state
    cv2.putText(frame, f"State: {state}", (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # --- Motion Bar Visualization ---
    cv2.putText(frame, f"Motion: {smoothed_motion:.5f}", (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    bar_length = int(min(smoothed_motion * 10000, 400))
    bar_x, bar_y = 30, 120
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + 400, bar_y + 20), (50, 50, 50), -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_length, bar_y + 20), (255, 0, 0), -1)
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
