#This code tracks eyes too is its closed or not


"""
This script uses OpenCV, MediaPipe Pose, and FaceMesh to monitor a person's
activity level and eye openness from a webcam feed. It logs their state
(Awake-Moving, Awake-Still, Sleeping/Not visible) to a CSV file.
A motion level bar and eye openness indicator are displayed on the video feed.
"""

import time
import csv
import numpy as np
import cv2
import mediapipe as mp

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
    """
    EAR = vertical distance / horizontal distance
    landmarks: list of face landmarks
    eye_indices: indices for one eye
    w, h: frame width and height
    """
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in eye_indices]
    # vertical distance: average of two pairs
    vert1 = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
    vert2 = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
    vertical = (vert1 + vert2) / 2.0
    # horizontal distance
    horizontal = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))
    return vertical / horizontal if horizontal > 0 else 0

# Eye landmark indices from MediaPipe FaceMesh (left and right)
LEFT_EYE = [33, 159, 158, 133, 153, 145]   # [left-corner, upper1, upper2, right-corner, lower1, lower2]
RIGHT_EYE = [362, 386, 385, 263, 374, 373] # [right-corner, upper1, upper2, left-corner, lower1, lower2]

# --- Main Program Logic ---
cap = cv2.VideoCapture(0)

prev_landmarks = None
last_state = None
last_logged_time = time.time()

# Thresholds
MOTION_THRESHOLD = 0.02
EAR_THRESHOLD = 0.2   # if below this, eyes considered closed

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

    # Classify overall state
    if curr_landmarks is None:
        state = "Sleeping/Not visible"
    elif not eyes_open:
        state = "Sleeping (Eyes Closed)"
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
