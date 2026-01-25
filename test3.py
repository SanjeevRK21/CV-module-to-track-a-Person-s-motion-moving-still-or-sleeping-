import cv2
import mediapipe as mp
import time
import csv
import numpy as np

# --- Mediapipe Modules ---
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,  # gives iris landmarks too
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

mp_drawing = mp.solutions.drawing_utils

# CSV Logging Setup
csv_file = "patient_activity_log.csv"
with open(csv_file, mode="w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Timestamp", "Pose Detected", "Eye Status"])  # Added Eye status

# Eye landmark indices (from FaceMesh)
LEFT_EYE = [33, 160, 158, 133, 153, 144]   # upper/lower + corners
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Function to calculate EAR (Eye Aspect Ratio)
def eye_aspect_ratio(landmarks, eye_indices, image_w, image_h):
    pts = [(int(landmarks[i].x * image_w), int(landmarks[i].y * image_h)) for i in eye_indices]
    # vertical distances
    v1 = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
    v2 = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
    # horizontal distance
    h = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))
    ear = (v1 + v2) / (2.0 * h)
    return ear

# Thresholds
EAR_THRESHOLD = 0.23  # adjust: lower = stricter blink detection
CLOSED_FRAMES = 15    # consecutive frames = eyes closed

closed_counter = 0
eye_status = "Open"

# --- Video Capture ---
cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Pose estimation
    pose_results = pose.process(rgb)

    # Face mesh
    face_results = face_mesh.process(rgb)

    # Pose detection status
    pose_detected = "Yes" if pose_results.pose_landmarks else "No"

    # Eye detection
    if face_results.multi_face_landmarks:
        landmarks = face_results.multi_face_landmarks[0].landmark

        # Calculate EAR for both eyes
        left_EAR = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
        right_EAR = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
        avg_EAR = (left_EAR + right_EAR) / 2.0

        # Blink / Closed eye detection
        if avg_EAR < EAR_THRESHOLD:
            closed_counter += 1
            if closed_counter >= CLOSED_FRAMES:
                eye_status = "Closed"
        else:
            closed_counter = 0
            eye_status = "Open"

        # Draw eye status
        cv2.putText(frame, f"Eye: {eye_status}", (30, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0) if eye_status == "Open" else (0, 0, 255), 2)

    # Draw pose landmarks
    if pose_results.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            pose_results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2),
        )

    # Log to CSV
    with open(csv_file, mode="a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), pose_detected, eye_status])

    cv2.imshow("Patient Monitoring", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
