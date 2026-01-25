# Initial code to see its functionings, upgrades will be added from next test codes


"""
This script uses OpenCV and MediaPipe Pose to monitor a person's activity level
from a webcam feed and logs their state (Awake-Moving, Awake-Still, Sleeping/Not visible)
to a CSV file.
"""

import time
import csv
import numpy as np
import cv2
import mediapipe as mp

# --- MediaPipe Pose Setup ---
# Initialize MediaPipe Pose model for body landmark detection.
# min_detection_confidence: Minimum confidence value (0.0-1.0) for a pose detection to be considered successful.
# min_tracking_confidence: Minimum confidence value (0.0-1.0) for the pose landmarks to be considered tracked successfully.
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Drawing utilities (optional, for visualizing landmarks on the frame).
mp_drawing = mp.solutions.drawing_utils

# --- CSV Logging Setup ---
# Define the CSV file name for logging patient activity.
CSV_FILE = "patient_activity_log.csv"

# Open the CSV file in write mode ('w') to create it and write the header.
# newline='': Prevents extra blank rows from being written.
# encoding='utf-8': Explicitly specifies UTF-8 encoding for better compatibility.
with open(CSV_FILE, mode="w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    # Write the header row for the CSV file.
    writer.writerow(["Timestamp", "State"])

# --- Helper Function to Calculate Motion ---
def calculate_motion(prev_landmarks, curr_landmarks):
    """
    Calculates the average motion level between two sets of pose landmarks.

    Args:
        prev_landmarks (list): A list of (x, y, z) tuples for landmarks from the previous frame.
        curr_landmarks (list): A list of (x, y, z) tuples for landmarks from the current frame.

    Returns:
        float: The average Euclidean distance difference between corresponding landmarks,
               indicating the level of motion. Returns 0 if either landmark set is None.
    """
    if prev_landmarks is None or curr_landmarks is None:
        return 0
    # Calculate the Euclidean distance between corresponding landmarks in consecutive frames.
    diffs = np.linalg.norm(np.array(curr_landmarks) - np.array(prev_landmarks), axis=1)
    # Return the mean of these differences as the motion level.
    return np.mean(diffs)

# --- Main Program Logic ---
# Open the default webcam (usually index 0).
cap = cv2.VideoCapture(0)

# Initialize variables for motion detection and logging.
prev_landmarks = None  # Stores landmarks from the previous frame.
last_state = None      # Stores the last classified state.
last_logged_time = time.time()  # Stores the timestamp of the last logged event.

# Loop to continuously read frames from the webcam.
while cap.isOpened():
    ret, frame = cap.read() # Read a frame from the webcam.
    if not ret:
        # If frame is not read successfully, break the loop.
        print("Failed to grab frame, exiting...")
        break

    # Convert the BGR (Blue, Green, Red) frame to RGB (Red, Green, Blue) for MediaPipe processing.
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # Process the RGB frame to detect pose landmarks.
    result = pose.process(rgb_frame)

    curr_landmarks = None # Initialize current landmarks for the frame.
    if result.pose_landmarks:
        # Extract the (x, y, z) coordinates of each detected pose landmark.
        curr_landmarks = [(lm.x, lm.y, lm.z) for lm in result.pose_landmarks.landmark]

        # Draw the detected landmarks and connections on the original frame for visualization.
        mp_drawing.draw_landmarks(frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    # Detect body motion by calling the helper function.
    # If no current landmarks are detected, motion_level is 0.
    motion_level = calculate_motion(prev_landmarks, curr_landmarks) if curr_landmarks else 0

    # Classify the person's state based on landmark detection and motion level.
    if curr_landmarks is None:
        state = "Sleeping/Not visible"  # No body detected in the frame.
    elif motion_level < 0.002: # This threshold can be fine-tuned based on observation.
        state = "Awake-Still"      # Body detected, but very little movement.
    else:
        state = "Awake-Moving"      # Body detected, and significant movement.

    # Display the current state on the video frame.
    cv2.putText(frame, f"State: {state}", (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Log the state to the CSV file every 5 seconds or if the state changes.
    current_time = time.time()
    if state != last_state or (current_time - last_logged_time) > 2:
        # Open the CSV file in append mode ('a') to add new rows.
        with open(CSV_FILE, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            # Write the current timestamp and classified state.
            writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), state])
        last_state = state # Update the last logged state.
        last_logged_time = current_time # Update the last logged time.

    # Show the video feed with landmarks and state.
    cv2.imshow("Patient Monitoring", frame)

    # Update prev_landmarks for the next iteration.
    prev_landmarks = curr_landmarks

    # Check for 'ESC' key press (ASCII 27) to quit the application.
    if cv2.waitKey(1) & 0xFF == 27:
        break

# --- Cleanup ---
# Release the webcam resource.
cap.release()
# Close all OpenCV windows.
cv2.destroyAllWindows()
