🩺 Patient Monitoring & Sleep Detection System (Computer Vision–Based)

This project monitors a patient’s physical activity and eye state in real time using a webcam and computer vision. It combines body motion analysis and eye closure detection to classify patient states such as Awake-Moving, Awake-Still, Eyes Closed, and Sleeping.  
The system is designed for hospital rooms, ICU settings, and remote patient monitoring, converting visual behavior into structured, time-stamped patient activity logs.

📌 Problem Statement

In healthcare environments, continuously monitoring a patient’s alertness and activity is critical, but constant manual observation is impractical and error-prone.  
	This project addresses that challenge by:  
•	Automatically tracking patient movement and eye closure  
•	Detecting sustained inactivity or sleep states  
•	Logging patient states with timestamps for later analysis  
•	Adapting to different patients and camera conditions  

🎯 Key Features  

•	📷 Real-time patient monitoring using a webcam  
•	🧍 Body motion detection using MediaPipe Pose  
•	👁️ Eye closure detection using MediaPipe Face Mesh  
•	🎯 Adaptive motion threshold calibrated per patient  
•	⏱️ Sustained eye closure logic for accurate sleep detection  
•	🔄 Temporal smoothing & hysteresis to reduce false state changes  
•	🧾 Automatic CSV logging of patient states  
•	📊 Live visual feedback (motion bar, EAR value, state label)  

🧩 Project Modules Explained

1️⃣ Video Input Module

•	Captures real-time video using OpenCV  
•	Supports standard webcams  
•	cap = cv2.VideoCapture(0)  

2️⃣ Body Motion Detection Module

•	Uses MediaPipe Pose landmarks  
•	Calculates frame-to-frame landmark displacement  
•	Measures average body motion level  
•	Motion values are smoothed using a rolling window  

This helps distinguish:  

•	Awake but still  
•	Awake and moving  

3️⃣ Adaptive Motion Calibration

•	Initial calibration phase (first few seconds)  
•	Learns baseline camera and patient noise  
•	Automatically adjusts motion threshold  
•	Prevents false inactivity detection  

This makes the system patient-independent and environment-aware.  

4️⃣ Eye Closure Detection Module  

•	Uses MediaPipe Face Mesh eye landmarks  
•	Computes Eye Aspect Ratio (EAR)   
•	EAR below threshold indicates closed eyes  

Eye states detected:  

•	Eyes Open  
•	Eyes Closed  

5️⃣ Sleep Detection Logic  

•	Tracks continuous eye closure duration  
•	Labels patient as Sleeping only after sustained closure  
•	Avoids false sleep detection from short blinks    

Eyes closed for ≥ N seconds → Sleeping  

6️⃣ State Classification Module

The system classifies patient state as:  

•	Awake-Moving  
•	Awake-Still  
•	Eyes Closed  
•	Sleeping  
•	Not Visible  

State transitions are stabilized using a hysteresis buffer, ensuring consistency before switching states.  

7️⃣ Visualization Module  

Live overlays displayed on the video feed:  
•	Current patient state  
•	Motion level bar  
•	Motion threshold marker  
•	Eye Aspect Ratio (EAR)  
•	Eye open / closed status  

This helps clinicians or observers understand system decisions in real time.  

8️⃣ Data Logging Module  

•	Logs patient state with timestamp  
•	Writes data to a CSV file  
•	Logs on state change or fixed time interval  

Example CSV entry:  
2026-01-25 14:32:10, Sleeping  

⚙️ Installation & Setup  
🔧 Prerequisites  

• Python 3.8+  
• Webcam  
• pip package manager  

📦 Install Dependencies    
pip install opencv-python mediapipe numpy     

▶️ How to Run  
Connect a webcam  
Run the script:  

•	python patient_monitoring.py  
•	Press ESC to exit  
•	A CSV log file will be created automatically.  

🧾 Output Files  
• patient_activity_log.csv  

Contains:  
•	Timestamp  
•	Detected patient state  

🚀 Future Improvements  

•	Multi-patient detection  
•	Alert system for prolonged inactivity  
•	Integration with hospital dashboards  
•	Export logs to database  
•	ML-based behavior classification  
•	Night-time infrared camera support  

🧠 Learning Outcomes  

•	Real-time computer vision system design  
•	Human motion analysis using pose landmarks  
•	Eye aspect ratio–based eye state detection  
•	Adaptive threshold calibration  
•	Temporal smoothing & hysteresis logic  
•	Building reliable monitoring systems  
