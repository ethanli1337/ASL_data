from pathlib import Path 
import cv2 

project_dir = Path(__file__).resolve().parent 
video_dir = project_dir/"raw_data"/"ASL_Citizen"/"videos"
video_path = sorted(video_dir.rglob("*.mp4"))[0]

cap = cv2.VideoCapture(str(video_path))

ret, frame = cap.read()
if not ret:
    print("Could not read frame")
    cap.release()
    raise SystemExit 

rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
print("Original frame shape", frame.shape)
print("RGB frame shape:", rgb_frame.shape)

print("Original pixel:", frame[100,100])
print("RGB pixel:", rgb_frame[100,100])

cap.release()

