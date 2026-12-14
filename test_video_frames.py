from pathlib import Path 
import cv2 

project_dir = Path(__file__).resolve().parent 

video_dir = project_dir / "raw_data" / "ASL_Citizen" / "videos"

videos = sorted(video_dir.rglob("*.mp4"))
video_path = videos[0]

print("Opening video:", video_path.name)
cap = cv2.VideoCapture(str(video_path))
if not cap.isOpened():
    print("Error: Could not open video!")
    raise SystemExit

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("FPS:", fps)
print("Total frames:", total_frames)
print("Width:", width)
print("Height:", height)

for frame_number in range(5):
    ret, frame = cap.read() 
    if not ret:
        print("No more frames!")
        break 

    print("Frame:", frame_number + 1)
    print("Shape:", frame.shape)

cap.release()
print("Finished!")
