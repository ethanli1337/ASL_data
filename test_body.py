import mediapipe as mp
import cv2 
import numpy as np
from pathlib import Path
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

project_dir = Path(__file__).resolve().parent
video_dir = project_dir / "raw_data" / "ASL_Citizen" / "videos"
model_path = project_dir / "models" / "pose_landmarker_lite.task"
mp_data_dir = project_dir / "mp_data"
mp_data_dir.mkdir(parents=True, exist_ok=True)
options = vision.PoseLandmarkerOptions(
    base_options = BaseOptions(
        model_asset_path = str(model_path)
    ),
    running_mode = vision.RunningMode.VIDEO,
    num_poses = 1,
    min_pose_detection_confidence = 0.5,
    min_pose_presence_confidence = 0.5,
    min_tracking_confidence = 0.5
)

pose = vision.PoseLandmarker.create_from_options(options)

video_path = sorted(video_dir.rglob("*.mp4"))[0]

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    print("Error: Cannot open video")
    exit()

frame_count = 0
fps = cap.get(cv2.CAP_PROP_FPS)
all_pose_features = []
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break 
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format = mp.ImageFormat.SRGB,
        data = rgb_frame
    )

    timestamp_ms = int(frame_count * 1000 / fps)

    results = pose.detect_for_video(
        mp_image,
        timestamp_ms
    )

    if results.pose_landmarks:
        landmarks = results.pose_landmarks[0]
        pose_features = []
        for landmark in landmarks:
            pose_features.extend([
                landmark.x,
                landmark.y,
                landmark.z,
                landmark.visibility
            ])
        pose_features = np.array(pose_features)
        all_pose_features.append(pose_features)

        print(f"Frame {frame_count}: Pose features shape: {pose_features.shape}")

    else:
        print(f"Frame {frame_count}: No body detected")

    frame_count += 1

all_pose_features = np.array(all_pose_features)
print("Final video features shape:", all_pose_features.shape)
np.save(
    mp_data_dir / "pose_features.npy",
    all_pose_features
)
cap.release()
pose.close()
