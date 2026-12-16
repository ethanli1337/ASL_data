import mediapipe as mp
import cv2 
import numpy as np
from pathlib import Path

from mediapipe.tasks.python import vision 
from mediapipe.tasks.python.core.base_options import BaseOptions 

project_dir = Path(__file__).resolve().parent 

video_dir = project_dir / "raw_data" / "ASL_Citizen" / "videos"
model_path = project_dir / "models" / "face_landmarker.task"
mp_data_dir = project_dir / "mp_data"
mp_data_dir.mkdir(parents=True, exist_ok=True)

options = vision.FaceLandmarkerOptions(
    base_options = BaseOptions(
        model_asset_path = str(model_path)       
    ),
    running_mode = vision.RunningMode.VIDEO,
    num_faces = 1,
    min_face_detection_confidence = 0.5,
    min_face_presence_confidence = 0.5, 
    min_tracking_confidence = 0.5,
    output_face_blendshapes = False,
    output_facial_transformation_matrixes = False
)

face = vision.FaceLandmarker.create_from_options(options)

video_path = sorted(video_dir.rglob("*.mp4"))[0]

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    print("Error: Cannot open video")
    face.close()
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = 0
all_face_features = []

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

    results = face.detect_for_video(
        mp_image,
        timestamp_ms
    )

    if results.face_landmarks:
        landmarks = results.face_landmarks[0]

        face_features = []

        for landmark in landmarks[:468]:

            face_features.extend([
                landmark.x,
                landmark.y,
                landmark.z
            ])

        face_features = np.array(face_features)

        all_face_features.append(face_features)

        print(
            f"Frame {frame_count}: "
            f"Face detected! {len(landmarks)} landmarks"
        )

    else:
        print(f"Frame {frame_count}: No face detected")

    frame_count += 1

all_face_features = np.array(all_face_features)
print("Final video features shape:", all_face_features.shape)
np.save(mp_data_dir / "face_features.npy", all_face_features)

cap.release()
face.close()
