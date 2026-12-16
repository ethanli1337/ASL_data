from pathlib import Path 
import cv2 
import mediapipe as mp 
import numpy as np

project_dir = Path(__file__).resolve().parent
video_dir = project_dir / "raw_data" / "ASL_Citizen" / "videos"
model_path = project_dir / "models" / "hand_landmarker.task"
mp_data_dir = project_dir / "mp_data"
mp_data_dir.mkdir(parents=True, exist_ok=True)

video_path = sorted(video_dir.rglob("*.mp4"))[0]
print("Video:", video_path.name)

BaseOptions = mp.tasks.BaseOptions 
HandLandmarker = mp.tasks.vision.HandLandmarker 
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions 
RunningMode = mp.tasks.vision.RunningMode 

options = HandLandmarkerOptions(
    base_options = BaseOptions(model_asset_path=str(model_path)),
    running_mode=RunningMode.VIDEO,
    num_hands = 2
)

cap = cv2.VideoCapture(str(video_path))
fps = cap.get(cv2.CAP_PROP_FPS)
frame_index = 0
hand_features=[]
with HandLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break 
        rgb_frame = cv2.cvtColor(
            frame, 
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format = mp.ImageFormat.SRGB,
            data = rgb_frame
        )

        timestamp_ms = int(frame_index * 1000 / fps)

        result = landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

        print(
            f"Frame {frame_index}: "
            f"{len(result.hand_landmarks)} hands detected"

        )

        left_hand = np.zeros(63)
        right_hand = np.zeros(63)

        for hand_landmarks, handedness in zip(
            result.hand_landmarks,
            result.handedness
        ):  
            hand_data = []

            for landmark in hand_landmarks:
                hand_data.extend([
                    landmark.x,
                    landmark.y,
                    landmark.z
                ])

            hand_label = handedness[0].category_name

            if hand_label == "Left":
                left_hand = np.array(hand_data)
            elif hand_label == "Right":
                right_hand = np.array(hand_data)
        frame_features = np.concatenate([left_hand,right_hand])
        hand_features.append(frame_features)
        
        frame_index += 1 

cap.release()
hand_features = np.array(hand_features)
np.save(mp_data_dir / "hand_features.npy", hand_features)
print("Finished hand detection!")
