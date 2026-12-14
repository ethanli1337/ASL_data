
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np

# 1. Find project folder
project_dir = Path(__file__).resolve().parent

video_dir = project_dir / "raw_data" / "ASL_Citizen" / "videos"
model_path = project_dir / "models" / "hand_landmarker.task"

video_path = sorted(video_dir.rglob("*.mp4"))[0]

# 2. Configure MediaPipe
options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(model_path)
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2
)

# 3. Open video
cap = cv2.VideoCapture(str(video_path))
fps = cap.get(cv2.CAP_PROP_FPS)

frame_index = 0
# 4. Detect and separate hands
with mp.tasks.vision.HandLandmarker.create_from_options(
    options
) as landmarker:

    all_frames = []
    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = int(frame_index * 1000 / fps)

        result = landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

        left_hand = np.zeros((21, 3), dtype=np.float32)
        right_hand = np.zeros((21, 3), dtype=np.float32)

        for i, hand_landmarks in enumerate(result.hand_landmarks):
            points = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_landmarks],
                dtype=np.float32
            )

            handedness = result.handedness[i][0].category_name 

            if handedness == "Left":
                left_hand = points 
            elif handedness == "Right":
                right_hand = points 

        hand_features = np.concatenate([
            left_hand.flatten(),
            right_hand.flatten()
        ])

        all_frames.append(hand_features)

        # print("Hand features shape:", hand_features.shape)

        # print(
        #     f"Frame {frame_index}: "
        #     f"Left = {np.any(left_hand)}, "
        #     f"Right = {np.any(right_hand)}"
        # )

        # assert left_hand.shape == (21, 3)
        # assert right_hand.shape == (21, 3)

        frame_index += 1
    video_features = np.array(all_frames, dtype=np.float32)
    print("Video features shape:", video_features.shape)
cap.release()
print("Finished!")