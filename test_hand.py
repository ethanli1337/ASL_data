from pathlib import Path 
import cv2 
import mediapipe as mp 

project_dir = Path(__file__).resolve().parent
video_dir = project_dir / "raw_data" / "ASL_Citizen" / "videos"
model_path = project_dir / "models" / "hand_landmarker.task"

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

        for hand_number, hand_landmarks in enumerate(result.hand_landmarks):
            print(f"\nHand {hand_number + 1}")

            for landmark_number, landmark in enumerate(hand_landmarks):
                print(
                    f"Landmark {landmark_number}: "
                    f"x={landmark.x:.4f}, "
                    f"y={landmark.y:.4f}, "
                    f"z={landmark.z:.4f}"
                )

        frame_index += 1 

cap.release()

print("Finished hand detection!")
