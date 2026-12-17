from pathlib import Path
import numpy as np 
import mediapipe as mp
import cv2 
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

project_dir = Path(__file__).resolve().parent 
mp_data_dir = project_dir / "mp_data"

video_dir = project_dir / "processed_data"
model_path = project_dir / "models" / "pose_landmarker_lite.task"
mp_data_dir = project_dir / "mp_data"
mp_data_dir.mkdir(parents=True, exist_ok=True)
pose_options = vision.PoseLandmarkerOptions(
    base_options = BaseOptions(
        model_asset_path = str(model_path)
    ),
    running_mode = vision.RunningMode.VIDEO,
    num_poses = 1,
    min_pose_detection_confidence = 0.5,
    min_pose_presence_confidence = 0.5,
    min_tracking_confidence = 0.5
)

model_path = project_dir / "models" / "face_landmarker.task"
face_options = vision.FaceLandmarkerOptions(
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

model_path = project_dir / "models" / "hand_landmarker.task"
hand_options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(model_path)
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2
)

for folder in video_dir.iterdir():
    if folder.is_dir() and folder.name.lower() == "library":
        for video_path in folder.rglob("*.mp4"):
            pose = vision.PoseLandmarker.create_from_options(pose_options)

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

                pose_features = np.zeros(132, dtype = np.float32)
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

                    print(f"Frame {frame_count}: Pose features shape: {pose_features.shape}")
                else:
                    print(f"Frame {frame_count}: No body detected")
                all_pose_features.append(pose_features)

                frame_count += 1

            all_pose_features = np.array(all_pose_features, dtype=np.float32)


            cap.release()
            pose.close()

            face_features = np.zeros(1404, dtype = np.float32)
            face = vision.FaceLandmarker.create_from_options(face_options)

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

                    print(
                        f"Frame {frame_count}: "
                        f"Face detected! {len(landmarks)} landmarks"
                    )

                else:
                    print(f"Frame {frame_count}: No face detected")

                frame_count += 1
                all_face_features.append(face_features)

            all_face_features = np.array(all_face_features, dtype=np.float32)
            print("Final video features shape:", all_face_features.shape)

            cap.release()
            face.close()

            cap = cv2.VideoCapture(str(video_path))
            fps = cap.get(cv2.CAP_PROP_FPS)

            frame_index = 0

            with mp.tasks.vision.HandLandmarker.create_from_options(
                hand_options
            ) as landmarker:

                all_hand_features = []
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

                    all_hand_features.append(hand_features)

                    # print("Hand features shape:", hand_features.shape)

                    # print(
                    #     f"Frame {frame_index}: "
                    #     f"Left = {np.any(left_hand)}, "
                    #     f"Right = {np.any(right_hand)}"
                    # )

                    # assert left_hand.shape == (21, 3)
                    # assert right_hand.shape == (21, 3)

                    frame_index += 1
                all_hand_features = np.array(all_hand_features, dtype=np.float32)
            cap.release()


            combined_features = np.concatenate(
                [all_hand_features,
                all_pose_features, 
                all_face_features],
                axis = 1)


            np.save(mp_data_dir/f"{video_path.stem}.npy", combined_features)
            print(combined_features.shape)
