from pathlib import Path
import numpy as np 

project_dir = Path(__file__).resolve().parent 
mp_data_dir = project_dir / "mp_data"

hand_features = np.load(mp_data_dir / "hand_features.npy")
pose_features = np.load(mp_data_dir / "pose_features.npy")
face_features = np.load(mp_data_dir / "face_features.npy")

print("Hand shape:", hand_features.shape)
print("Pose shape:", pose_features.shape)
print("Face shape:", face_features.shape)

hand_frames = len(hand_features)
pose_frames = len(pose_features)
face_frames = len(face_features)

if hand_frames == pose_frames == face_frames:
    print("All videos have matching frame counts!")
else:
    raise ValueError("The arrays have different numbers of frames!")


combined_features = np.concatenate(
    [hand_features,
    pose_features, 
    face_features],
    axis = 1)

print("Combined shape:", combined_features.shape)

np.save(mp_data_dir/"combined_features.npy",combined_features)

print("Combined features saved successfully!")


