from pathlib import Path
import shutil

source_dir = Path("raw_data/ASL_Citizen/videos")
processed_dir = Path("processed_data")
files = sorted(source_dir.glob("*.mp4"), key=lambda file: file.stat().st_size)
gesture_counts = {}

for file in files:
    gesture = file.stem.split("-", 1)[1]
    gesture_dir = processed_dir/gesture
    gesture_dir.mkdir(parents=True, exist_ok=True)
    gesture_counts[gesture] = gesture_counts.get(gesture, 0) + 1
    count = gesture_counts[gesture]
    destination = gesture_dir / file.name
    shutil.copy2(file, destination)
    
# src_count = sum(1 for item in source_dir.rglob("*") if item.is_file())
# processed_count = sum(1 for item in processed_dir.rglob("*") if item.is_file())

print("Source:", len(list(source_dir.rglob("*.mp4"))))
print("Target:", len(list(processed_dir.rglob("*.mp4"))))

# print(src_count)
# print(processed_count)