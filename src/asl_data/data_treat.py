from pathlib import Path
import shutil

source_dir = Path("raw_data/ASL_Citizen/videos")
processed_dir = Path("processed_data")
files = sorted(source_dir.glob("*.mp4"))
gesture_counts = {}

for file in files:
    gesture = file.stem.split("-", 1)[1]
    gesture_dir = processed_dir/gesture 
    gesture_dir.mkdir(parents=True, exist_ok=True)
    gesture_counts[gesture] = gesture_counts.get(gesture, 0) + 1
    count = gesture_counts[gesture]
    new_filename = f"{gesture}_{count}.mp4"
    destination = gesture_dir / new_filename
    shutil.copy2(file, destination)
    
