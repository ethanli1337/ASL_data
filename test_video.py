from pathlib import Path 

project_dir = Path(__file__).resolve().parent

video_dir = project_dir / "raw_data" / "ASL_Citizen" / "videos"

videos = list(video_dir.rglob("*.mp4"))

print("Video folder:", video_dir)
print("Total MP4 videos:", len(videos))

for video in videos[:5]:
    print(video)