import subprocess
import os
from pathlib import Path

FFMPEG_PATH = r"E:\donwolads\ffmpeg-master-latest-win64-gpl-shared\ffmpeg-master-latest-win64-gpl-shared\bin\ffmpeg.exe"

VIDEO_FOLDER = "videos"
AUDIO_FOLDER = "audios"

os.makedirs(AUDIO_FOLDER, exist_ok=True)

VIDEO_EXTENSIONS = (".mp4", ".mkv", ".avi", ".mov")

video_files = sorted(
    [
        f for f in os.listdir(VIDEO_FOLDER)
        if f.lower().endswith(VIDEO_EXTENSIONS)
    ]
)

for video_file in video_files:

    video_path = os.path.join(VIDEO_FOLDER, video_file)

    audio_name = Path(video_file).stem + ".mp3"
    audio_path = os.path.join(AUDIO_FOLDER, audio_name)

    print(f"Processing: {video_file}")

    subprocess.run(
        [
            FFMPEG_PATH,
            "-i", video_path,
            "-vn",
            "-acodec", "libmp3lame",
            "-q:a", "2",
            audio_path,
            "-y"
        ],
        check=True
    )

    print(f"✅ Saved: {audio_name}")

print("🎉 All videos converted successfully!")