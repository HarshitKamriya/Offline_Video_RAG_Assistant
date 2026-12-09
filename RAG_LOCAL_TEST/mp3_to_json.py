import json
import os
import whisper

model = whisper.load_model("base")

os.makedirs("jsons", exist_ok=True)

audios = os.listdir("audios")

for audio in audios:

    if not audio.endswith(".mp3"):
        continue

    # Remove extension
    filename = os.path.splitext(audio)[0]

    # Split only on first ". "
    if ". " in filename:
        number, title = filename.split(". ", 1)
    else:
        number = "unknown"
        title = filename

    print(f"Processing: {number} - {title}")

    result = model.transcribe(
        audio=f"audios/{audio}",
        language="en",
        task="translate",
        word_timestamps=False
    )

    chunks = []

    for segment in result["segments"]:
        chunks.append({
            "number": number,
            "title": title,
            "start": segment["start"],
            "end": segment["end"],
            "text": segment["text"]
        })

    chunks_with_metadata = {
        "number": number,
        "title": title,
        "text": result["text"],
        "chunks": chunks
    }

    output_file = f"jsons/{filename}.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(
            chunks_with_metadata,
            f,
            ensure_ascii=False,
            indent=4
        )

    print(f"✅ Saved: {output_file}")

print("🎉 All audios processed!")