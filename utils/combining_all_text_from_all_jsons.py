import os
import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
JSON_FOLDER = PROJECT_ROOT / "jsons"
OUTPUT_FILE = Path(__file__).resolve().parent / "full_course_notes.txt"


def extract_number(filename):
    """
    Extracts lecture number from:
    1. Course Introduction.json
    12. CAP Theorem.json
    """
    match = re.match(r"(\d+)", filename)

    if match:
        return int(match.group(1))

    return float("inf")


# Get all JSON files
json_files = [
    f for f in os.listdir(JSON_FOLDER)
    if f.endswith(".json")
]

# Sort properly
json_files.sort(key=extract_number)

with open(OUTPUT_FILE, "w", encoding="utf-8") as output:

    for file_name in json_files:

        file_path = JSON_FOLDER / file_name

        try:

            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            number = data.get("number", "")
            title = data.get("title", "")
            text = data.get("text", "")

            output.write("\n")
            output.write("=" * 120 + "\n")
            output.write(f"LECTURE {number}: {title}\n")
            output.write("=" * 120 + "\n\n")

            output.write(text.strip())
            output.write("\n\n\n")

            print(f"✅ Added: {file_name}")

        except Exception as e:
            print(f"❌ Error in {file_name}")
            print(e)

print("\n🎉 Finished Successfully!")
print(f"📄 Output File: {OUTPUT_FILE}")