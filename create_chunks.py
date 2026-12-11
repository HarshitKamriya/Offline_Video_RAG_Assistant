import os
import re
import json

# ==========================================
# CONFIG
# ==========================================

INPUT_DIR = "jsons"
OUTPUT_DIR = "chunked_jsons"

WINDOW_SECONDS = 60
OVERLAP_SECONDS = 10

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

# ==========================================
# SORT FILES NUMERICALLY
# ==========================================

def numeric_sort(filename):

    nums = re.findall(r"\d+", filename)

    if nums:
        return int(nums[0])

    return float("inf")


# ==========================================
# TIME HELPERS
# ==========================================

def time_to_seconds(value):

    if isinstance(value, (int, float)):
        return float(value)

    parts = str(value).split(":")

    if len(parts) == 3:

        h, m, s = parts

        return (
            int(h) * 3600 +
            int(m) * 60 +
            float(s)
        )

    elif len(parts) == 2:

        m, s = parts

        return (
            int(m) * 60 +
            float(s)
        )

    return float(value)


def seconds_to_timestamp(seconds):

    seconds = int(seconds)

    hours = seconds // 3600

    minutes = (
        seconds % 3600
    ) // 60

    secs = seconds % 60

    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{secs:02d}"
    )


# ==========================================
# CREATE TIME-BASED CHUNKS
# ==========================================

def create_time_chunks(
    transcript_chunks,
    window_seconds=120,
    overlap_seconds=30
):

    cleaned = []

    for item in transcript_chunks:

        text = item.get(
            "text",
            ""
        ).strip()

        if not text:
            continue

        cleaned.append({

            "start":
                time_to_seconds(
                    item.get(
                        "start",
                        0
                    )
                ),

            "end":
                time_to_seconds(
                    item.get(
                        "end",
                        0
                    )
                ),

            "text":
                text
        })

    if not cleaned:
        return []

    video_end = max(
        x["end"]
        for x in cleaned
    )

    result = []

    window_start = 0

    while window_start < video_end:

        window_end = (
            window_start
            + window_seconds
        )

        texts = []

        for chunk in cleaned:

            overlap_exists = (

                chunk["end"] >
                window_start

                and

                chunk["start"] <
                window_end

            )

            if overlap_exists:

                texts.append(
                    chunk["text"]
                )

        if texts:

            result.append({

                "start_seconds":
                    int(window_start),

                "end_seconds":
                    int(
                        min(
                            window_end,
                            video_end
                        )
                    ),

                "start_timestamp":
                    seconds_to_timestamp(
                        window_start
                    ),

                "end_timestamp":
                    seconds_to_timestamp(
                        min(
                            window_end,
                            video_end
                        )
                    ),

                "text":
                    " ".join(texts)

            })

        window_start += (
            window_seconds
            - overlap_seconds
        )

    return result


# ==========================================
# PROCESS FILES
# ==========================================

json_files = sorted(
    [
        f
        for f in os.listdir(
            INPUT_DIR
        )
        if f.endswith(".json")
    ],
    key=numeric_sort
)

print(
    f"\nFound "
    f"{len(json_files)} files\n"
)

for json_file in json_files:

    try:

        input_path = os.path.join(
            INPUT_DIR,
            json_file
        )

        with open(
            input_path,
            "r",
            encoding="utf-8"
        ) as f:

            data = json.load(f)

        transcript_chunks = data.get(
            "chunks",
            []
        )

        chunked_data = (
            create_time_chunks(
                transcript_chunks,
                WINDOW_SECONDS,
                OVERLAP_SECONDS
            )
        )

        output = {

            "source_file":
                json_file,

            "window_seconds":
                WINDOW_SECONDS,

            "overlap_seconds":
                OVERLAP_SECONDS,

            "chunks":
                chunked_data
        }

        output_path = os.path.join(
            OUTPUT_DIR,
            json_file
        )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                output,
                f,
                ensure_ascii=False,
                indent=2
            )

        print(
            f"done {json_file}"
            f" -> "
            f"{len(chunked_data)} chunks"
        )

    except Exception as e:

        print(
            f"Failed: {json_file}"
        )

        print(e)

print(
    "\n Chunk generation complete"
)