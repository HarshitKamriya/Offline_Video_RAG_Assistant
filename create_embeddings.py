import os
import re
import json
import joblib
import ollama
import numpy as np
import pandas as pd

# ==========================================
# CONFIG
# ==========================================

INPUT_DIR = "chunked_jsons"

OUTPUT_FILE = "embeddings.joblib"

EMBED_MODEL = "bge-m3"

BATCH_SIZE = 64

# ==========================================
# NUMERIC SORT
# ==========================================

def numeric_sort(filename):

    nums = re.findall(r"\d+", filename)

    if nums:
        return int(nums[0])

    return float("inf")


# ==========================================
# EMBEDDING FUNCTION
# ==========================================

def create_embeddings(texts):

    response = ollama.embed(
        model=EMBED_MODEL,
        input=texts
    )

    return response["embeddings"]


# ==========================================
# LOAD FILES
# ==========================================

json_files = sorted(
    [
        f
        for f in os.listdir(INPUT_DIR)
        if f.endswith(".json")
    ],
    key=numeric_sort
)

print(
    f"\nFound {len(json_files)} files\n"
)

# ==========================================
# EMBEDDING PIPELINE
# ==========================================

all_records = []

chunk_id = 0

for json_file in json_files:

    try:

        path = os.path.join(
            INPUT_DIR,
            json_file
        )

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as f:

            data = json.load(f)

        chunks = data.get(
            "chunks",
            []
        )

        if not chunks:

            print(
                f"⚠️ No chunks in {json_file}"
            )

            continue

        print(
            f"📄 {json_file} "
            f"({len(chunks)} chunks)"
        )

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        embeddings = []

        for i in range(
            0,
            len(texts),
            BATCH_SIZE
        ):

            batch = texts[
                i:i + BATCH_SIZE
            ]

            batch_embeddings = (
                create_embeddings(batch)
            )

            embeddings.extend(
                batch_embeddings
            )

            print(
                f"   Embedded "
                f"{min(i+BATCH_SIZE,len(texts))}"
                f"/{len(texts)}"
            )

        for chunk, embedding in zip(
            chunks,
            embeddings
        ):

            record = {

                "chunk_id":
                    chunk_id,

                "source_file":
                    json_file,

                "start_seconds":
                    chunk.get(
                        "start_seconds"
                    ),

                "end_seconds":
                    chunk.get(
                        "end_seconds"
                    ),

                "start_timestamp":
                    chunk.get(
                        "start_timestamp"
                    ),

                "end_timestamp":
                    chunk.get(
                        "end_timestamp"
                    ),

                "text":
                    chunk.get(
                        "text"
                    ),

                "embedding":
                    np.array(
                        embedding,
                        dtype=np.float32
                    )
            }

            all_records.append(
                record
            )

            chunk_id += 1

    except Exception as e:

        print(
            f"\n❌ Failed: {json_file}"
        )

        print(e)

# ==========================================
# CREATE DATAFRAME
# ==========================================

df = pd.DataFrame(
    all_records
)

print(
    f"\nTotal Chunks: {len(df)}"
)

# ==========================================
# SAVE
# ==========================================

joblib.dump(
    df,
    OUTPUT_FILE
)

print(
    f"\n✅ Saved embeddings to:"
)

print(
    OUTPUT_FILE
)

print(
    f"✅ Total embedded chunks:"
)

print(
    len(df)
)