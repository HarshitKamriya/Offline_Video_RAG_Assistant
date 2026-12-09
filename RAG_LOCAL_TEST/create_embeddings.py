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

JOBLIB_DIR = "joblibs"

FINAL_OUTPUT = "embeddings.joblib"

EMBED_MODEL = "bge-m3"

BATCH_SIZE = 64

os.makedirs(
    JOBLIB_DIR,
    exist_ok=True
)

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
# GET FILES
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
# PROCESS FILES
# ==========================================

for json_file in json_files:

    try:

        base_name = os.path.splitext(
            json_file
        )[0]

        joblib_path = os.path.join(
            JOBLIB_DIR,
            f"{base_name}.joblib"
        )

        # ----------------------------------
        # SKIP IF ALREADY EMBEDDED
        # ----------------------------------

        if os.path.exists(joblib_path):

            print(
                f"⏭️ Skipping {json_file}"
                f" (already processed)"
            )

            continue

        print(
            f"\n📄 Processing {json_file}"
        )

        json_path = os.path.join(
            INPUT_DIR,
            json_file
        )

        with open(
            json_path,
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
                f"⚠️ No chunks found"
            )

            continue

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        embeddings = []

        # ----------------------------------
        # BATCH EMBEDDING
        # ----------------------------------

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
                f"{min(i + BATCH_SIZE, len(texts))}"
                f"/{len(texts)}"
            )

        # ----------------------------------
        # CREATE RECORDS
        # ----------------------------------

        records = []

        for idx, (
            chunk,
            embedding
        ) in enumerate(
            zip(chunks, embeddings)
        ):

            records.append({

                "chunk_id":
                    idx,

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
            })

        file_df = pd.DataFrame(
            records
        )

        # ----------------------------------
        # SAVE CHECKPOINT
        # ----------------------------------

        joblib.dump(
            file_df,
            joblib_path
        )

        print(
            f"💾 Saved "
            f"{base_name}.joblib"
        )

    except Exception as e:

        print(
            f"\n❌ Failed: {json_file}"
        )

        print(e)

# ==========================================
# MERGE ALL JOBLIB FILES
# ==========================================

print(
    "\n🔄 Building final database..."
)

joblib_files = sorted(
    [
        f
        for f in os.listdir(JOBLIB_DIR)
        if f.endswith(".joblib")
    ],
    key=numeric_sort
)

all_dfs = []

for file in joblib_files:

    path = os.path.join(
        JOBLIB_DIR,
        file
    )

    all_dfs.append(
        joblib.load(path)
    )

    print(
        f"Loaded {file}"
    )

if not all_dfs:

    print(
        "\n❌ No embedding files found."
    )

    exit()

final_df = pd.concat(
    all_dfs,
    ignore_index=True
)

joblib.dump(
    final_df,
    FINAL_OUTPUT
)

print(
    f"\n✅ Saved final file:"
)

print(
    FINAL_OUTPUT
)

print(
    f"\n✅ Total chunks:"
)

print(
    len(final_df)
)