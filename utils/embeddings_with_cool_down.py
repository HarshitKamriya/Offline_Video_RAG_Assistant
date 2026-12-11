
import os
import re
import json
import time
import joblib
import ollama
import numpy as np
import pandas as pd

# ==========================================
# CONFIGURATION
# ==========================================

INPUT_DIR = "chunked_jsons"
JOBLIB_DIR = "joblibs"

FINAL_OUTPUT = "embeddings.joblib"

EMBED_MODEL = "bge-m3"

BATCH_SIZE = 16

# Wait 5 minutes between embedding batches
COOLDOWN_SECONDS = 300

os.makedirs(JOBLIB_DIR, exist_ok=True)


# ==========================================
# NUMERIC SORT
# ==========================================

def numeric_sort(filename):

    nums = re.findall(r"\d+", filename)

    if nums:
        return int(nums[0])

    return float("inf")


# ==========================================
# ATOMIC JOBLIB SAVE
# ==========================================

def save_checkpoint(data, path):

    temp_path = path + ".tmp"

    joblib.dump(data, temp_path)

    os.replace(temp_path, path)


# ==========================================
# EMBEDDING FUNCTION
# ==========================================

def create_embeddings(texts):

    response = ollama.embed(
        model=EMBED_MODEL,
        input=texts
    )

    embeddings = response["embeddings"]

    if len(embeddings) != len(texts):
        raise ValueError(
            "Embedding count does not match input text count."
        )

    return embeddings


# ==========================================
# COOLING BREAK
# ==========================================

def cooling_break():

    print("\n")
    print("=" * 45)
    print("COOLING PERIOD STARTED")
    print("CPU resting for 5 minutes...")
    print("=" * 45)

    for remaining in range(COOLDOWN_SECONDS, 0, -1):

        minutes = remaining // 60
        seconds = remaining % 60

        print(
            f"\rResuming in {minutes:02d}:{seconds:02d}",
            end="",
            flush=True
        )

        time.sleep(1)

    print("\nCooling period completed.")
    print("Resuming embedding process...\n")


# ==========================================
# CREATE CHUNK RECORD
# ==========================================

def create_records(chunks, embeddings, start_index, source_file):

    records = []

    for idx, (chunk, embedding) in enumerate(
        zip(chunks, embeddings),
        start=start_index
    ):

        records.append({

            "chunk_id": idx,

            "source_file": source_file,

            "start_seconds": chunk.get(
                "start_seconds"
            ),

            "end_seconds": chunk.get(
                "end_seconds"
            ),

            "start_timestamp": chunk.get(
                "start_timestamp"
            ),

            "end_timestamp": chunk.get(
                "end_timestamp"
            ),

            "text": chunk.get(
                "text"
            ),

            "embedding": np.array(
                embedding,
                dtype=np.float32
            )
        })

    return records


# ==========================================
# GET JSON FILES
# ==========================================

if not os.path.isdir(INPUT_DIR):
    raise FileNotFoundError(
        f"Input directory not found: {INPUT_DIR}"
    )

json_files = sorted(
    [
        f
        for f in os.listdir(INPUT_DIR)
        if f.endswith(".json")
    ],
    key=numeric_sort
)

print("\n" + "=" * 45)
print("EMBEDDING PIPELINE STARTED")
print("=" * 45)

print(f"JSON files found: {len(json_files)}")
print(f"Embedding model: {EMBED_MODEL}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Cooldown: {COOLDOWN_SECONDS // 60} minutes")


# ==========================================
# PROCESS JSON FILES
# ==========================================

cooldown_required = False

for file_number, json_file in enumerate(json_files, start=1):

    try:

        base_name = os.path.splitext(json_file)[0]

        json_path = os.path.join(
            INPUT_DIR,
            json_file
        )

        joblib_path = os.path.join(
            JOBLIB_DIR,
            f"{base_name}.joblib"
        )

        # Progress checkpoint for partially processed files
        progress_path = os.path.join(
            JOBLIB_DIR,
            f"{base_name}.progress"
        )

        # ----------------------------------
        # SKIP COMPLETED FILES
        # ----------------------------------

        if os.path.exists(joblib_path):

            print(
                f"\n[{file_number}/{len(json_files)}] "
                f"Skipping {json_file} "
                f"(already completed)"
            )

            continue

        print("\n" + "-" * 45)
        print(
            f"[{file_number}/{len(json_files)}] "
            f"Processing: {json_file}"
        )
        print("-" * 45)

        # ----------------------------------
        # LOAD JSON
        # ----------------------------------

        with open(
            json_path,
            "r",
            encoding="utf-8"
        ) as f:

            data = json.load(f)

        chunks = data.get("chunks", [])

        if not chunks:

            print("No chunks found. Skipping file.")
            continue

        texts = [
            chunk.get("text", "")
            for chunk in chunks
        ]

        if any(
            not isinstance(text, str) or not text.strip()
            for text in texts
        ):

            raise ValueError(
                "One or more chunks contain missing or empty text."
            )

        total_chunks = len(chunks)

        # ----------------------------------
        # RESTORE PREVIOUS PROGRESS
        # ----------------------------------

        records = []
        start_index = 0

        if os.path.exists(progress_path):

            print("Previous progress checkpoint found.")

            progress = joblib.load(progress_path)

            records = progress["records"]

            start_index = progress["next_chunk_index"]

            if (
                start_index < 0
                or start_index > total_chunks
                or start_index != len(records)
            ):

                raise ValueError(
                    "Invalid progress checkpoint. "
                    "Please inspect the progress file."
                )

            print(
                f"Resuming from chunk "
                f"{start_index}/{total_chunks}"
            )

        else:

            print("Starting from the first chunk.")

        # ----------------------------------
        # BATCH EMBEDDING
        # ----------------------------------

        for i in range(
            start_index,
            total_chunks,
            BATCH_SIZE
        ):

            # Wait before the next batch if a previous
            # batch was successfully processed.
            if cooldown_required:

                cooling_break()

                cooldown_required = False

            batch = texts[
                i:i + BATCH_SIZE
            ]

            batch_end = min(
                i + BATCH_SIZE,
                total_chunks
            )

            print(
                f"\nEmbedding chunks "
                f"{i + 1} to {batch_end}"
            )

            # ----------------------------------
            # GENERATE EMBEDDINGS
            # ----------------------------------

            batch_embeddings = create_embeddings(
                batch
            )

            # ----------------------------------
            # CREATE RECORDS
            # ----------------------------------

            batch_records = create_records(
                chunks=chunks[i:batch_end],
                embeddings=batch_embeddings,
                start_index=i,
                source_file=json_file
            )

            records.extend(batch_records)

            # ----------------------------------
            # SAVE PROGRESS AFTER EVERY BATCH
            # ----------------------------------

            progress_data = {

                "next_chunk_index": batch_end,

                "records": records

            }

            save_checkpoint(
                progress_data,
                progress_path
            )

            print(
                f"Successfully embedded: "
                f"{batch_end}/{total_chunks}"
            )

            print("Progress checkpoint saved.")

            # Next batch will start after cooling.
            cooldown_required = True

        # ----------------------------------
        # SAVE COMPLETED FILE
        # ----------------------------------

        file_df = pd.DataFrame(records)

        save_checkpoint(
            file_df,
            joblib_path
        )

        # Remove temporary progress checkpoint
        if os.path.exists(progress_path):

            os.remove(progress_path)

        print(
            f"\nCompleted: {base_name}.joblib"
        )

        print(
            f"Total chunks processed: {len(file_df)}"
        )

    except Exception as e:

        print(
            f"\nFAILED: {json_file}"
        )

        print(f"Error: {e}")

        print(
            "Any successfully saved progress "
            "checkpoint has been retained."
        )

        continue


# ==========================================
# MERGE ALL COMPLETED JOBLIB FILES
# ==========================================

print("\n" + "=" * 45)
print("BUILDING FINAL EMBEDDING DATABASE")
print("=" * 45)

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

    try:

        df = joblib.load(path)

        all_dfs.append(df)

        print(
            f"Loaded: {file} "
            f"({len(df)} chunks)"
        )

    except Exception as e:

        print(
            f"Failed to load {file}: {e}"
        )


# ==========================================
# CREATE FINAL DATAFRAME
# ==========================================

if not all_dfs:

    print("\nNo completed embedding files found.")

else:

    final_df = pd.concat(
        all_dfs,
        ignore_index=True
    )

    save_checkpoint(
        final_df,
        FINAL_OUTPUT
    )

    print("\n" + "=" * 45)
    print("EMBEDDING PIPELINE COMPLETED")
    print("=" * 45)

    print(f"Final output: {FINAL_OUTPUT}")

    print(f"Total embedding records: {len(final_df)}")

    print(
        f"Embedding dimension: "
        f"{len(final_df.iloc[0]['embedding'])}"
    )

    print("=" * 45)
