import os
import json
import joblib
import numpy as np
import pandas as pd
import ollama

# =========================
# CONFIG
# =========================

JSON_DIR = "jsons"
OUTPUT_FILE = "embeddings.joblib"
EMBED_MODEL = "bge-m3"
BATCH_SIZE = 64

# =========================
# EMBEDDING FUNCTION
# =========================

def create_embedding(text_list):
    res = ollama.embed(
        model=EMBED_MODEL,
        input=text_list
    )
    return res["embeddings"]

# =========================
# MAIN
# =========================

json_files = sorted(
    [f for f in os.listdir(JSON_DIR) if f.endswith(".json")]
)

all_chunks = []
chunk_id = 0

print(f"\nFound {len(json_files)} JSON files\n")

for json_file in json_files:

    json_path = os.path.join(JSON_DIR, json_file)

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            content = json.load(f)

        chunks = content.get("chunks", [])

        # Remove empty chunks
        chunks = [
            c for c in chunks
            if c.get("text", "").strip()
        ]

        if not chunks:
            print(f"⚠️ Skipping {json_file} (no valid chunks)")
            continue

        print(
            f"📄 Processing {json_file} "
            f"({len(chunks)} chunks)"
        )

        texts = [c["text"] for c in chunks]

        embeddings = []

        # Batch embeddings
        for i in range(0, len(texts), BATCH_SIZE):

            batch = texts[i:i+BATCH_SIZE]

            batch_embeddings = create_embedding(batch)

            embeddings.extend(batch_embeddings)

            print(
                f"   Embedded {min(i+BATCH_SIZE, len(texts))}"
                f"/{len(texts)} chunks"
            )

        # Attach metadata
        for chunk, embedding in zip(chunks, embeddings):

            record = {
                "chunk_id": chunk_id,
                "lecture_number": chunk.get("number"),
                "lecture_title": chunk.get("title"),
                "source_file": json_file,
                "start": chunk.get("start"),
                "end": chunk.get("end"),
                "text": chunk.get("text"),
                "embedding": np.array(
                    embedding,
                    dtype=np.float32
                )
            }

            all_chunks.append(record)

            chunk_id += 1

    except Exception as e:
        print(f"❌ Failed: {json_file}")
        print(e)

# =========================
# DATAFRAME
# =========================

df = pd.DataFrame(all_chunks)

print("\nDataFrame Created")
print(f"Total chunks: {len(df)}")

# Save
joblib.dump(df, OUTPUT_FILE)

print(f"\n✅ Saved embeddings to {OUTPUT_FILE}")
print(f"✅ Total embedded chunks: {len(df)}")