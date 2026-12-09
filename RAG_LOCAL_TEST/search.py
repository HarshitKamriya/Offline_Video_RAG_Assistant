import joblib
import numpy as np
import pandas as pd
import ollama

from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# CONFIG
# ==========================================

EMBED_MODEL = "bge-m3"
CHAT_MODEL = "llama3.2"

TOP_K = 5
SIMILARITY_THRESHOLD = 0.40

# ==========================================
# EMBEDDING FUNCTION
# ==========================================

def create_embedding(text):

    response = ollama.embed(
        model=EMBED_MODEL,
        input=[text]
    )

    return response["embeddings"][0]

# ==========================================
# LLM
# ==========================================

def inference(system_prompt, user_prompt):

    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]
    )

    return response["message"]["content"]

# ==========================================
# LOAD DATABASE
# ==========================================

print("Loading embeddings...")

df = joblib.load("embeddings.joblib")

if not isinstance(df, pd.DataFrame):
    raise ValueError(
        f"Expected DataFrame but got {type(df)}"
    )

print(f"Loaded {len(df)} chunks")

# ==========================================
# USER QUERY
# ==========================================

query = input("\nAsk a Question: ").strip()

# ==========================================
# QUERY EMBEDDING
# ==========================================

query_embedding = create_embedding(query)

# ==========================================
# VECTOR SEARCH
# ==========================================

embeddings_matrix = np.vstack(
    df["embedding"].values
)

similarities = cosine_similarity(
    embeddings_matrix,
    [query_embedding]
).flatten()

valid_indices = np.where(
    similarities > SIMILARITY_THRESHOLD
)[0]

if len(valid_indices) == 0:

    print("\n❌ Topic not found in course.")

    exit()

top_indices = valid_indices[
    np.argsort(
        similarities[valid_indices]
    )[::-1]
][:TOP_K]

results = df.iloc[top_indices].copy()

# ==========================================
# SHOW MATCHES
# ==========================================

print("\n")
print("=" * 80)
print("TOP MATCHES")
print("=" * 80)

for idx, (_, row) in enumerate(
    results.iterrows(),
    start=1
):

    score = similarities[row.name]

    print(f"""

[{idx}]

Video:
{row['source_file']}

Timestamp:
{row['start_timestamp']} -> {row['end_timestamp']}

Similarity:
{score:.3f}

Transcript Preview:
{row['text'][:300]}

{'-' * 80}
""")

# ==========================================
# BUILD CONTEXT
# ==========================================

context_parts = []

for _, row in results.iterrows():

    context_parts.append(
        f"""
Video: {row['source_file']}

Timestamp:
{row['start_timestamp']} -> {row['end_timestamp']}

Content:
{row['text']}
"""
    )

context = "\n\n".join(context_parts)

# ==========================================
# LLM SUMMARY
# ==========================================

system_prompt = f"""
You are a Course Video Assistant.

Your task is to help students locate topics.

Using the given context:

1. Tell where the topic is discussed.
2. Mention video name.
3. Mention timestamp.
4. Give a short explanation.
5. If multiple locations are relevant,
   list all of them.
6. Do not invent information.

Context:

{context}
"""

# ==========================================
# GENERATE ANSWER
# ==========================================

answer = inference(
    system_prompt,
    query
)

print("\n")
print("=" * 80)
print("AI SUMMARY")
print("=" * 80)

print(answer)

print("=" * 80)