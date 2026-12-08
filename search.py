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


# ==========================================
# EMBEDDING
# ==========================================

def create_embedding(texts):
    response = ollama.embed(
        model=EMBED_MODEL,
        input=texts
    )
    return response["embeddings"]


# ==========================================
# LLM INFERENCE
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
# LOAD EMBEDDINGS
# ==========================================

print("Loading embeddings...")

df = joblib.load("embeddings.joblib")

print(f"Loaded {len(df)} chunks")


# ==========================================
# ASK QUESTION
# ==========================================

query = input("\nAsk a Question: ").strip()

query_embedding = create_embedding([query])[0]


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

top_indices = similarities.argsort()[::-1][:TOP_K]

results = df.iloc[top_indices]


# ==========================================
# BUILD CONTEXT
# ==========================================

context_parts = []

for _, row in results.iterrows():

    context_parts.append(
        f"""
Lecture Number: {row['lecture_number']}
Lecture Title: {row['lecture_title']}
Timestamp: {row['start']}s - {row['end']}s

Transcript:
{row['text']}
        """
    )

context = "\n\n".join(context_parts)


# ==========================================
# PROMPT
# ==========================================

system_prompt = f"""
You are an AI assistant for a course knowledge base.

You have access to transcript chunks from course lectures.

Your job:

1. Answer only using the provided lecture content.

2. Mention:
   - Lecture Number
   - Lecture Title
   - Timestamp

3. If multiple lectures contain relevant content,
   mention all of them.

4. Explain concepts naturally and clearly.

5. If the question is not related to the course,
   reply:

   'I can only answer questions based on the course content.'

6. Never hallucinate information that is not
   present in the context.

COURSE CONTEXT:

{context}
"""


# ==========================================
# SAVE DEBUG FILES
# ==========================================

with open("prompt.txt", "w", encoding="utf-8") as f:
    f.write(system_prompt)


# ==========================================
# GENERATE RESPONSE
# ==========================================

response = inference(
    system_prompt,
    query
)

print("\n")
print("=" * 80)
print(response)
print("=" * 80)


with open(
    "response.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(response)


# ==========================================
# SHOW SOURCES
# ==========================================

print("\nRelevant Lecture Chunks:\n")

for _, row in results.iterrows():

    print(
        f"""
Lecture #{row['lecture_number']}
Title: {row['lecture_title']}
Timestamp: {row['start']}s - {row['end']}s
Similarity Score: {similarities[row.name]:.3f}
--------------------------------------------------
"""
    )