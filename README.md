# Offline Video RAG Assistant

An offline, AI-powered video question-answering system that helps users find **which topic is taught in which System Design lecture video and at what timestamp**. It processes video lectures, extracts audio, generates timestamped transcripts, creates semantic embeddings, and uses a locally hosted LLM to answer user queries with relevant timestamps and explanations.

The system currently processes **36 System Design course videos** and runs locally without depending on external AI APIs.

## Key Features

- **Fully Offline Processing:** Runs the transcription, embedding, retrieval, and LLM inference pipeline locally.
- **Video-to-Audio Extraction:** Uses FFmpeg to extract audio from lecture videos.
- **Timestamped Transcription:** Uses OpenAI Whisper to generate transcripts with timestamps.
- **Semantic Chunking:** Divides transcripts into meaningful time-based chunks with overlapping context.
- **Embedding Generation:** Uses BGE-M3 to generate 1024-dimensional semantic embeddings.
- **Similarity Search:** Uses cosine similarity and Scikit-learn to retrieve relevant transcript chunks.
- **Context-Aware Answers:** Uses Llama 3.1 through Ollama to generate answers based on retrieved lecture content.
- **Persistent Storage:** Uses Joblib to serialize and reload processed transcript and embedding data.

## System Architecture

```text
         Input: 36 Lecture Videos
                   |
                   v
             FFmpeg
          Video to Audio
                   |
                   v
              Whisper
       Timestamped Transcription
                   |
                   v
          Semantic Chunking
         (60s chunks, 10s overlap)
                   |
                   v
              BGE-M3
          Embedding Generation
                   |
                   v
       Scikit-learn Similarity Search
          (Cosine Similarity)
                   |
                   v
          Relevant Context
                   |
                   v
          Llama 3.1 (Ollama)
                   |
                   v
          Contextual Response
      (Topic + Video + Timestamp
             + Explanation)
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Video Processing | FFmpeg |
| Speech Recognition | Whisper |
| Text Embeddings | BGE-M3 |
| Semantic Chunking | Python |
| Similarity Search | Scikit-learn |
| Data Persistence | Joblib |
| Local LLM | Llama 3.1 |
| LLM Runtime | Ollama |
| Architecture | Retrieval-Augmented Generation (RAG) |

## Processing Pipeline

### 1. Video-to-Audio Extraction

FFmpeg extracts audio tracks from the input lecture videos and prepares them for transcription.

### 2. Timestamped Transcription

Whisper converts extracted audio into text while preserving timestamp information, allowing the system to identify when a particular concept is discussed.

### 3. Semantic Chunking

The transcribed content is divided into manageable chunks:

- Chunk duration: 60 seconds
- Overlap: 10 seconds

Overlapping chunks help preserve contextual continuity between adjacent segments.

### 4. Embedding Generation

BGE-M3 converts transcript chunks into 1024-dimensional vector embeddings to represent their semantic meaning.

### 5. Similarity-Based Retrieval

Scikit-learn performs cosine similarity search to identify the most relevant transcript chunks for a given query.

Current retrieval configuration:
- Top-K results: 5
- Similarity threshold: 0.40

### 6. Local LLM Response Generation

The retrieved transcript chunks are passed as context to Llama 3.1 running through Ollama.

The model generates responses containing:
- Relevant System Design topic.
- Lecture video identification.
- Corresponding timestamp.
- Short explanation of the concept.

## Example Use Case

**User Query:**

"Which video explains Database Replication?"

**Expected Response:**

- **Topic:** Database Replication
- **Video:** System Design Lecture 12
- **Timestamp:** Relevant lecture timestamp
- **Explanation:** A short explanation generated from the retrieved lecture transcript.

*Note: The above is an illustrative example, not a verified retrieval result.*

## Offline Architecture

The primary objective is to make the complete AI pipeline work locally.

| Processing Stage | Execution |
|---|---|
| Audio Extraction | Local |
| Transcription | Local Whisper Model |
| Embedding Generation | Local BGE-M3 Model |
| Similarity Retrieval | Local |
| LLM Inference | Local Ollama |
| Data Persistence | Local Joblib Storage |

No external AI API is required for the current local processing pipeline.

## Future Enhancements

- Develop a React-based frontend for interactive video question answering.
- Integrate FastAPI for backend API services.
- Migrate persistent vector storage to ChromaDB.
- Support additional LLM providers through an API-key-based provider abstraction.
- Add support for processing new lecture collections.
- Improve retrieval accuracy and response quality.

## Project Objective

To transform recorded educational lectures into searchable knowledge sources, enabling students to locate concepts across multiple videos without manually watching entire lectures.

**The goal is simple: Ask a question, find the lecture, jump to the relevant timestamp, and understand the concept.**