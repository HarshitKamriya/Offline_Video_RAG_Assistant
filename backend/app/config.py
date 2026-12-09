
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


# Project directories
BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent


class Settings(BaseSettings):

    # Vector database
    CHROMA_PERSIST_DIRECTORY: str = str(
        BACKEND_DIR / "chroma_db"
    )

    CHROMA_COLLECTION: str = "course_transcripts"

    # Embedding configuration
    EMBEDDING_PROVIDER: str = "ollama"
    EMBEDDING_MODEL: str = "bge-m3"
    EMBEDDING_DIMENSIONS: int = 1024

    # LLM configuration
    LLM_PROVIDER: str = "ollama"
    LLM_MODEL: str = "llama3.2"

    OLLAMA_BASE_URL: str = "http://localhost:11434"

    model_config = SettingsConfigDict(
        env_file=PROJECT_DIR / ".env",
        extra="ignore"
    )


settings = Settings()
