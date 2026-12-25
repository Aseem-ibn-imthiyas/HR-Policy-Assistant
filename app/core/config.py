from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Central application configuration."""

    app_name: str = "English HR Policy Assistant"
    app_version: str = "1.0.0"
    app_env: str = "development"

    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "bge-m3"
    generation_model: str = "qwen2.5:3b"

    qdrant_path: str = "storage/qdrant"
    qdrant_collection: str = "hr_policy_documents"
    vector_size: int = 1024

    retrieval_limit: int = 10
    context_limit: int = 10

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
