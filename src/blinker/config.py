"""Application configuration loaded from environment / .env."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Launchpad
    launchpad_consumer_key: str | None = None
    launchpad_access_token: str | None = None

    # GitHub
    github_token: str | None = None

    # OpenRouter
    openrouter_api_key: str | None = None
    openrouter_chat_model: str = "openai/gpt-4o-mini"
    openrouter_embedding_model: str | None = None

    # Qdrant
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_api_key: str | None = None

    # App
    sqlite_path: Path = Path("./blinker.db")
    log_level: str = "INFO"

    # Dedup tunables
    dedup_confidence_threshold: float = Field(0.7, ge=0.0, le=1.0)
    dedup_top_k: int = Field(15, ge=1, le=200)

    @property
    def sqlite_url(self) -> str:
        return f"sqlite:///{self.sqlite_path.resolve()}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
