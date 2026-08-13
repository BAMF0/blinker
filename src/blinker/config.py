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
    log_format: str = "plain"  # plain|json (use json under systemd/journald)

    # Daemon
    daemon_tick_seconds: int = Field(30, ge=5)

    # Dedup tunables
    dedup_confidence_threshold: float = Field(0.7, ge=0.0, le=1.0)
    dedup_top_k: int = Field(15, ge=1, le=200)

    # Pre-filter (CPU-based ML before LLM verification)
    dedup_min_tfidf_similarity: float = Field(0.25, ge=0.0, le=1.0)
    dedup_combined_score_floor: float = Field(0.20, ge=0.0, le=1.0)
    dedup_classifier_accept_threshold: float = Field(0.85, ge=0.0, le=1.0)
    dedup_classifier_reject_threshold: float = Field(0.15, ge=0.0, le=1.0)
    dedup_classifier_min_samples: int = Field(50, ge=10)

    # Adaptive top_k for large packages
    dedup_adaptive_top_k_threshold: int = Field(5000, ge=100)
    dedup_adaptive_top_k_value: int = Field(8, ge=1)

    # Actions pipeline tunables
    actions_merge_cosine_threshold: float = Field(0.90, ge=0.0, le=1.0)
    actions_prioritize_min_rank: float = Field(70.0, ge=0.0, le=100.0)
    actions_split_min_confidence: float = Field(0.7, ge=0.0, le=1.0)
    actions_info_min_body_chars: int = Field(200, ge=1)

    @property
    def sqlite_url(self) -> str:
        return f"sqlite:///{self.sqlite_path.resolve()}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
