"""Typed application settings loaded from environment variables and `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed configuration for PostHub Local-First Desktop Orchestrator."""

    model_config = SettingsConfigDict(
        env_prefix="POSTHUB_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "PostHub Local Orchestrator"
    version: str = "1.0.0"
    host: str = "127.0.0.1"
    port: int = 8010
    data_dir: Path = Path("./data")
    database_url: str | None = None
    master_key: str = ""

    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "https://aldeon.app",
            "https://postshub.aldeon.app",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ]
    )

    ollama_url: str = "http://127.0.0.1:11434"
    llm_fast_model: str = "llama3.1:latest"
    llm_deep_model: str = "qwen3.5:9b"
    llm_alt_model: str = "qwen3.5-fast:9b"
    llm_vision_model: str = "qwen3.5-fast:9b"
    llm_embed_model: str = ""
    llm_timeout_sec: float = 120.0

    cover_backend: str = "pillow"
    hf_home: Path = Path("./hf_cache")
    enable_scheduler: bool = True
    rate_limit_enabled: bool = True
    use_os_keyring: bool = True

    linkedin_api_version: str = "202604"
    linkedin_client_id: str = ""
    linkedin_client_secret: str = ""
    x_client_id: str = ""
    x_client_secret: str = ""
    x_consumer_key: str = ""
    x_consumer_key_secret: str = ""
    facebook_app_id: str = ""
    facebook_app_secret: str = ""
    web_console_url: str = "https://aldeon.app/postshub/settings"

    @property
    def effective_database_url(self) -> str:
        """Return configured DATABASE_URL or default local SQLite path inside data_dir."""
        if self.database_url:
            return self.database_url
        db_path = (self.data_dir / "posthub.db").resolve()
        return f"sqlite:///{db_path}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
