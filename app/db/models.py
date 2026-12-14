"""SQLModel tables for local PostHub state, encrypted credentials, RAG history, and schedules."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlmodel import Field, SQLModel


def utc_now_iso() -> str:
    """Return timezone-aware ISO-8601 UTC timestamp string."""
    return datetime.now(UTC).isoformat()


class PostRecord(SQLModel, table=True):
    """Multi-platform post draft, queued item, or published record."""

    __tablename__ = "posts"

    post_id: str = Field(primary_key=True)
    topic_key: str | None = Field(default=None, index=True)
    topic_label: str | None = None
    headline: str | None = None
    status: str = Field(default="AWAITING_APPROVAL", index=True)

    post_text: str = Field(default="")
    x_post_text: str | None = None
    facebook_post: str | None = None
    instagram_caption: str | None = None
    substack_article_json: str | None = None

    platforms_json: str = Field(default="[]")
    channel_states_json: str = Field(default="{}")
    channel_errors_json: str = Field(default="{}")
    channel_ids_json: str = Field(default="{}")
    hook_variants_json: str = Field(default="[]")
    editorial_scorecard_json: str | None = None
    editorial_score: int | None = Field(default=None, index=True)

    media_id: str | None = None
    image_url: str | None = None
    image_prompt: str | None = None
    permalink: str | None = None
    error: str | None = None

    created_at: str = Field(default_factory=utc_now_iso, index=True)
    updated_at: str = Field(default_factory=utc_now_iso)


class MediaRecord(SQLModel, table=True):
    """Locally stored cover art or user-uploaded media file metadata."""

    __tablename__ = "media"

    id: str = Field(primary_key=True)
    mime_type: str = Field(default="image/png")
    file_path: str
    width: int | None = None
    height: int | None = None
    backend: str = Field(default="upload")
    prompt: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)


class EncryptedCredentialRecord(SQLModel, table=True):
    """Single-row Fernet-encrypted social credentials blob (key='default')."""

    __tablename__ = "credentials"

    key: str = Field(primary_key=True, default="default")
    ciphertext: str = Field(default="")
    updated_at: str = Field(default_factory=utc_now_iso)


class ScheduleRecord(SQLModel, table=True):
    """Local APScheduler cron configuration (key='default')."""

    __tablename__ = "schedules"

    key: str = Field(primary_key=True, default="default")
    enabled: bool = Field(default=False)
    cron: str = Field(default="0 9 * * *")
    times_json: str = Field(default='["09:00"]')
    timezone: str = Field(default="UTC")
    active_topics_json: str = Field(default='["ai","ai_engineering","data_engineering","github"]')
    platforms_json: str = Field(default='["linkedin","twitter"]')
    posts_per_day: int = Field(default=1)
    auto_publish_enabled: bool = Field(default=False)
    auto_publish_min_score: int = Field(default=85)
    generate_cover: bool = Field(default=True)
    updated_at: str = Field(default_factory=utc_now_iso)


class CustomFeedRecord(SQLModel, table=True):
    """User-added custom HTTPS RSS/Atom/HTML feed sources."""

    __tablename__ = "custom_feeds"

    id: str = Field(primary_key=True)
    label: str
    url: str
    feed_type: str = Field(default="rss")
    topic_key: str = Field(default="ai_engineering")
    enabled: bool = Field(default=True)
    created_at: str = Field(default_factory=utc_now_iso)


class NotificationRecord(SQLModel, table=True):
    """Local activity & publishing notifications."""

    __tablename__ = "notifications"

    id: str = Field(primary_key=True)
    event_type: str = Field(default="INFO")
    title: str
    message: str
    post_id: str | None = None
    read: bool = Field(default=False, index=True)
    created_at_ms: int = Field(index=True)


class AppSettingRecord(SQLModel, table=True):
    """Local AI & studio preferences (key='default')."""

    __tablename__ = "app_settings"

    key: str = Field(primary_key=True, default="default")
    llm_fast_model: str = Field(default="llama3.1:latest")
    llm_deep_model: str = Field(default="qwen3.5:9b")
    llm_vision_model: str = Field(default="qwen3.5-fast:9b")
    cover_backend: str = Field(default="pillow")
    image_host_provider: str = Field(default="none")
    cloudinary_cloud_name: str = Field(default="")
    cloudinary_upload_preset: str = Field(default="")
    queue_alerts: bool = Field(default=True)
    publish_success_alerts: bool = Field(default=True)
    updated_at: str = Field(default_factory=utc_now_iso)


class ArticleHistoryRecord(SQLModel, table=True):
    """History of ingested RSS/arXiv/GitHub articles for Local RAG deduplication."""

    __tablename__ = "article_history"

    url_hash: str = Field(primary_key=True)
    url: str
    title: str
    topic_key: str = Field(index=True)
    post_id: str | None = None
    used_at: str = Field(default_factory=utc_now_iso, index=True)
