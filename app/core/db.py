"""SQLite WAL engine management, pragma hooks, and database health helpers."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, event, text
from sqlmodel import Session, SQLModel, create_engine

from app.core.config import Settings, get_settings


def ensure_secure_data_dir(data_dir: Path) -> None:
    """Ensure local data directory exists with owner-only 0700 permissions on POSIX."""
    data_dir.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        try:
            data_dir.chmod(0o700)
        except OSError:
            pass


def _is_sqlite_url(url: str) -> bool:
    return url.startswith("sqlite:")


def create_db_engine(settings: Settings | None = None) -> Engine:
    """Build SQLAlchemy/SQLModel engine with SQLite WAL connect hooks."""
    cfg = settings or get_settings()
    url = cfg.effective_database_url
    connect_args: dict[str, Any] = {}
    if _is_sqlite_url(url):
        if ":memory:" not in url:
            ensure_secure_data_dir(cfg.data_dir)
        connect_args = {"check_same_thread": False, "timeout": 5.0}

    engine = create_engine(url, connect_args=connect_args, pool_pre_ping=True)

    if _is_sqlite_url(url):

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection: Any, _connection_record: Any) -> None:
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.execute("PRAGMA busy_timeout=5000")
                cursor.execute("PRAGMA synchronous=NORMAL")
            finally:
                cursor.close()

    return engine


def init_db(engine: Engine) -> None:
    """Create all SQLModel tables and tighten SQLite file permissions."""
    import app.db.models  # noqa: F401

    SQLModel.metadata.create_all(engine)
    url_str = str(engine.url)
    if _is_sqlite_url(url_str) and ":memory:" not in url_str and os.name == "posix":
        db_path = Path(url_str.removeprefix("sqlite:///"))
        if db_path.is_file():
            try:
                os.chmod(db_path, 0o600)
            except OSError:
                pass


def get_session_iter(engine: Engine) -> Iterator[Session]:
    """Yield a managed SQLModel session."""
    with Session(engine) as session:
        yield session


def check_db_integrity(engine: Engine) -> tuple[bool, str]:
    """Run SQLite PRAGMA integrity_check."""
    try:
        with engine.connect() as conn:
            if _is_sqlite_url(str(engine.url)):
                row = conn.execute(text("PRAGMA integrity_check")).scalar()
                ok = str(row).lower() == "ok"
                mode = str(conn.execute(text("PRAGMA journal_mode")).scalar())
                return ok, f"sqlite:{mode}:{row}"
            conn.execute(text("SELECT 1"))
            return True, "sql:ok"
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)
