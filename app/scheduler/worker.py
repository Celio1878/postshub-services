"""Local APScheduler cron service for automated RSS -> RAG -> AI -> Critic -> Queue/Auto-Publish."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable
from typing import Any

import structlog
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

_log = structlog.get_logger(__name__)


class LocalScheduleManager:
    """Manages local daily APScheduler jobs synced from SQLite ScheduleRecord."""

    def __init__(self, run_pipeline_fn: Callable[[str, bool], Awaitable[dict[str, Any]]]) -> None:
        self._run_pipeline_fn = run_pipeline_fn
        self._scheduler = AsyncIOScheduler(timezone="UTC")
        self._started = False

    def start(self) -> None:
        if not self._started:
            self._scheduler.start()
            self._started = True

    def shutdown(self) -> None:
        if self._started:
            self._scheduler.shutdown(wait=False)
            self._started = False

    def list_next_runs(self) -> list[dict[str, str]]:
        if not self._started:
            return []
        jobs = self._scheduler.get_jobs()
        return [
            {
                "id": job.id,
                "next_run_time": job.next_run_time.isoformat() if job.next_run_time else "",
            }
            for job in jobs
        ]

    def sync_schedule(
        self,
        *,
        enabled: bool,
        times: list[str],
        timezone: str,
        active_topics: list[str],
    ) -> list[dict[str, str]]:
        """Replace active daily cron jobs from persisted schedule configuration."""
        if not self._started:
            return []

        for job in list(self._scheduler.get_jobs()):
            if job.id.startswith("posthub_daily_"):
                job.remove()

        if not enabled or not active_topics:
            return []

        clean_times = times[:4] if times else ["09:00"]
        topics_snapshot = list(active_topics)
        for idx, raw_time in enumerate(clean_times):
            parts = raw_time.split(":")
            hour = max(0, min(23, int(parts[0]) if parts and parts[0].isdigit() else 9))
            minute = max(0, min(59, int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0))

            async def _job(slot: int = idx, topic_pool: list[str] = topics_snapshot) -> None:
                digest = hashlib.sha256(f"{slot}:{json.dumps(topic_pool)}".encode()).hexdigest()
                topic = topic_pool[int(digest[:8], 16) % len(topic_pool)]
                try:
                    await self._run_pipeline_fn(topic, True)
                except Exception as exc:  # noqa: BLE001
                    _log.warning("scheduled_pipeline_failed", topic=topic, error=str(exc))

            try:
                trigger = CronTrigger(hour=hour, minute=minute, timezone=timezone or "UTC")
            except Exception:  # noqa: BLE001
                trigger = CronTrigger(hour=hour, minute=minute, timezone="UTC")

            self._scheduler.add_job(
                _job,
                trigger=trigger,
                id=f"posthub_daily_{idx}",
                replace_existing=True,
                misfire_grace_time=300,
            )

        return self.list_next_runs()
