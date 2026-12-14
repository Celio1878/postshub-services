"""FastAPI application factory for PostHub Local-First Desktop Orchestrator."""

from __future__ import annotations

import os
import shutil
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.api.router import router as api_router
from app.core.config import Settings, get_settings
from app.core.crypto import LocalSecretVault
from app.core.db import check_db_integrity, create_db_engine, ensure_secure_data_dir, init_db
from app.core.logging import configure_logging
from app.core.middleware import PrivateNetworkAccessMiddleware, RequestIDMiddleware, StrictOriginMiddleware
from app.core.resilience import ProviderError
from app.covers.generator import LocalCoverGenerator
from app.llm import LLMProvider
from app.llm.ollama import OllamaLLMProvider
from app.scheduler.worker import LocalScheduleManager
from app.services.orchestrator import PostHubService


class HealthResponse(BaseModel):
    """Liveness probe response."""

    status: str
    service: str
    version: str


class ReadyResponse(BaseModel):
    """Readiness diagnostics across SQLite WAL, Ollama, GPU VRAM, Cover backends, Scheduler, and disk."""

    status: str
    sqlite: dict[str, Any]
    ollama: dict[str, Any]
    gpu: dict[str, Any]
    covers: dict[str, Any]
    scheduler: dict[str, Any]
    disk_free_gb: float


def _probe_gpu() -> dict[str, Any]:
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            name = pynvml.nvmlDeviceGetName(handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return {
                "available": True,
                "name": name.decode() if isinstance(name, bytes) else str(name),
                "used_gb": round(float(mem.used) / (1024**3), 3),
                "total_gb": round(float(mem.total) / (1024**3), 3),
            }
        finally:
            pynvml.nvmlShutdown()
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "detail": str(exc)}


def create_app(
    settings: Settings | None = None,
    *,
    llm_provider: LLMProvider | None = None,
    http_client: httpx.AsyncClient | None = None,
    enable_scheduler: bool | None = None,
) -> FastAPI:
    """Create and configure the PostHub Local-First FastAPI application."""
    cfg = settings or get_settings()
    configure_logging()
    ensure_secure_data_dir(cfg.data_dir)
    resolved_hf = cfg.hf_home.resolve()
    os.environ["HF_HOME"] = str(resolved_hf)
    os.environ["HF_HUB_CACHE"] = str(resolved_hf / "hub")

    engine = create_db_engine(cfg)
    init_db(engine)

    vault = LocalSecretVault(cfg.data_dir, explicit_key=cfg.master_key, use_keyring=cfg.use_os_keyring)
    active_llm: LLMProvider = llm_provider or OllamaLLMProvider(cfg)
    cover_generator = LocalCoverGenerator(
        hf_home=cfg.hf_home,
        evict_ollama=active_llm.evict_models,
    )
    service = PostHubService(
        engine=engine,
        settings=cfg,
        vault=vault,
        llm=active_llm,
        cover_generator=cover_generator,
        http_client=http_client,
    )

    async def _run_scheduled(topic: str, from_scheduler: bool) -> dict[str, Any]:
        return await service.trigger_pipeline(topic, from_scheduler=from_scheduler)

    scheduler = LocalScheduleManager(_run_scheduled)
    use_scheduler = cfg.enable_scheduler if enable_scheduler is None else enable_scheduler

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if use_scheduler:
            scheduler.start()
            sched_cfg = service.get_schedule()
            scheduler.sync_schedule(
                enabled=bool(sched_cfg["enabled"]),
                times=list(sched_cfg["times"]),
                timezone=str(sched_cfg["timezone"]),
                active_topics=list(sched_cfg["active_topics"]),
            )
        try:
            yield
        finally:
            if use_scheduler:
                scheduler.shutdown()
            await active_llm.aclose()
            engine.dispose()

    application = FastAPI(
        title=cfg.app_name,
        version=cfg.version,
        description="Local-first FastAPI + SQLite WAL desktop orchestrator for PostHub (loopback 127.0.0.1:8010).",
        lifespan=lifespan,
    )

    application.state.settings = cfg
    application.state.engine = engine
    application.state.vault = vault
    application.state.llm_provider = active_llm
    application.state.service = service
    application.state.scheduler = scheduler

    @application.exception_handler(ProviderError)
    @application.exception_handler(httpx.HTTPError)
    @application.exception_handler(TimeoutError)
    async def _provider_unavailable_handler(_request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"detail": str(exc), "error_code": "provider_unavailable"},
        )

    # Starlette executes add_middleware in reverse order:
    # RequestIDMiddleware -> PrivateNetworkAccessMiddleware -> CORSMiddleware -> routes.
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_private_network=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-ID"],
    )
    application.add_middleware(PrivateNetworkAccessMiddleware, allowed_origins=cfg.cors_origins)
    application.add_middleware(StrictOriginMiddleware, allowed_origins=cfg.cors_origins)
    application.add_middleware(RequestIDMiddleware)

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        return HealthResponse(status="ok", service="posthub-services", version=cfg.version)

    @application.get("/health/ready", response_model=ReadyResponse, tags=["system"])
    async def health_ready(request: Request) -> JSONResponse:
        db_ok, db_detail = check_db_integrity(request.app.state.engine)
        ollama_status: dict[str, Any] = {"available": False, "models": []}
        try:
            models = await request.app.state.llm_provider.list_models()
            ollama_status = {
                "available": any(m.available for m in models),
                "models": [m.model_dump() for m in models],
            }
        except Exception as exc:  # noqa: BLE001
            ollama_status = {"available": False, "detail": str(exc), "models": []}

        disk_usage = shutil.disk_usage(cfg.data_dir)
        disk_free_gb = round(disk_usage.free / (1024**3), 2)
        payload = ReadyResponse(
            status="ready" if (db_ok and ollama_status["available"]) else ("degraded" if db_ok else "error"),
            sqlite={"ok": db_ok, "detail": db_detail},
            ollama=ollama_status,
            gpu=_probe_gpu(),
            covers=request.app.state.service.cover_backends_info(),
            scheduler={"next_runs": request.app.state.scheduler.list_next_runs()},
            disk_free_gb=disk_free_gb,
        )
        return JSONResponse(status_code=200 if db_ok else 503, content=payload.model_dump())

    application.include_router(api_router)
    return application


app = create_app()
