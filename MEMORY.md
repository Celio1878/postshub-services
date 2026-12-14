# MEMORY.md — PostHub Services (Pointer Stub)

> **Canonical Project Memory:** [`posts/MEMORY.md`](../MEMORY.md)
> **Ecosystem Memory:** [`docs/memory/ECOSYSTEM_MEMORY.md`](../../docs/memory/ECOSYSTEM_MEMORY.md)
> **Ecosystem Anti-Patterns:** [`docs/memory/PITFALLS_AND_ANTI_PATTERNS.md`](../../docs/memory/PITFALLS_AND_ANTI_PATTERNS.md)

This directory (`posts/services/`) houses PostHub's **Local-First FastAPI + SQLite WAL Desktop Orchestrator** (`http://127.0.0.1:8010`, Apache-2.0, modeled on `speakon/services/`).

- **Start Locally:** `uv run posthub serve` (loopback `127.0.0.1:8010`)
- **Local QA:** `uv run ruff check . && uv run mypy app && uv run pytest -m "not gpu" -v`
- **GPU Verification:** `uv run pytest -m gpu -v`
- **OpenAPI Export:** `uv run posthub export-openapi`
- All active architecture decisions, pitfalls, and execution logs are maintained centrally in [`../MEMORY.md`](../MEMORY.md).
