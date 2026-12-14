# PostHub Services — Local-First Desktop Orchestrator

> **100% free, Apache-2.0 open-source, login-free, local-first** FastAPI + SQLite WAL desktop orchestrator for [PostHub](https://aldeon.app/postshub).  
> Modeled on the [SpeakOn](https://aldeon.app/speakon) loopback architecture — zero cloud databases, zero AWS Lambdas, zero paid AI APIs, and zero social tokens ever leaving your machine.

## Architecture Highlights

- **Strict Loopback Gateway (`http://127.0.0.1:8010`):** Serves the zero-cloud `aldeon.app/postshub` web console directly over loopback with `PrivateNetworkAccessMiddleware` and origin-allowlisted CORS.
- **Two-Lane Local Ollama Routing (`trust_env=False`, zero unsolicited pulls):**
  - **Fast lane (`llama3.1:latest`):** instant refinements, A/B hooks, image prompts, and targeted critic repairs.
  - **Deep lane (`qwen3.5:9b` / `qwen3.5-fast:9b`):** grounded per-platform structured JSON-Schema drafting (LinkedIn, X, Facebook, Instagram, Substack HTML) with explicit `think` control and automatic JSON repair retry.
  - **Vision-to-Post (`qwen3.5-fast:9b` / `qwen3.5:9b` native CLIP vision):** drop screenshots, diagrams, or photos to auto-generate accessible alt-text, Instagram captions, and LinkedIn technical breakdowns.
- **Hybrid Editorial Critic & A/B Hook Variants:** Deterministic 0–100 Editorial Scorecard (corporate cliché ban-list, 2-line readability scan, platform char budgets, specific CTA check, Substack HTML sanitization) + 1 targeted LLM repair pass on failing channels + 3 distinct hook variants (`curiosity`, `contrarian`, `data_driven`).
- **Local RAG & Creator Voice Memory:** Zero-dependency BM25 + 3-gram hybrid retrieval (with optional local Ollama embeddings) deduplicating previously covered RSS/arXiv/GitHub articles and injecting top-3 past posts as style exemplars.
- **Local AI Cover Studio (`Pillow` + optional Apache-2.0 HF Diffusers):** Instant 0 MB Pillow typography covers built in, plus optional local GPU `FLUX.1-schnell` (4-bit NF4) and `Sana_Sprint` (`uv sync --extra ai`) with automatic Ollama VRAM handoff (`keep_alive: 0` → `torch.cuda.empty_cache()`).
- **Fernet-Encrypted Credentials & APScheduler Cron:** All LinkedIn, X, Meta, and Substack tokens/cookies are encrypted at rest in SQLite WAL using an owner-only `0600` local master key. Scheduled runs default safely to `AWAITING_APPROVAL` with an opt-in Editorial Score auto-publish threshold.

## Quick Start

```bash
# 1. Install CPU core (FastAPI, SQLite WAL, Ollama client, Pillow covers, RAG, Editorial Critic)
uv sync --extra dev

# 2. (Optional) Enable local GPU Hugging Face Diffusers (FLUX.1-schnell NF4 / Sana_Sprint)
uv sync --extra ai

# 3. Start the local orchestrator on 127.0.0.1:8010
uv run posthub serve

# 4. Run tests & linters
uv run pytest -v
uv run ruff check .
uv run mypy app
```

## License

Licensed under the [Apache License, Version 2.0](./LICENSE).
