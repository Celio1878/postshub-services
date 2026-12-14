"""Live GPU/Ollama integration smoke test (run via `uv run pytest -m gpu -v`)."""

from __future__ import annotations

import base64

import pytest

from app.ai.pipeline import ContentGenerationPipeline
from app.core.config import Settings
from app.covers.generator import render_pillow_cover
from app.llm.ollama import OllamaLLMProvider


@pytest.mark.gpu
@pytest.mark.asyncio
async def test_live_ollama_fast_deep_and_vision() -> None:
    cfg = Settings(llm_timeout_sec=120.0)
    llm = OllamaLLMProvider(cfg)
    try:
        models = await llm.list_models()
        available = {m.name for m in models if m.available}
        assert "llama3.1:latest" in available, f"Expected llama3.1:latest in {available}"

        pipeline = ContentGenerationPipeline(llm=llm, settings=cfg)
        bundle = await pipeline.generate_omnichannel(
            prompt="Moving from cloud Lambda relays to a local FastAPI SQLite WAL orchestrator cut latency and cost to zero.",
            platforms=["linkedin", "twitter"],
            topic="AI Engineering",
            deep_model="qwen3.5-fast:9b" if "qwen3.5-fast:9b" in available else "llama3.1:latest",
            fast_model="llama3.1:latest",
            include_hooks=True,
        )
        assert bundle.platforms["linkedin"]
        assert len(bundle.platforms["twitter"]) <= 280
        assert bundle.scorecard.overall_score >= 70
        assert len(bundle.hook_variants) == 3

        if "qwen3.5-fast:9b" in available:
            png = render_pillow_cover(headline="Zero Cloud Local AI", badge="POSTHUB", aspect_ratio="16:9")
            vis = await pipeline.analyze_image_for_post(
                image_base64=base64.b64encode(png).decode("ascii"),
                user_hint="Cover graphic for a local-first AI release",
                vision_model="qwen3.5-fast:9b",
            )
            assert vis.alt_text
            assert vis.linkedin_draft
            assert len(vis.twitter_draft) <= 280
    finally:
        await llm.aclose()
