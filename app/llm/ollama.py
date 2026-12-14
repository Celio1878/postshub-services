"""Async Ollama LLM + Vision + Embedding adapter with trust_env=False and JSON schema repair."""

from __future__ import annotations

import json
import re
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.core.resilience import CircuitBreaker, run_with_resilience
from app.llm import ChatMessage, ModelInfo

TModel = TypeVar("TModel", bound=BaseModel)

_VISION_MODEL_HINTS = ("qwen3.5", "qwen2.5vl", "qwen2-vl", "llava", "minicpm-v", "gemma3", "llama3.2-vision", "moondream")


def _extract_json_block(raw: str) -> str:
    """Strip markdown code fences or leading/trailing prose around a JSON object."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(line for line in lines if not line.strip().startswith("```")).strip()
    if not cleaned.startswith("{"):
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if match:
            cleaned = match.group(0)
    return cleaned


def _parse_json_model[M: BaseModel](raw: str, model_cls: type[M]) -> M | None:
    cleaned = _extract_json_block(raw)
    try:
        return model_cls.model_validate_json(cleaned)
    except Exception:  # noqa: BLE001
        return None


class OllamaLLMProvider:
    """Async Ollama adapter with trust_env=False, explicit think flag, vision support, and repair retry."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: httpx.AsyncClient | None = None,
        timeout_sec: float | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._timeout_sec = timeout_sec if timeout_sec is not None else self._settings.llm_timeout_sec
        self._breaker = CircuitBreaker("llm:ollama")
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=self._settings.ollama_url.rstrip("/"),
            timeout=self._timeout_sec,
            trust_env=False,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _role_map(self) -> dict[str, str]:
        mapping: dict[str, str] = {
            self._settings.llm_fast_model: "fast",
            self._settings.llm_deep_model: "deep",
            self._settings.llm_alt_model: "alt",
        }
        if self._settings.llm_vision_model and self._settings.llm_vision_model not in mapping:
            mapping[self._settings.llm_vision_model] = "vision"
        return mapping

    async def list_models(self) -> list[ModelInfo]:
        """Query host Ollama /api/tags without triggering any model pulls."""

        async def _fetch() -> dict[str, Any]:
            resp = await self._client.get("/api/tags")
            resp.raise_for_status()
            data: dict[str, Any] = resp.json()
            return data

        payload = await run_with_resilience(_fetch, breaker=self._breaker, timeout_sec=10.0, max_attempts=2)
        role_map = self._role_map()
        models: list[ModelInfo] = []
        seen: set[str] = set()
        for entry in payload.get("models", []):
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name", "")).strip()
            if not name:
                continue
            seen.add(name)
            raw_size = entry.get("size")
            lower = name.lower()
            supports_vision = any(h in lower for h in _VISION_MODEL_HINTS)
            models.append(
                ModelInfo(
                    name=name,
                    role=role_map.get(name),
                    size_bytes=int(raw_size) if isinstance(raw_size, int) else None,
                    available=True,
                    supports_vision=supports_vision,
                )
            )
        for configured_name, role in role_map.items():
            if configured_name and configured_name not in seen:
                lower = configured_name.lower()
                models.append(
                    ModelInfo(
                        name=configured_name,
                        role=role,
                        size_bytes=None,
                        available=False,
                        supports_vision=any(h in lower for h in _VISION_MODEL_HINTS),
                    )
                )
        return models

    async def evict_models(self, models: list[str] | None = None) -> None:
        """Unload Ollama models from GPU VRAM (`keep_alive: 0`) before local Diffusers rendering."""
        targets = models or list(
            dict.fromkeys(
                m
                for m in (
                    self._settings.llm_fast_model,
                    self._settings.llm_deep_model,
                    self._settings.llm_alt_model,
                    self._settings.llm_vision_model,
                )
                if m
            )
        )
        for model_name in targets:
            try:
                await self._client.post(
                    "/api/generate",
                    json={"model": model_name, "prompt": "", "keep_alive": 0, "stream": False},
                    timeout=10.0,
                )
            except Exception:  # noqa: BLE001
                continue

    async def _raw_chat(
        self,
        messages: list[ChatMessage],
        *,
        model: str,
        think: bool,
        schema: dict[str, Any],
        num_predict: int,
        temperature: float,
    ) -> str:
        serialized_messages: list[dict[str, Any]] = []
        for msg in messages:
            item: dict[str, Any] = {"role": msg.role, "content": msg.content}
            if msg.images:
                item["images"] = msg.images
            serialized_messages.append(item)

        body: dict[str, Any] = {
            "model": model,
            "messages": serialized_messages,
            "stream": False,
            "format": schema,
            "options": {
                "num_ctx": 4096,
                "temperature": temperature,
                "num_predict": num_predict,
            },
        }
        if "qwen" in model.lower():
            body["think"] = think

        async def _call() -> str:
            resp = await self._client.post("/api/chat", json=body)
            resp.raise_for_status()
            payload = resp.json()
            message = payload.get("message", {})
            return str(message.get("content", "")).strip()

        return await run_with_resilience(_call, breaker=self._breaker, timeout_sec=self._timeout_sec, max_attempts=2)

    async def chat_json(
        self,
        messages: list[ChatMessage],
        response_model: type[TModel],
        *,
        model: str | None = None,
        think: bool = False,
        num_predict: int = 800,
        temperature: float = 0.5,
    ) -> TModel:
        """Send structured JSON prompt to Ollama with Pydantic schema validation and 1 repair retry."""
        selected_model = model or self._settings.llm_deep_model
        schema = response_model.model_json_schema()
        raw = await self._raw_chat(
            messages,
            model=selected_model,
            think=think,
            schema=schema,
            num_predict=num_predict,
            temperature=temperature,
        )
        parsed = _parse_json_model(raw, response_model)
        if parsed is None:
            repair_messages = [
                ChatMessage(
                    role="system",
                    content=(
                        "Convert the text below into a single valid JSON object strictly matching this JSON Schema: "
                        f"{json.dumps(schema)}"
                    ),
                ),
                ChatMessage(role="user", content=raw[:4000]),
            ]
            repaired_raw = await self._raw_chat(
                repair_messages,
                model=self._settings.llm_fast_model or selected_model,
                think=False,
                schema=schema,
                num_predict=max(num_predict, 900),
                temperature=0.1,
            )
            parsed = _parse_json_model(repaired_raw, response_model)
            if parsed is None:
                raise ValueError(f"Ollama returned invalid JSON for {response_model.__name__}")
        return parsed

    async def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]] | None:
        """Compute local embeddings via Ollama /api/embed if an embed model is configured."""
        embed_model = (model or self._settings.llm_embed_model or "").strip()
        if not embed_model or not texts:
            return None
        try:
            resp = await self._client.post(
                "/api/embed",
                json={"model": embed_model, "input": texts},
                timeout=30.0,
            )
            if not resp.is_success:
                return None
            payload = resp.json()
            embeddings = payload.get("embeddings")
            if isinstance(embeddings, list) and len(embeddings) == len(texts):
                return [[float(x) for x in vec] for vec in embeddings]
        except Exception:  # noqa: BLE001
            return None
        return None
