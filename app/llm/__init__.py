"""Local LLM provider interfaces and schemas."""

from __future__ import annotations

from typing import Literal, Protocol, TypeVar

from pydantic import BaseModel

TModel = TypeVar("TModel", bound=BaseModel)


class ChatMessage(BaseModel):
    """Single chat message passed to an LLM."""

    role: Literal["system", "user", "assistant"]
    content: str
    images: list[str] | None = None


class ModelInfo(BaseModel):
    """Locally available Ollama model descriptor."""

    name: str
    role: str | None = None
    size_bytes: int | None = None
    available: bool = True
    supports_vision: bool = False


class LLMProvider(Protocol):
    """Protocol for async local LLM providers."""

    async def list_models(self) -> list[ModelInfo]:
        """List locally available models without pulling."""
        ...

    async def evict_models(self, models: list[str] | None = None) -> None:
        """Unload resident GPU models (`keep_alive=0`) before local diffusion."""
        ...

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
        """Generate structured JSON validated against `response_model`."""
        ...

    async def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]] | None:
        """Return optional embeddings for semantic RAG blending."""
        ...

    async def aclose(self) -> None:
        """Release underlying HTTP resources."""
        ...
