"""Local cover generator supporting 0 MB Pillow studio and optional Apache-2.0 HF Diffusers.

VRAM Safety (8 GB RTX 3070):
- Before running local Diffusers (`sana_sprint` or `flux_schnell_nf4`), evicts resident Ollama models
  via `evict_ollama()` (`keep_alive: 0`).
- Uses `enable_model_cpu_offload()` and flushes `torch.cuda.empty_cache()` after generation.
"""

from __future__ import annotations

import asyncio
import gc
import importlib.util
import io
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw, ImageFont

CoverAspectRatio = Literal["16:9", "1:1", "4:5"]
CoverBackendId = Literal["pillow", "sana_sprint", "flux_schnell_nf4"]


@dataclass(frozen=True, slots=True)
class CoverTheme:
    """Color palette for deterministic Pillow typography covers and overlays."""

    id: str
    label: str
    bg_start: tuple[int, int, int]
    bg_end: tuple[int, int, int]
    accent: tuple[int, int, int]
    text: tuple[int, int, int]
    muted: tuple[int, int, int]


ASPECT_DIMENSIONS: dict[CoverAspectRatio, tuple[int, int]] = {
    "16:9": (1024, 576),
    "1:1": (1024, 1024),
    "4:5": (896, 1120),
}

COVER_THEMES: dict[str, CoverTheme] = {
    "midnight_cobalt": CoverTheme("midnight_cobalt", "Midnight Cobalt", (11, 18, 38), (30, 58, 138), (56, 189, 248), (248, 250, 252), (147, 197, 253)),
    "amber_pulse": CoverTheme("amber_pulse", "Amber Pulse", (24, 17, 11), (120, 53, 15), (245, 158, 11), (255, 251, 235), (252, 211, 77)),
    "emerald_grid": CoverTheme("emerald_grid", "Emerald Grid", (6, 26, 22), (6, 95, 70), (52, 211, 153), (236, 253, 245), (110, 231, 183)),
    "violet_editorial": CoverTheme("violet_editorial", "Violet Editorial", (20, 14, 36), (76, 29, 149), (192, 132, 252), (250, 245, 255), (221, 214, 254)),
    "slate_minimal": CoverTheme("slate_minimal", "Slate Minimal", (15, 23, 42), (30, 41, 59), (248, 250, 252), (248, 250, 252), (148, 163, 184)),
    "sunset_coral": CoverTheme("sunset_coral", "Sunset Coral", (35, 13, 20), (159, 18, 57), (251, 113, 133), (255, 241, 242), (253, 164, 175)),
}

DIFFUSERS_MODELS: dict[str, dict[str, str]] = {
    "sana_sprint": {
        "repo_id": "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers",
        "license": "Apache-2.0",
        "label": "Sana Sprint 0.6B (Fast 2-Step, ~3.5 GB VRAM)",
    },
    "flux_schnell_nf4": {
        "repo_id": "black-forest-labs/FLUX.1-schnell",
        "license": "Apache-2.0",
        "label": "FLUX.1-schnell 4-bit NF4 (High Quality 4-Step, ~6.2 GB VRAM)",
    },
}


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _wrap_text(text: str, max_chars: int = 26, max_lines: int = 4) -> list[str]:
    words = (text or "").strip().split()
    if not words:
        return ["PostHub Local Studio"]
    lines: list[str] = []
    current = ""
    for word in words:
        cand = f"{current} {word}".strip()
        if len(cand) <= max_chars:
            current = cand
        else:
            if current:
                lines.append(current)
            current = word if len(word) <= max_chars else f"{word[: max_chars - 1]}…"
            if len(lines) >= max_lines - 1:
                break
    if current and len(lines) < max_lines:
        lines.append(current)
    return lines


def _render_gradient_bg(width: int, height: int, theme: CoverTheme) -> Image.Image:
    img = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(img)
    r1, g1, b1 = theme.bg_start
    r2, g2, b2 = theme.bg_end
    for y in range(height):
        t = y / max(1, height - 1)
        color = (int(r1 + (r2 - r1) * t), int(g1 + (g2 - g1) * t), int(b1 + (b2 - b1) * t))
        draw.line([(0, y), (width, y)], fill=color)

    # Subtle architectural dot grid accent
    grid_color = (
        min(255, theme.accent[0] // 3 + theme.bg_end[0] // 2),
        min(255, theme.accent[1] // 3 + theme.bg_end[1] // 2),
        min(255, theme.accent[2] // 3 + theme.bg_end[2] // 2),
    )
    for gx in range(48, width, 64):
        for gy in range(48, height, 64):
            draw.ellipse([gx - 1, gy - 1, gx + 1, gy + 1], fill=grid_color)
    return img


def composite_editorial_overlay(
    base_img: Image.Image,
    *,
    headline: str,
    badge: str = "POSTHUB",
    subtitle: str = "@postshub · Local Studio",
    theme_id: str = "midnight_cobalt",
    scrim_alpha: int = 0,
) -> bytes:
    """Apply crisp editorial typography, topic badge, and optional dark scrim over an image."""
    theme = COVER_THEMES.get(theme_id, COVER_THEMES["midnight_cobalt"])
    rgba = base_img.convert("RGBA")
    width, height = rgba.size

    if scrim_alpha > 0:
        overlay = Image.new("RGBA", (width, height), (8, 12, 24, scrim_alpha))
        rgba = Image.alpha_composite(rgba, overlay)

    draw = ImageDraw.Draw(rgba)
    pad = max(48, width // 16)

    badge_text = (badge or "POSTHUB").strip().upper()[:28]
    badge_font = _load_font(22, bold=True)
    pill_w = min(width - pad * 2, max(160, len(badge_text) * 16 + 44))
    draw.rounded_rectangle(
        [pad, pad, pad + pill_w, pad + 46],
        radius=23,
        fill=(theme.accent[0], theme.accent[1], theme.accent[2], 64),
        outline=(theme.accent[0], theme.accent[1], theme.accent[2], 180),
        width=2,
    )
    draw.text((pad + 22, pad + 11), badge_text, fill=(*theme.accent, 255), font=badge_font)

    title_font = _load_font(54 if width >= 1000 else 46, bold=True)
    lines = _wrap_text(headline, max_chars=24 if width < 960 else 28, max_lines=4)
    y = int(height * 0.40)
    for line in lines:
        draw.text((pad, y), line, fill=(*theme.text, 255), font=title_font)
        y += 68

    sub_font = _load_font(24, bold=False)
    draw.text((pad, height - pad - 24), (subtitle or "")[:54], fill=(*theme.muted, 255), font=sub_font)

    buf = io.BytesIO()
    rgba.convert("RGB").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def render_pillow_cover(
    *,
    headline: str,
    badge: str = "POSTHUB",
    subtitle: str = "@postshub · Local Studio",
    theme_id: str = "midnight_cobalt",
    aspect_ratio: CoverAspectRatio = "16:9",
) -> bytes:
    """Render an instant 0 MB editorial cover PNG via Pillow."""
    theme = COVER_THEMES.get(theme_id, COVER_THEMES["midnight_cobalt"])
    width, height = ASPECT_DIMENSIONS[aspect_ratio]
    bg = _render_gradient_bg(width, height, theme)
    return composite_editorial_overlay(
        bg,
        headline=headline,
        badge=badge,
        subtitle=subtitle,
        theme_id=theme_id,
        scrim_alpha=0,
    )


def detect_cover_backends() -> dict[str, Any]:
    """Inspect installed optional AI packages and CUDA availability without importing torch eagerly."""
    diffusers_installed = importlib.util.find_spec("diffusers") is not None
    torch_installed = importlib.util.find_spec("torch") is not None
    bnb_installed = importlib.util.find_spec("bitsandbytes") is not None
    cuda_available = False
    if torch_installed:
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
        except Exception:  # noqa: BLE001
            cuda_available = False

    return {
        "pillow": {"available": True, "license": "Apache-2.0", "label": "Local Pillow Cover Studio (0 MB)"},
        "sana_sprint": {
            "available": diffusers_installed and torch_installed,
            "cuda_ready": cuda_available,
            **DIFFUSERS_MODELS["sana_sprint"],
        },
        "flux_schnell_nf4": {
            "available": diffusers_installed and torch_installed and bnb_installed,
            "cuda_ready": cuda_available,
            **DIFFUSERS_MODELS["flux_schnell_nf4"],
        },
    }


def _run_diffusers_sync(
    *,
    backend: Literal["sana_sprint", "flux_schnell_nf4"],
    prompt: str,
    width: int,
    height: int,
    hf_home: Path,
) -> Image.Image:
    resolved_home = hf_home.resolve()
    hub_cache = resolved_home / "hub"
    os.environ["HF_HOME"] = str(resolved_home)
    os.environ["HF_HUB_CACHE"] = str(hub_cache)
    hub_cache.mkdir(parents=True, exist_ok=True)

    import torch

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    pipe: Any = None
    try:
        if backend == "sana_sprint":
            from diffusers import SanaSprintPipeline

            pipe = SanaSprintPipeline.from_pretrained(
                DIFFUSERS_MODELS["sana_sprint"]["repo_id"],
                torch_dtype=dtype,
                cache_dir=str(hub_cache),
            )
            if torch.cuda.is_available():
                pipe.enable_model_cpu_offload()
            result = pipe(
                prompt=prompt,
                height=height,
                width=width,
                num_inference_steps=2,
                guidance_scale=4.5,
            )
            sana_img: Image.Image = result.images[0]
            return sana_img

        from diffusers import BitsAndBytesConfig, FluxPipeline, FluxTransformer2DModel

        quant_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
        transformer = FluxTransformer2DModel.from_pretrained(
            DIFFUSERS_MODELS["flux_schnell_nf4"]["repo_id"],
            subfolder="transformer",
            quantization_config=quant_cfg,
            torch_dtype=dtype,
            cache_dir=str(hub_cache),
        )
        pipe = FluxPipeline.from_pretrained(
            DIFFUSERS_MODELS["flux_schnell_nf4"]["repo_id"],
            transformer=transformer,
            torch_dtype=dtype,
            cache_dir=str(hub_cache),
        )
        if torch.cuda.is_available():
            pipe.enable_model_cpu_offload()
        result = pipe(
            prompt=prompt,
            height=height,
            width=width,
            num_inference_steps=4,
            guidance_scale=0.0,
            max_sequence_length=256,
        )
        flux_img: Image.Image = result.images[0]
        return flux_img
    finally:
        if pipe is not None:
            del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class LocalCoverGenerator:
    """Generates cover art locally via Pillow or optional Apache-2.0 HF Diffusers with VRAM handoff."""

    def __init__(
        self,
        *,
        hf_home: Path,
        evict_ollama: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self._hf_home = hf_home
        self._evict_ollama = evict_ollama
        self._gpu_lock = asyncio.Lock()

    async def generate(
        self,
        *,
        backend: CoverBackendId = "pillow",
        headline: str = "",
        prompt: str = "",
        badge: str = "POSTHUB",
        subtitle: str = "@postshub · Local Studio",
        theme_id: str = "midnight_cobalt",
        aspect_ratio: CoverAspectRatio = "16:9",
        overlay_text: bool = True,
    ) -> tuple[bytes, str, int, int]:
        """Generate PNG cover bytes; falls back cleanly to Pillow if Diffusers extras are absent."""
        width, height = ASPECT_DIMENSIONS[aspect_ratio]
        if backend == "pillow":
            png = render_pillow_cover(
                headline=headline or prompt or "PostHub Studio",
                badge=badge,
                subtitle=subtitle,
                theme_id=theme_id,
                aspect_ratio=aspect_ratio,
            )
            return png, "pillow", width, height

        backends = detect_cover_backends()
        if not backends.get(backend, {}).get("available"):
            png = render_pillow_cover(
                headline=headline or prompt or "PostHub Studio",
                badge=badge,
                subtitle=subtitle,
                theme_id=theme_id,
                aspect_ratio=aspect_ratio,
            )
            return png, "pillow_fallback", width, height

        async with self._gpu_lock:
            if self._evict_ollama is not None:
                await self._evict_ollama()
            img = await asyncio.to_thread(
                _run_diffusers_sync,
                backend=backend,
                prompt=prompt or headline or "Clean modern minimalist editorial technology illustration, no text",
                width=width,
                height=height,
                hf_home=self._hf_home,
            )

        if overlay_text and headline.strip():
            png = composite_editorial_overlay(
                img,
                headline=headline,
                badge=badge,
                subtitle=subtitle,
                theme_id=theme_id,
                scrim_alpha=125,
            )
            return png, f"{backend}+overlay", width, height

        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG", optimize=True)
        return buf.getvalue(), backend, width, height
