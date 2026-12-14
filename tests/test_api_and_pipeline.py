"""End-to-end FastAPI tests for PostHub Local Orchestrator with deterministic stub LLM."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import TypeVar

from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.ai.pipeline import VisionPostAnalysis, _HooksDraft, _ImagePromptDraft, _SinglePlatformDraft, _SubstackDraft
from app.core.config import Settings
from app.llm import ChatMessage, ModelInfo
from app.main import create_app

TModel = TypeVar("TModel", bound=BaseModel)


class StubLLMProvider:
    """Deterministic stub LLM that verifies article summary injection and triggers Critic self-repair."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.evict_count = 0
        self._linkedin_attempts = 0

    async def list_models(self) -> list[ModelInfo]:
        return [
            ModelInfo(name="llama3.1:latest", role="fast", size_bytes=4_900_000_000, available=True),
            ModelInfo(name="qwen3.5:9b", role="deep", size_bytes=6_600_000_000, available=True, supports_vision=True),
        ]

    async def evict_models(self, models: list[str] | None = None) -> None:
        self.evict_count += 1

    async def embed(self, texts: list[str], *, model: str | None = None) -> list[list[float]] | None:
        return None

    async def aclose(self) -> None:
        return None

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
        self.calls.append({"model": model, "schema": response_model.__name__, "user": messages[-1].content, "images": messages[-1].images})
        if response_model is _HooksDraft:
            return response_model.model_validate(
                {
                    "curiosity": "Why did dropping cloud Lambdas make our AI copy 2x more accurate?",
                    "contrarian": "Stop cramming 5 social platforms into one 900-token LLM call.",
                    "data_driven": "0.00 USD/month and 92/100 editorial scores on an 8 GB GPU.",
                }
            )
        if response_model is _ImagePromptDraft:
            return response_model.model_validate({"prompt": "Minimalist isometric cobalt glass architecture studio, clean light, no text"})
        if response_model is VisionPostAnalysis:
            return response_model.model_validate(
                {
                    "alt_text": "Architecture diagram showing local Ollama routing to FastAPI SQLite WAL.",
                    "visual_summary": "Local-first architecture diagram with zero cloud dependencies.",
                    "key_takeaways": ["Zero cloud relays", "Fernet encrypted SQLite WAL"],
                    "instagram_caption": "Local AI without cloud bills.\n\n#LocalAI #Ollama #FastAPI #SQLite #OpenSource #DevTools #AIEngineering #Privacy",
                    "linkedin_draft": "Local-first architecture removes cloud relays completely.\n\n🔹 SQLite WAL + Fernet keys keep tokens on disk.\n\nHow are you isolating API keys in your local tools?\n\n#LocalAI #AIEngineering #Privacy",
                    "twitter_draft": "Zero cloud relays: FastAPI + SQLite WAL + Ollama on 127.0.0.1. #LocalAI #Ollama",
                    "suggested_hashtags": ["#LocalAI", "#Ollama", "#FastAPI"],
                }
            )
        if response_model is _SubstackDraft:
            return response_model.model_validate(
                {
                    "title": "Engineering Zero-Cloud Multi-Platform AI",
                    "subtitle": "Per-channel JSON schemas and hybrid critic loops on an 8 GB GPU",
                    "body_html": (
                        "<h2>Why Single-Shot Prompts Fail</h2>"
                        "<p>Packing five social formats into 900 tokens degrades both LinkedIn hooks and Substack depth. "
                        "Separating channel passes lets each network respect its exact formatting rules and character budget "
                        "without sacrificing factual precision from the source articles.</p>"
                        "<h2>Hybrid Editorial Critic Loops</h2>"
                        "<p>Running a deterministic ban-list and readability linter before triggering a targeted fast-lane "
                        "rewrite keeps warm latency low while guaranteeing publication-grade consistency across every draft.</p>"
                    ),
                }
            )
        if response_model is _SinglePlatformDraft:
            sys_txt = messages[0].content.lower()
            if "fixing specific rule violations" in sys_txt:
                return response_model.model_validate(
                    {
                        "content": (
                            "Local 9B models outperform rushed cloud prompts when each channel gets its own schema.\n\n"
                            "🔹 Per-platform budgets prevent truncation.\n"
                            "🔹 Deterministic critics catch clichés before publishing.\n\n"
                            "Which guardrail improved your local LLM reliability the most?\n\n"
                            "#LocalAI #AIEngineering #Ollama #OpenSource"
                        )
                    }
                )
            if "linkedin" in sys_txt:
                self._linkedin_attempts += 1
                # Intentionally inject a banned cliché on the 1st pass to verify Critic self-repair!
                return response_model.model_validate(
                    {"content": "Thrilled to share a deep dive into local AI models."}
                )
            if "twitter" in sys_txt:
                return response_model.model_validate(
                    {"content": "Per-channel JSON schemas + local Qwen3.5 9B cut cloud AI bills to $0. #LocalAI #Ollama"}
                )
            return response_model.model_validate(
                {"content": "Concrete local engineering update.\n\n#LocalAI #AIEngineering #DevTools #Ollama #OpenSource"}
            )
        raise AssertionError(f"Unhandled schema {response_model}")


def _make_client(tmp_path: Path) -> tuple[TestClient, StubLLMProvider]:
    stub = StubLLMProvider()
    cfg = Settings(
        data_dir=tmp_path / "data",
        hf_home=tmp_path / "hf_cache",
        enable_scheduler=False,
    )
    app = create_app(cfg, llm_provider=stub, enable_scheduler=False)
    return TestClient(app), stub


def test_health_ready_and_pna_middleware(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)
    with client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["service"] == "posthub-services"

        ready = client.get("/health/ready")
        assert ready.status_code == 200
        body = ready.json()
        assert body["status"] == "ready"
        assert body["sqlite"]["ok"] is True
        assert body["ollama"]["available"] is True

        # Allowlisted origin gets PNA header
        ok_preflight = client.options(
            "/health",
            headers={
                "Origin": "https://aldeon.app",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Private-Network": "true",
            },
        )
        assert ok_preflight.headers.get("access-control-allow-private-network") == "true"

        # Disallowed origin MUST NOT receive PNA header
        bad_preflight = client.options(
            "/health",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Private-Network": "true",
            },
        )
        assert "access-control-allow-private-network" not in bad_preflight.headers


def test_ai_generate_uses_article_summaries_and_critic_self_repair(tmp_path: Path) -> None:
    client, stub = _make_client(tmp_path)
    with client:
        resp = client.post(
            "/api/ai/generate",
            json={
                "prompt": "Write about our local-first migration",
                "topic": "AI Engineering",
                "platforms": ["linkedin", "twitter", "substack"],
                "articles": [
                    {
                        "title": "Quantized Local Models",
                        "link": "https://example.com/q",
                        "summary": "UNIQUE_SUMMARY_MARKER_42 explains VRAM eviction.",
                    }
                ],
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "linkedin" in data["repaired_platforms"]
        assert "thrilled to share" not in data["platforms"]["linkedin"].lower()
        assert data["scorecard"]["overall_score"] >= 85
        assert len(data["hook_variants"]) == 3
        assert data["substack_article"]["title"] == "Engineering Zero-Cloud Multi-Platform AI"
        # Verify full summary was actually passed to the LLM prompt!
        assert any("UNIQUE_SUMMARY_MARKER_42" in str(c["user"]) for c in stub.calls)


def test_vision_cover_credentials_schedule_and_backup(tmp_path: Path) -> None:
    client, stub = _make_client(tmp_path)
    with client:
        # 1. Cover generation (0 MB Pillow) + media fetch
        cov = client.post(
            "/api/covers/generate",
            json={"headline": "Local-First Publishing", "badge": "AI", "aspect_ratio": "16:9", "backend": "pillow"},
        )
        assert cov.status_code == 200
        cov_data = cov.json()
        assert cov_data["backend"] == "pillow"
        media_resp = client.get(cov_data["image_url"])
        assert media_resp.status_code == 200
        assert media_resp.content.startswith(b"\x89PNG\r\n\x1a\n")

        # 2. Vision-to-Post
        b64_png = base64.b64encode(media_resp.content).decode("ascii")
        vis = client.post("/api/ai/vision", json={"image_base64": b64_png, "hint": "Architecture cover"})
        assert vis.status_code == 200
        assert "Local-first" in vis.json()["visual_summary"]
        assert any(c["images"] for c in stub.calls)

        # 3. Encrypted credentials stored & masked on read
        save_cred = client.put(
            "/api/credentials",
            json={"linkedin_access_token": "tok-raw-secret", "linkedin_author_urn": "urn:li:person:123"},
        )
        assert save_cred.status_code == 200
        assert save_cred.json()["settings"]["linkedin_access_token"] == "●●●●●●●●"
        assert "linkedin" in save_cred.json()["settings"]["configuredPlatforms"]

        # 4. Schedule defaults auto_publish_enabled=False and persists updates
        sched = client.get("/api/schedule").json()
        assert sched["auto_publish_enabled"] is False
        upd = client.put(
            "/api/schedule",
            json={"enabled": True, "auto_publish_enabled": True, "auto_publish_min_score": 90, "times": ["08:30"]},
        )
        assert upd.status_code == 200
        assert upd.json()["schedule"]["auto_publish_min_score"] == 90

        # 5. Create post -> Export backup -> Wipe -> Re-import backup
        created = client.post(
            "/api/posts",
            json={
                "platforms": ["linkedin"],
                "headline": "Backup Test",
                "content": "Backup test content.\n\nDoes this survive export?\n\n#LocalAI #Testing #Backup",
            },
        )
        assert created.status_code == 200
        backup = client.get("/api/backup/export").json()
        assert backup["schema_version"] == 1
        assert len(backup["posts"]) == 1

        assert client.delete("/api/local-data").status_code == 200
        assert client.get("/api/posts").json()["items"] == []

        imp = client.post("/api/backup/import", json=backup)
        assert imp.status_code == 200
        assert imp.json()["imported_posts"] == 1
        assert len(client.get("/api/posts").json()["items"]) == 1


def test_security_origin_guard_meta_token_strip_and_encrypted_backup(tmp_path: Path) -> None:
    client, _stub = _make_client(tmp_path)
    with client:
        # 1. Evil Origin rejected by StrictOriginMiddleware
        evil = client.get("/api/credentials", headers={"Origin": "https://evil.example.com"})
        assert evil.status_code == 403

        # 2. Save meta_pages with raw access_token -> must be stripped in UI response
        saved = client.put(
            "/api/credentials",
            json={
                "facebook_access_token": "fb-secret-tok",
                "facebook_page_id": "pg_1",
                "instagram_account_id": "ig_1",
                "meta_pages": [
                    {
                        "id": "pg_1",
                        "name": "Aldeon Page",
                        "access_token": "RAW_PAGE_TOKEN_MUST_NOT_LEAK",
                        "instagram_id": "ig_1",
                        "instagram_username": "aldeon",
                    }
                ],
            },
        )
        assert saved.status_code == 200
        sdata = saved.json()["settings"]
        assert "RAW_PAGE_TOKEN_MUST_NOT_LEAK" not in str(sdata)
        assert sdata["meta_pages"][0]["has_instagram"] is True
        assert "access_token" not in sdata["meta_pages"][0]
        assert "instagram" in sdata["configuredPlatforms"]

        # 3. GET /api/backup/export?include_credentials=true must be rejected
        bad_get = client.get("/api/backup/export?include_credentials=true")
        assert bad_get.status_code == 400

        # 4. POST /api/backup/export with passphrase encrypts credentials & restores cleanly
        enc_backup = client.post(
            "/api/backup/export",
            json={"include_credentials": True, "passphrase": "my-strong-passphrase"},
        )
        assert enc_backup.status_code == 200
        bpayload = enc_backup.json()
        assert "encrypted_credentials" in bpayload
        assert "credentials" not in bpayload
        assert "fb-secret-tok" not in str(bpayload)

        assert client.delete("/api/local-data").status_code == 200
        wrong_imp = client.post("/api/backup/import", json={"backup": bpayload, "passphrase": "wrong-pass"})
        assert wrong_imp.status_code == 400

        ok_imp = client.post("/api/backup/import", json={"backup": bpayload, "passphrase": "my-strong-passphrase"})
        assert ok_imp.status_code == 200
        restored = client.get("/api/credentials?verify=false").json()
        assert "facebook" in restored["configuredPlatforms"]
        assert "instagram" in restored["configuredPlatforms"]


def test_substack_reauth_ignores_masked_cookie_and_validates_ascii(tmp_path: Path) -> None:
    import httpx

    seen_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        url = str(request.url)
        if url.endswith("/reauthenticate/start"):
            return httpx.Response(200, json={"method": "email", "email": "writer@example.com"})
        if url.endswith("/reauthenticate/complete"):
            return httpx.Response(
                200,
                json={"ok": True},
                headers={"Set-Cookie": "substack.sid=s%3Aelevated_cookie; Path=/; HttpOnly"},
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    cfg = Settings(data_dir=tmp_path / "data", hf_home=tmp_path / "hf_cache", enable_scheduler=False, use_os_keyring=False)
    stub = StubLLMProvider()
    with TestClient(create_app(cfg, llm_provider=stub, http_client=httpx.AsyncClient(transport=transport), enable_scheduler=False)) as client:
        # Without stored cookie, sending "●●●●●●●●" must give clean 400 message (never ascii codec error)
        missing = client.post("/api/credentials/substack/reauth-start", json={"cookie": "●●●●●●●●"})
        assert missing.status_code == 400
        assert "ascii" not in missing.json()["detail"].lower()

        # Store a valid Substack cookie
        client.put(
            "/api/credentials",
            json={
                "substack_session_cookie": "s%3Areal_vault_sid",
                "substack_connect_sid": "s%3Areal_conn_sid",
                "substack_publication_id": "aldeon",
            },
        )

        # Calling reauth-start with masked override "●●●●●●●●" must fall back cleanly to vault cookie
        started = client.post("/api/credentials/substack/reauth-start", json={"cookie": "●●●●●●●●"})
        assert started.status_code == 200
        assert started.json()["email"] == "writer@example.com"
        assert "s%3Areal_vault_sid" in seen_headers[-1]["cookie"]
        assert "Chrome/" in seen_headers[-1]["user-agent"]

        # Calling reauth-complete with masked override also uses real vault cookie and updates rotated sid
        completed = client.post(
            "/api/credentials/substack/reauth-complete",
            json={"code": "123456", "cookie": "●●●●●●●●"},
        )
        assert completed.status_code == 200
        assert "s%3Areal_vault_sid" in seen_headers[-1]["cookie"]

        # Discovery rejects masked and non-ASCII inputs cleanly across channels
        for plat, key in [("linkedin", "token"), ("twitter", "token"), ("meta", "token"), ("substack", "cookie")]:
            masked_disc = client.post("/api/credentials/discover", json={"platform": plat, key: "●●●●●●●●"})
            assert masked_disc.status_code == 400
            assert "ascii" not in masked_disc.json()["detail"].lower()
            non_ascii = client.post("/api/credentials/discover", json={"platform": plat, key: "tok_é"})
            assert non_ascii.status_code == 400
            assert "non-ascii" in non_ascii.json()["detail"].lower()
