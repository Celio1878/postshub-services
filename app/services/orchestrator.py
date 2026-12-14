"""Core PostHub orchestration service backed by SQLite WAL, Fernet vault, Ollama, RAG, and Covers."""

from __future__ import annotations

import base64
import json
import re
import secrets
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import Engine, desc
from sqlmodel import Session, select

from app.ai.editorial_critic import evaluate_scorecard
from app.ai.pipeline import (
    ContentGenerationPipeline,
    GeneratedOmnichannelBundle,
    SourceArticleInput,
    SubstackArticle,
    VisionPostAnalysis,
)
from app.ai.rag import (
    VoiceMemoryCandidate,
    dedupe_and_rank_articles,
    retrieve_voice_examples,
    url_fingerprint,
)
from app.core.config import Settings
from app.core.crypto import (
    LocalSecretVault,
    decrypt_backup_credentials,
    encrypt_backup_credentials,
)
from app.core.ssrf import assert_safe_public_https_url
from app.covers.generator import CoverAspectRatio, CoverBackendId, LocalCoverGenerator, detect_cover_backends
from app.db.models import (
    AppSettingRecord,
    ArticleHistoryRecord,
    CustomFeedRecord,
    EncryptedCredentialRecord,
    MediaRecord,
    NotificationRecord,
    PostRecord,
    ScheduleRecord,
    utc_now_iso,
)
from app.feeds.fetcher import fetch_topic_feeds
from app.llm import LLMProvider
from app.publishers.channels import (
    META_GRAPH,
    build_oauth1_header,
    build_substack_headers,
    compute_overall_status,
    extract_substack_cookie,
    normalize_substack_host,
    publish_facebook,
    publish_instagram,
    publish_linkedin,
    publish_substack,
    publish_x,
    verify_credentials_health,
)
from app.publishers.oauth_flows import (
    LocalOAuthStateStore,
    PendingOAuthSession,
    build_linkedin_auth_url,
    build_meta_auth_url,
    build_x_oauth2_auth_url,
    discover_linkedin_identity,
    discover_meta_accounts,
    exchange_x_oauth1,
    generate_pkce_pair,
    resolve_oauth_app_creds,
    start_x_oauth1,
    upgrade_meta_user_token,
)
from app.publishers.substack_prosemirror import (
    assert_valid_ascii_secret,
    parse_substack_session_input,
    strip_copy_paste_artifacts,
)

MASK_PLACEHOLDER = "●●●●●●●●"
_MASK_REGEX = re.compile(r"^[*●•]{4,}$")

SECRET_CREDENTIAL_KEYS: tuple[str, ...] = (
    "linkedin_access_token",
    "linkedin_refresh_token",
    "linkedin_client_secret",
    "x_oauth2_access_token",
    "x_oauth2_refresh_token",
    "x_access_token",
    "x_access_token_secret",
    "x_consumer_key_secret",
    "x_client_secret",
    "meta_user_access_token",
    "facebook_access_token",
    "facebook_app_secret",
    "instagram_access_token",
    "substack_session_cookie",
    "substack_connect_sid",
    "substack_api_key",
    "imgbb_api_key",
)


def is_masked_secret(value: Any) -> bool:
    """Return True if value is a UI mask placeholder like `●●●●●●●●` or `****`."""
    return isinstance(value, str) and bool(_MASK_REGEX.fullmatch(strip_copy_paste_artifacts(value)))


def _resolve_override_secret(override: Any, stored: Any) -> str:
    """Prefer a non-masked caller override; otherwise fall back to a non-masked vault value."""
    if isinstance(override, str):
        cleaned = strip_copy_paste_artifacts(override)
        if cleaned and not is_masked_secret(cleaned):
            return cleaned
    stored_clean = strip_copy_paste_artifacts(str(stored or ""))
    return "" if is_masked_secret(stored_clean) else stored_clean


def sanitize_meta_pages_for_ui(pages: Any) -> list[dict[str, Any]]:
    """Return UI-safe Meta Page metadata with `access_token` stripped and `has_instagram` populated."""
    if not isinstance(pages, list):
        return []
    out: list[dict[str, Any]] = []
    for p in pages:
        if not isinstance(p, dict):
            continue
        ig_id = str(p.get("instagram_id") or "")
        out.append(
            {
                "id": str(p.get("id") or ""),
                "name": str(p.get("name") or ""),
                "has_instagram": bool(p.get("has_instagram", bool(ig_id))),
                "instagram_id": ig_id,
                "instagram_username": str(p.get("instagram_username") or ""),
            }
        )
    return out


def compute_token_warnings(creds: dict[str, Any], configured: list[str]) -> list[dict[str, Any]]:
    """Compute non-blocking token age/expiry warnings from `*_token_updated_at` timestamps."""
    warnings: list[dict[str, Any]] = []
    now = datetime.now(UTC)

    def _check(platform: str, iso_key: str, max_days: int, active: bool) -> None:
        if not active:
            return
        raw_ts = creds.get(iso_key)
        if not isinstance(raw_ts, str) or not raw_ts.strip():
            return
        try:
            dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
            days_old = max(0, (now - dt).days)
            if days_old >= max_days:
                warnings.append({"platform": platform, "days_old": days_old, "max_recommended_days": max_days})
        except ValueError:
            return

    _check("substack", "substack_token_updated_at", 25, "substack" in configured)
    _check("linkedin", "linkedin_token_updated_at", 50, "linkedin" in configured)
    if not creds.get("meta_page_token_permanent"):
        _check("facebook", "meta_token_updated_at", 50, ("facebook" in configured or "instagram" in configured))
    return warnings


def compute_configured_platforms(creds: dict[str, Any]) -> list[str]:
    """Return platforms that have complete publishing credentials stored."""
    out: list[str] = []
    if creds.get("linkedin_access_token") and creds.get("linkedin_author_urn"):
        out.append("linkedin")
    if creds.get("x_oauth2_access_token") or all(
        creds.get(k) for k in ("x_consumer_key", "x_consumer_key_secret", "x_access_token", "x_access_token_secret")
    ):
        out.append("twitter")
    if creds.get("facebook_access_token") and creds.get("facebook_page_id"):
        out.append("facebook")
    if (creds.get("instagram_access_token") or creds.get("facebook_access_token")) and creds.get("instagram_account_id"):
        out.append("instagram")
    if (creds.get("substack_session_cookie") or creds.get("substack_api_key")) and creds.get("substack_publication_id"):
        out.append("substack")
    return out


def mask_credentials(
    creds: dict[str, Any],
    *,
    settings: Settings | None = None,
    vault_backend: str = "file_0600",
) -> dict[str, Any]:
    """Return UI-safe copy of credentials with all sensitive tokens masked and `meta_pages[].access_token` stripped."""
    masked = dict(creds)
    for key in SECRET_CREDENTIAL_KEYS:
        val = masked.get(key)
        if isinstance(val, str) and val.strip():
            masked[key] = MASK_PLACEHOLDER
    if masked.get("substack_session_cookie") and not masked.get("substack_api_key"):
        masked["substack_api_key"] = MASK_PLACEHOLDER
    if "meta_pages" in masked:
        masked["meta_pages"] = sanitize_meta_pages_for_ui(masked.get("meta_pages"))

    configured = compute_configured_platforms(creds)
    masked["user_id"] = "local"
    masked["configuredPlatforms"] = configured
    masked["is_pro"] = True
    masked["vault_backend"] = vault_backend
    masked["token_warnings"] = compute_token_warnings(creds, configured)
    if settings is not None:
        masked["oauth_providers_available"] = {
            "linkedin": bool(resolve_oauth_app_creds("linkedin", creds, settings)[0]),
            "twitter": bool(
                resolve_oauth_app_creds("twitter", creds, settings)[0]
                or resolve_oauth_app_creds("twitter_oauth1", creds, settings)[0]
            ),
            "facebook": bool(resolve_oauth_app_creds("facebook", creds, settings)[0]),
            "instagram": bool(resolve_oauth_app_creds("instagram", creds, settings)[0]),
        }
    return masked


def _json_loads_safe(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except ValueError:
        return default


def serialize_post(rec: PostRecord) -> dict[str, Any]:
    """Serialize PostRecord into API JSON dict matching Web & Mobile schemas."""
    channel_ids = _json_loads_safe(rec.channel_ids_json, {})
    return {
        "post_id": rec.post_id,
        "topic_key": rec.topic_key,
        "topic_label": rec.topic_label,
        "headline": rec.headline,
        "status": rec.status,
        "post_text": rec.post_text,
        "x_post_text": rec.x_post_text,
        "facebook_post": rec.facebook_post,
        "instagram_caption": rec.instagram_caption,
        "substack_article": _json_loads_safe(rec.substack_article_json, None),
        "platforms": _json_loads_safe(rec.platforms_json, []),
        "channel_states": _json_loads_safe(rec.channel_states_json, {}),
        "channel_errors": _json_loads_safe(rec.channel_errors_json, {}),
        "hook_variants": _json_loads_safe(rec.hook_variants_json, []),
        "editorial_scorecard": _json_loads_safe(rec.editorial_scorecard_json, None),
        "editorial_score": rec.editorial_score,
        "media_id": rec.media_id,
        "image_url": rec.image_url or (f"/api/media/{rec.media_id}" if rec.media_id else None),
        "image_prompt": rec.image_prompt,
        "permalink": rec.permalink,
        "error": rec.error,
        "created_at": rec.created_at,
        "updated_at": rec.updated_at,
        **(channel_ids if isinstance(channel_ids, dict) else {}),
    }


class PostHubService:
    """Central domain service for PostHub Local-First Orchestrator."""

    def __init__(
        self,
        *,
        engine: Engine,
        settings: Settings,
        vault: LocalSecretVault,
        llm: LLMProvider,
        cover_generator: LocalCoverGenerator,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._engine = engine
        self._settings = settings
        self._vault = vault
        self._llm = llm
        self._pipeline = ContentGenerationPipeline(llm=llm, settings=settings)
        self._covers = cover_generator
        self._http_client = http_client
        self._oauth_states = LocalOAuthStateStore()
        self._media_dir = (settings.data_dir / "media").resolve()
        self._media_dir.mkdir(parents=True, exist_ok=True)

    def _get_http_client(self) -> tuple[httpx.AsyncClient, bool]:
        if self._http_client is not None:
            return self._http_client, False
        return httpx.AsyncClient(timeout=25.0), True

    # ------------------------------------------------------------------
    # Local AI Settings
    # ------------------------------------------------------------------
    def get_app_settings(self) -> dict[str, Any]:
        with Session(self._engine) as db:
            rec = db.get(AppSettingRecord, "default")
            if rec is None:
                rec = AppSettingRecord(
                    key="default",
                    llm_fast_model=self._settings.llm_fast_model,
                    llm_deep_model=self._settings.llm_deep_model,
                    llm_vision_model=self._settings.llm_vision_model,
                    cover_backend=self._settings.cover_backend,
                )
                db.add(rec)
                db.commit()
                db.refresh(rec)
            return rec.model_dump()

    def update_app_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        with Session(self._engine) as db:
            rec = db.get(AppSettingRecord, "default")
            if rec is None:
                rec = AppSettingRecord(key="default")
                db.add(rec)
            allowed = {
                "llm_fast_model",
                "llm_deep_model",
                "llm_vision_model",
                "cover_backend",
                "image_host_provider",
                "cloudinary_cloud_name",
                "cloudinary_upload_preset",
                "queue_alerts",
                "publish_success_alerts",
            }
            for key, value in patch.items():
                if key in allowed and value is not None:
                    setattr(rec, key, value)
            rec.updated_at = utc_now_iso()
            db.add(rec)
            db.commit()
            db.refresh(rec)
            return rec.model_dump()

    # ------------------------------------------------------------------
    # Encrypted Credentials
    # ------------------------------------------------------------------
    def _load_raw_credentials(self) -> dict[str, Any]:
        with Session(self._engine) as db:
            rec = db.get(EncryptedCredentialRecord, "default")
            if rec is None or not rec.ciphertext:
                return {}
            return self._vault.decrypt_dict(rec.ciphertext)

    def save_credentials(self, patch: dict[str, Any]) -> dict[str, Any]:
        existing = self._load_raw_credentials()
        merged = dict(existing)
        normalized_patch = dict(patch)

        # Normalize legacy substack_api_key or cURL/Cookie inputs
        sub_raw = normalized_patch.get("substack_session_cookie")
        if sub_raw is None or (isinstance(sub_raw, str) and not sub_raw.strip()):
            sub_raw = normalized_patch.get("substack_api_key")
        if isinstance(sub_raw, str) and sub_raw.strip() and not is_masked_secret(sub_raw):
            parsed_sub = parse_substack_session_input(sub_raw)
            if parsed_sub.get("cookie"):
                normalized_patch["substack_session_cookie"] = parsed_sub["cookie"]
                normalized_patch.pop("substack_api_key", None)
            if parsed_sub.get("connect_sid"):
                normalized_patch.setdefault("substack_connect_sid", parsed_sub["connect_sid"])
            if parsed_sub.get("user_agent"):
                normalized_patch.setdefault("substack_user_agent", parsed_sub["user_agent"])

        now_iso = utc_now_iso()
        for key, value in normalized_patch.items():
            if is_masked_secret(value):
                continue
            if value is None or (isinstance(value, str) and value.strip() == ""):
                merged.pop(key, None)
            elif isinstance(value, str) and key in SECRET_CREDENTIAL_KEYS:
                merged[key] = strip_copy_paste_artifacts(value)
            else:
                merged[key] = value

        # Clear mirror cookies when disconnecting substack
        if normalized_patch.get("substack_session_cookie") == "" or normalized_patch.get("substack_api_key") == "":
            merged.pop("substack_session_cookie", None)
            merged.pop("substack_api_key", None)
            merged.pop("substack_connect_sid", None)

        if isinstance(normalized_patch.get("linkedin_access_token"), str) and normalized_patch["linkedin_access_token"].strip() and not is_masked_secret(normalized_patch["linkedin_access_token"]):
            merged["linkedin_token_updated_at"] = now_iso
        if (isinstance(normalized_patch.get("x_oauth2_access_token"), str) and normalized_patch["x_oauth2_access_token"].strip() and not is_masked_secret(normalized_patch["x_oauth2_access_token"])) or (isinstance(normalized_patch.get("x_access_token"), str) and normalized_patch["x_access_token"].strip() and not is_masked_secret(normalized_patch["x_access_token"])):
            merged["x_token_updated_at"] = now_iso
        if (isinstance(normalized_patch.get("meta_user_access_token"), str) and normalized_patch["meta_user_access_token"].strip() and not is_masked_secret(normalized_patch["meta_user_access_token"])) or (isinstance(normalized_patch.get("facebook_access_token"), str) and normalized_patch["facebook_access_token"].strip() and not is_masked_secret(normalized_patch["facebook_access_token"])):
            merged["meta_token_updated_at"] = now_iso
        if isinstance(normalized_patch.get("substack_session_cookie"), str) and normalized_patch["substack_session_cookie"].strip() and not is_masked_secret(normalized_patch["substack_session_cookie"]):
            merged["substack_token_updated_at"] = now_iso

        token = self._vault.encrypt_dict(merged)
        with Session(self._engine) as db:
            rec = db.get(EncryptedCredentialRecord, "default")
            if rec is None:
                rec = EncryptedCredentialRecord(key="default", ciphertext=token)
            else:
                rec.ciphertext = token
                rec.updated_at = utc_now_iso()
            db.add(rec)
            db.commit()
        return mask_credentials(merged, settings=self._settings, vault_backend=self._vault.vault_backend)

    async def get_credentials(self, *, verify: bool = False) -> dict[str, Any]:
        raw = self._load_raw_credentials()
        masked = mask_credentials(raw, settings=self._settings, vault_backend=self._vault.vault_backend)
        if verify:
            client, owns = self._get_http_client()
            try:
                masked["credential_health"] = await verify_credentials_health(client, raw)
            finally:
                if owns:
                    await client.aclose()
        return masked

    async def discover_credentials(self, payload: dict[str, Any]) -> dict[str, Any]:
        platform = str(payload.get("platform") or "").lower()
        raw = self._load_raw_credentials()
        client, owns = self._get_http_client()
        try:
            if platform == "linkedin" and payload.get("token"):
                tok = assert_valid_ascii_secret(str(payload["token"]), "LinkedIn access token")
                ident = await discover_linkedin_identity(
                    client, tok, linkedin_version=self._settings.linkedin_api_version
                )
                settings = self.save_credentials({"linkedin_access_token": tok, "linkedin_author_urn": ident["authorUrn"]})
                return {"success": True, "platform": "linkedin", "discovered": ident, "settings": settings}

            if platform in ("meta", "facebook", "instagram") and payload.get("token"):
                tok = assert_valid_ascii_secret(str(payload["token"]), "Meta access token")
                app_id, app_secret, _ = resolve_oauth_app_creds("facebook", raw, self._settings)
                upgraded_tok, is_long = await upgrade_meta_user_token(
                    client, short_or_user_token=tok, app_id=app_id, app_secret=app_secret
                )
                discovered = await discover_meta_accounts(client, access_token=upgraded_tok)
                pages = discovered["pages"]
                patch: dict[str, Any] = {
                    "meta_user_access_token": upgraded_tok,
                    "meta_pages": pages,
                    "meta_page_token_permanent": is_long,
                    "facebook_access_token": discovered["facebook_access_token"],
                    "facebook_page_id": discovered["facebook_page_id"],
                }
                if discovered.get("instagram_account_id"):
                    patch["instagram_account_id"] = discovered["instagram_account_id"]
                    patch["instagram_access_token"] = discovered.get("instagram_access_token") or discovered["facebook_access_token"]
                settings = self.save_credentials(patch)
                return {
                    "success": True,
                    "platform": "meta",
                    "pages": sanitize_meta_pages_for_ui(pages),
                    "discovered": {
                        "pages_count": len(pages),
                        "facebook_page_id": discovered["facebook_page_id"],
                        "instagram_account_id": discovered.get("instagram_account_id", ""),
                    },
                    "settings": settings,
                }

            if platform == "twitter":
                if all(payload.get(k) for k in ("consumer_key", "consumer_secret", "token", "token_secret")):
                    patch = {
                        "x_consumer_key": assert_valid_ascii_secret(str(payload["consumer_key"]), "X consumer key"),
                        "x_consumer_key_secret": assert_valid_ascii_secret(str(payload["consumer_secret"]), "X consumer secret"),
                        "x_access_token": assert_valid_ascii_secret(str(payload["token"]), "X access token"),
                        "x_access_token_secret": assert_valid_ascii_secret(str(payload["token_secret"]), "X access token secret"),
                    }
                    auth = build_oauth1_header(
                        method="GET",
                        url="https://api.x.com/2/users/me",
                        consumer_key=patch["x_consumer_key"],
                        consumer_secret=patch["x_consumer_key_secret"],
                        token=patch["x_access_token"],
                        token_secret=patch["x_access_token_secret"],
                    )
                elif payload.get("token"):
                    tok = assert_valid_ascii_secret(str(payload["token"]), "X OAuth 2.0 token")
                    patch = {"x_oauth2_access_token": tok}
                    auth = f"Bearer {tok}"
                else:
                    raise ValueError("Missing X token or OAuth 1.0a keys.")
                r = await client.get("https://api.x.com/2/users/me", headers={"Authorization": auth})
                if not r.is_success:
                    raise ValueError(f"X credential verification failed ({r.status_code})")
                user_data = r.json().get("data") or {}
                if user_data.get("username"):
                    patch["x_username"] = str(user_data["username"])
                settings = self.save_credentials(patch)
                return {"success": True, "platform": "twitter", "discovered": user_data, "settings": settings}

            if platform == "substack" and payload.get("cookie"):
                parsed_sub = parse_substack_session_input(str(payload["cookie"]))
                cookie = assert_valid_ascii_secret(parsed_sub.get("cookie", ""), "Substack session cookie")
                headers = build_substack_headers(
                    raw,
                    host="substack.com",
                    cookie_override=cookie,
                    connect_sid_override=parsed_sub.get("connect_sid", ""),
                    user_agent_override=parsed_sub.get("user_agent", ""),
                )
                ua = headers["User-Agent"] if parsed_sub.get("user_agent") else str(raw.get("substack_user_agent") or "").strip()
                r = await client.get("https://substack.com/api/v1/user/profile/self", headers=headers)
                if not r.is_success:
                    raise ValueError(f"Substack session lookup failed ({r.status_code})")
                data = r.json()
                sub_id = ""
                prim = data.get("primaryPublication")
                if isinstance(prim, dict) and prim.get("subdomain"):
                    sub_id = str(prim["subdomain"])
                if not sub_id:
                    for pu in data.get("publicationUsers") or []:
                        pub = pu.get("publication") if isinstance(pu, dict) else None
                        if isinstance(pub, dict) and pub.get("subdomain"):
                            sub_id = str(pub["subdomain"])
                            break
                if not sub_id:
                    pubs = data.get("publications") or []
                    if pubs and isinstance(pubs[0], dict) and pubs[0].get("subdomain"):
                        sub_id = str(pubs[0]["subdomain"])
                if not sub_id:
                    subs_resp = await client.get("https://substack.com/api/v1/subscriptions", headers=headers)
                    if subs_resp.is_success and isinstance(subs_resp.json(), list):
                        for item in subs_resp.json():
                            if not isinstance(item, dict):
                                continue
                            role = str(item.get("role") or item.get("membership_state") or "").lower()
                            if item.get("is_admin") or item.get("is_author") or role in ("admin", "author", "owner"):
                                pub = item.get("publication") or {}
                                if isinstance(pub, dict) and pub.get("subdomain"):
                                    sub_id = str(pub["subdomain"])
                                    break
                if not sub_id:
                    raise ValueError("No Substack publication found for this session.")
                patch = {"substack_session_cookie": cookie, "substack_publication_id": sub_id}
                if parsed_sub.get("connect_sid"):
                    patch["substack_connect_sid"] = parsed_sub["connect_sid"]
                if ua:
                    patch["substack_user_agent"] = ua
                settings = self.save_credentials(patch)
                return {
                    "success": True,
                    "platform": "substack",
                    "discovered": {"publicationId": sub_id, "publicationUrl": f"https://{sub_id}.substack.com"},
                    "settings": settings,
                }

            raise ValueError(f"Unsupported discovery platform or missing credentials: {platform}")
        finally:
            if owns:
                await client.aclose()

    def select_meta_page(self, page_id: str) -> dict[str, Any]:
        raw = self._load_raw_credentials()
        pages = raw.get("meta_pages") or []
        chosen = next((p for p in pages if isinstance(p, dict) and p.get("id") == page_id), None)
        if not chosen:
            raise ValueError("Selected Meta Page not found.")
        page_tok = str(chosen.get("access_token") or raw.get("meta_user_access_token") or "")
        ig_id = str(chosen.get("instagram_id") or "")
        settings = self.save_credentials(
            {
                "facebook_page_id": str(chosen["id"]),
                "facebook_access_token": page_tok,
                "instagram_account_id": ig_id,
                "instagram_access_token": page_tok if ig_id else "",
            }
        )
        return {"success": True, "platform": "meta", "discovered": {"page_id": page_id}, "settings": settings}

    async def start_oauth(
        self,
        *,
        platform: str,
        source: str = "web",
        redirect_uri: str = "",
        credentials: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Initiate local BYO OAuth 2.0 PKCE or OAuth 1.0a flow without any cloud relay."""
        norm = "meta" if platform in ("facebook", "instagram", "meta") else ("twitter" if platform in ("twitter", "x") else platform)
        if norm not in ("linkedin", "twitter", "meta"):
            return {"available": False, "reason": f"OAuth not supported for {platform}."}

        # Save inline BYO app credentials if user provided them in the drawer
        raw = self._load_raw_credentials()
        if credentials:
            byo_patch: dict[str, Any] = {}
            if norm == "linkedin" and credentials.get("client_id"):
                byo_patch["linkedin_client_id"] = str(credentials["client_id"]).strip()
                if credentials.get("client_secret"):
                    byo_patch["linkedin_client_secret"] = str(credentials["client_secret"]).strip()
            elif norm == "meta" and credentials.get("client_id"):
                byo_patch["facebook_app_id"] = str(credentials["client_id"]).strip()
                if credentials.get("client_secret"):
                    byo_patch["facebook_app_secret"] = str(credentials["client_secret"]).strip()
            elif norm == "twitter":
                if credentials.get("consumer_key") and credentials.get("consumer_secret"):
                    byo_patch["x_consumer_key"] = str(credentials["consumer_key"]).strip()
                    byo_patch["x_consumer_key_secret"] = str(credentials["consumer_secret"]).strip()
                if credentials.get("client_id"):
                    byo_patch["x_client_id"] = str(credentials["client_id"]).strip()
                    if credentials.get("client_secret"):
                        byo_patch["x_client_secret"] = str(credentials["client_secret"]).strip()
            if byo_patch:
                self.save_credentials(byo_patch)
                raw = self._load_raw_credentials()

        effective_redirect = redirect_uri.strip() or f"http://{self._settings.host}:{self._settings.port}/api/oauth/callback/{norm}"
        state = secrets.token_urlsafe(24)

        if norm == "linkedin":
            cid, csec, _ = resolve_oauth_app_creds("linkedin", raw, self._settings)
            if not (cid and csec):
                return {
                    "available": False,
                    "token_tool_url": "https://www.linkedin.com/developers/apps",
                    "message": "Configure a LinkedIn Client ID & Secret (in Advanced or .env) or paste an access token below.",
                }
            self._oauth_states.put(
                PendingOAuthSession(
                    platform="linkedin",
                    state=state,
                    client_id=cid,
                    client_secret=csec,
                    redirect_uri=effective_redirect,
                    source=source,
                )
            )
            return {
                "available": True,
                "mode": "redirect",
                "platform": "linkedin",
                "state": state,
                "redirect_uri": effective_redirect,
                "auth_url": build_linkedin_auth_url(cid, effective_redirect, state),
            }

        if norm == "meta":
            cid, csec, _ = resolve_oauth_app_creds("facebook", raw, self._settings)
            if not (cid and csec):
                return {
                    "available": False,
                    "token_tool_url": "https://developers.facebook.com/tools/explorer/",
                    "message": "Configure a Meta App ID & Secret (in Advanced or .env) or paste a Graph API token below.",
                }
            self._oauth_states.put(
                PendingOAuthSession(
                    platform="meta",
                    state=state,
                    client_id=cid,
                    client_secret=csec,
                    redirect_uri=effective_redirect,
                    source=source,
                )
            )
            return {
                "available": True,
                "mode": "redirect",
                "platform": "meta",
                "state": state,
                "redirect_uri": effective_redirect,
                "auth_url": build_meta_auth_url(cid, effective_redirect, state),
            }

        # X (Twitter): prefer OAuth 2.0 PKCE if x_client_id is configured, else OAuth 1.0a 3-legged/OOB
        cid, csec, _ = resolve_oauth_app_creds("twitter", raw, self._settings)
        if cid:
            verifier, challenge = generate_pkce_pair()
            self._oauth_states.put(
                PendingOAuthSession(
                    platform="twitter",
                    state=state,
                    client_id=cid,
                    client_secret=csec,
                    redirect_uri=effective_redirect,
                    code_verifier=verifier,
                    source=source,
                )
            )
            return {
                "available": True,
                "mode": "redirect",
                "platform": "twitter",
                "state": state,
                "redirect_uri": effective_redirect,
                "auth_url": build_x_oauth2_auth_url(cid, effective_redirect, state, challenge),
            }

        ckey, csec1, _ = resolve_oauth_app_creds("twitter_oauth1", raw, self._settings)
        if ckey and csec1:
            client, owns = self._get_http_client()
            try:
                oauth1 = await start_x_oauth1(
                    client,
                    consumer_key=ckey,
                    consumer_secret=csec1,
                    callback_url=effective_redirect,
                    state=state,
                )
            finally:
                if owns:
                    await client.aclose()
            self._oauth_states.put(
                PendingOAuthSession(
                    platform="twitter_oauth1",
                    state=state,
                    client_id=ckey,
                    client_secret=csec1,
                    redirect_uri=effective_redirect,
                    oauth_token_secret=oauth1["oauth_token_secret"],
                    source=source,
                )
            )
            return {
                "available": True,
                "mode": oauth1["mode"],
                "platform": "twitter",
                "state": state,
                "oauth_token": oauth1["oauth_token"],
                "auth_url": oauth1["auth_url"],
            }

        return {
            "available": False,
            "token_tool_url": "https://developer.x.com/en/portal/dashboard",
            "message": "Configure X OAuth 2.0 Client ID or OAuth 1.0a Consumer Keys (in Advanced or .env) or paste a token.",
        }

    async def exchange_pkce(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Complete OAuth 2.0 PKCE / code / OAuth 1.0a exchange and discover platform identity."""
        state = str(payload.get("state") or "").strip()
        session = self._oauth_states.pop(state) if state else None
        platform = str((session.platform if session else None) or payload.get("platform") or "linkedin").lower()
        if platform in ("facebook", "instagram"):
            platform = "meta"
        code = str(payload.get("code") or "").strip()
        redirect_uri = str((session.redirect_uri if session else None) or payload.get("redirect_uri") or "").strip()
        raw = self._load_raw_credentials()
        client, owns = self._get_http_client()
        try:
            if platform == "twitter_oauth1" or (payload.get("oauth_token") and (payload.get("oauth_verifier") or payload.get("pin"))):
                ckey = session.client_id if session else str(raw.get("x_consumer_key") or self._settings.x_consumer_key or "")
                csec = session.client_secret if session else str(raw.get("x_consumer_key_secret") or self._settings.x_consumer_key_secret or "")
                tok_sec = session.oauth_token_secret if session else ""
                verifier = str(payload.get("oauth_verifier") or payload.get("pin") or "").strip()
                ex = await exchange_x_oauth1(
                    client,
                    consumer_key=ckey,
                    consumer_secret=csec,
                    oauth_token=str(payload.get("oauth_token") or ""),
                    oauth_token_secret=tok_sec,
                    oauth_verifier=verifier,
                )
                settings = self.save_credentials(ex)
                return {"success": True, "platform": "twitter", "discovered": {"username": ex.get("x_username", "")}, "settings": settings}

            if platform == "twitter":
                cid = session.client_id if session else _resolve_override_secret(payload.get("client_id"), raw.get("x_client_id") or self._settings.x_client_id)
                csec = session.client_secret if session else _resolve_override_secret(payload.get("client_secret"), raw.get("x_client_secret") or self._settings.x_client_secret)
                verifier = session.code_verifier if session else str(payload.get("code_verifier") or "")
                headers = {"Content-Type": "application/x-www-form-urlencoded"}
                if csec:
                    b64 = base64.b64encode(f"{cid}:{csec}".encode()).decode("ascii")
                    headers["Authorization"] = f"Basic {b64}"
                r = await client.post(
                    "https://api.x.com/2/oauth2/token",
                    headers=headers,
                    data={
                        "code": code,
                        "grant_type": "authorization_code",
                        "client_id": cid,
                        "redirect_uri": redirect_uri,
                        "code_verifier": verifier,
                    },
                    timeout=20.0,
                )
                if not r.is_success:
                    raise ValueError(f"X PKCE exchange failed ({r.status_code}): {r.text[:200]}")
                data = r.json()
                access_tok = str(data.get("access_token") or "")
                if not access_tok:
                    raise ValueError("X did not return access_token.")
                patch: dict[str, Any] = {
                    "x_oauth2_access_token": access_tok,
                    "x_oauth2_refresh_token": data.get("refresh_token"),
                }
                me = await client.get("https://api.x.com/2/users/me", headers={"Authorization": f"Bearer {access_tok}"}, timeout=15.0)
                udata = me.json().get("data") if me.is_success else {}
                if isinstance(udata, dict) and udata.get("username"):
                    patch["x_username"] = str(udata["username"])
                settings = self.save_credentials(patch)
                return {"success": True, "platform": "twitter", "discovered": udata or {}, "settings": settings}

            if platform == "meta":
                app_id = session.client_id if session else _resolve_override_secret(payload.get("client_id"), raw.get("facebook_app_id") or self._settings.facebook_app_id)
                app_sec = session.client_secret if session else _resolve_override_secret(payload.get("client_secret"), raw.get("facebook_app_secret") or self._settings.facebook_app_secret)
                short_resp = await client.get(
                    f"{META_GRAPH}/oauth/access_token",
                    params={
                        "client_id": app_id,
                        "client_secret": app_sec,
                        "redirect_uri": redirect_uri,
                        "code": code,
                    },
                    timeout=20.0,
                )
                if not short_resp.is_success:
                    raise ValueError(f"Meta OAuth exchange failed ({short_resp.status_code})")
                short_tok = str(short_resp.json().get("access_token") or "")
                if not short_tok:
                    raise ValueError("Meta did not return access_token.")
                long_tok, is_long = await upgrade_meta_user_token(
                    client, short_or_user_token=short_tok, app_id=app_id, app_secret=app_sec
                )
                discovered = await discover_meta_accounts(client, access_token=long_tok)
                pages = discovered["pages"]
                patch = {
                    "meta_user_access_token": long_tok,
                    "meta_pages": pages,
                    "meta_page_token_permanent": is_long,
                    "facebook_access_token": discovered["facebook_access_token"],
                    "facebook_page_id": discovered["facebook_page_id"],
                }
                if discovered.get("instagram_account_id"):
                    patch["instagram_account_id"] = discovered["instagram_account_id"]
                    patch["instagram_access_token"] = discovered.get("instagram_access_token") or discovered["facebook_access_token"]
                settings = self.save_credentials(patch)
                return {
                    "success": True,
                    "platform": "meta",
                    "pages": sanitize_meta_pages_for_ui(pages),
                    "discovered": {"pages_count": len(pages)},
                    "settings": settings,
                }

            cid = session.client_id if session else _resolve_override_secret(payload.get("client_id"), raw.get("linkedin_client_id") or self._settings.linkedin_client_id)
            csec = session.client_secret if session else _resolve_override_secret(payload.get("client_secret"), raw.get("linkedin_client_secret") or self._settings.linkedin_client_secret)
            r = await client.post(
                "https://www.linkedin.com/oauth/v2/accessToken",
                data={
                    "grant_type": "authorization_code",
                    "code": code,
                    "client_id": cid,
                    "client_secret": csec,
                    "redirect_uri": redirect_uri,
                },
                timeout=20.0,
            )
            if not r.is_success:
                raise ValueError(f"LinkedIn OAuth exchange failed ({r.status_code})")
            data = r.json()
            access_tok = str(data.get("access_token") or "")
            if not access_tok:
                raise ValueError("LinkedIn did not return access_token.")
            ident = await discover_linkedin_identity(
                client, access_tok, linkedin_version=self._settings.linkedin_api_version
            )
            settings = self.save_credentials(
                {
                    "linkedin_access_token": access_tok,
                    "linkedin_refresh_token": data.get("refresh_token"),
                    "linkedin_author_urn": ident["authorUrn"],
                }
            )
            return {"success": True, "platform": "linkedin", "discovered": ident, "settings": settings}
        finally:
            if owns:
                await client.aclose()

    async def start_substack_reauth(
        self, cookie_override: str | None = None, publication_id: str | None = None
    ) -> dict[str, Any]:
        raw = self._load_raw_credentials()
        effective_input = _resolve_override_secret(cookie_override, raw.get("substack_session_cookie"))
        if not effective_input:
            raise ValueError("Substack session cookie missing — please paste a fresh substack.sid in Settings.")
        parsed = parse_substack_session_input(effective_input)
        cookie = assert_valid_ascii_secret(parsed.get("cookie", ""), "Substack session cookie")
        pub_id = (publication_id or str(raw.get("substack_publication_id") or "")).strip()
        if not pub_id:
            disc = await self.discover_credentials({"platform": "substack", "cookie": effective_input})
            pub_id = str(disc["discovered"]["publicationId"])
            raw = self._load_raw_credentials()
        host = normalize_substack_host(pub_id)
        headers = build_substack_headers(
            raw,
            host=host,
            cookie_override=cookie,
            connect_sid_override=parsed.get("connect_sid", ""),
            user_agent_override=parsed.get("user_agent", ""),
        )
        client, owns = self._get_http_client()
        try:
            r = await client.post(
                f"https://{host}/api/v1/reauthenticate/start",
                headers=headers,
                json={},
                timeout=20.0,
            )
            if not r.is_success:
                raise ValueError(f"Substack step-up start failed ({r.status_code})")
            data = r.json() if r.text else {}
            method = data.get("method") if isinstance(data, dict) else None
            email = str(data.get("email") or "") if isinstance(data, dict) else ""
            elevated = not bool(method)
            return {
                "success": True,
                "elevated": elevated,
                "method": method,
                "email": email,
                "message": (
                    "Substack session verified automatically (silent elevation succeeded)."
                    if elevated
                    else f"Check {email or 'your email'} for the 6-digit Substack verification code."
                ),
            }
        finally:
            if owns:
                await client.aclose()

    async def complete_substack_reauth(
        self, code: str, cookie_override: str | None = None, publication_id: str | None = None
    ) -> dict[str, Any]:
        raw = self._load_raw_credentials()
        effective_input = _resolve_override_secret(cookie_override, raw.get("substack_session_cookie"))
        if not effective_input:
            raise ValueError("Substack session cookie missing — please paste a fresh substack.sid in Settings.")
        parsed = parse_substack_session_input(effective_input)
        cookie = assert_valid_ascii_secret(parsed.get("cookie", ""), "Substack session cookie")
        pub_id = (publication_id or str(raw.get("substack_publication_id") or "")).strip()
        if not pub_id:
            disc = await self.discover_credentials({"platform": "substack", "cookie": effective_input})
            pub_id = str(disc["discovered"]["publicationId"])
            raw = self._load_raw_credentials()
        host = normalize_substack_host(pub_id)
        headers = build_substack_headers(
            raw,
            host=host,
            cookie_override=cookie,
            connect_sid_override=parsed.get("connect_sid", ""),
            user_agent_override=parsed.get("user_agent", ""),
        )
        client, owns = self._get_http_client()
        try:
            r = await client.post(
                f"https://{host}/api/v1/reauthenticate/complete",
                headers=headers,
                json={"code": code.strip()},
                timeout=20.0,
            )
            if not r.is_success:
                raise ValueError(f"Substack 6-digit verification failed ({r.status_code})")
            updated_cookie = cookie
            for sc in r.headers.get_list("set-cookie"):
                ext = extract_substack_cookie(sc)
                if "substack.sid=" in sc and ext:
                    updated_cookie = ext
                    break
            settings = self.save_credentials({"substack_session_cookie": updated_cookie})
        finally:
            if owns:
                await client.aclose()

        # Automatically retry any pending DRAFT_CREATED posts on Substack
        auto_published: list[str] = []
        with Session(self._engine) as db:
            pending_rows = list(db.exec(select(PostRecord).where(PostRecord.status == "DRAFT_CREATED")))
        for row in pending_rows:
            published = await self.publish_post(row.post_id, only_unpublished=True)
            if (published.get("channel_states") or {}).get("substack") == "PUBLISHED":
                auto_published.append(row.post_id)

        return {
            "success": True,
            "auto_published_posts": auto_published,
            "settings": settings,
            "message": (
                f"Substack verified and auto-published {len(auto_published)} pending draft(s)."
                if auto_published
                else "Substack session elevated."
            ),
        }

    # ------------------------------------------------------------------
    # Posts, Queue, Notifications, Media, Analytics
    # ------------------------------------------------------------------
    def _add_notification(self, event_type: str, title: str, message: str, post_id: str | None = None) -> None:
        with Session(self._engine) as db:
            db.add(
                NotificationRecord(
                    id=f"notif_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}",
                    event_type=event_type,
                    title=title,
                    message=message,
                    post_id=post_id,
                    read=False,
                    created_at_ms=int(time.time() * 1000),
                )
            )
            db.commit()

    def list_posts(self, *, limit: int = 20, offset: int = 0, status: str | None = None) -> dict[str, Any]:
        with Session(self._engine) as db:
            stmt = select(PostRecord)
            if status:
                stmt = stmt.where(PostRecord.status == status)
            stmt = stmt.order_by(desc(PostRecord.created_at)).offset(offset).limit(limit + 1)
            rows = list(db.exec(stmt))
            has_more = len(rows) > limit
            items = [serialize_post(r) for r in rows[:limit]]
            return {"items": items, "last_key": str(offset + limit) if has_more else None}

    def get_post(self, post_id: str) -> dict[str, Any] | None:
        with Session(self._engine) as db:
            rec = db.get(PostRecord, post_id)
            return serialize_post(rec) if rec else None

    def create_post(self, payload: dict[str, Any]) -> dict[str, Any]:
        post_id = str(payload.get("post_id") or f"post_{uuid.uuid4()}")
        platforms = list(payload.get("platforms") or ["linkedin"])
        by_plat = payload.get("contentByPlatform") or {}
        post_text = str(by_plat.get("linkedin") or payload.get("post_text") or payload.get("content") or "")
        x_text = by_plat.get("twitter") or payload.get("x_post_text")
        fb_text = by_plat.get("facebook") or payload.get("facebook_post")
        ig_text = by_plat.get("instagram") or payload.get("instagram_caption")
        sub_art = payload.get("substack_article")

        # Always compute deterministic editorial scorecard if not supplied
        scorecard_dict = payload.get("editorial_scorecard")
        score_val = payload.get("editorial_score")
        if scorecard_dict is None:
            content_map: dict[str, str] = {}
            if "linkedin" in platforms and post_text:
                content_map["linkedin"] = post_text
            if "twitter" in platforms and x_text:
                content_map["twitter"] = str(x_text)
            if "facebook" in platforms and fb_text:
                content_map["facebook"] = str(fb_text)
            if "instagram" in platforms and ig_text:
                content_map["instagram"] = str(ig_text)
            if "substack" in platforms and sub_art:
                content_map["substack"] = str(sub_art.get("body_html") if isinstance(sub_art, dict) else sub_art)
            if content_map:
                sc = evaluate_scorecard(content_map)
                scorecard_dict = sc.model_dump()
                score_val = sc.overall_score

        rec = PostRecord(
            post_id=post_id,
            topic_key=payload.get("topic_key"),
            topic_label=payload.get("topic_label"),
            headline=payload.get("headline"),
            status=str(payload.get("status") or "AWAITING_APPROVAL"),
            post_text=post_text,
            x_post_text=str(x_text) if x_text else None,
            facebook_post=str(fb_text) if fb_text else None,
            instagram_caption=str(ig_text) if ig_text else None,
            substack_article_json=json.dumps(sub_art) if sub_art else None,
            platforms_json=json.dumps(platforms),
            hook_variants_json=json.dumps(payload.get("hook_variants") or []),
            editorial_scorecard_json=json.dumps(scorecard_dict) if scorecard_dict else None,
            editorial_score=int(score_val) if score_val is not None else None,
            media_id=payload.get("media_id"),
            image_url=payload.get("image_url"),
            image_prompt=payload.get("image_prompt"),
        )
        with Session(self._engine) as db:
            db.add(rec)
            db.commit()
            db.refresh(rec)
            return serialize_post(rec)

    def update_post(self, post_id: str, patch: dict[str, Any]) -> dict[str, Any] | None:
        with Session(self._engine) as db:
            rec = db.get(PostRecord, post_id)
            if rec is None:
                return None
            for field_name in (
                "headline",
                "status",
                "post_text",
                "x_post_text",
                "facebook_post",
                "instagram_caption",
                "media_id",
                "image_url",
                "image_prompt",
                "permalink",
                "error",
            ):
                if field_name in patch:
                    setattr(rec, field_name, patch[field_name])
            if "substack_article" in patch:
                rec.substack_article_json = json.dumps(patch["substack_article"]) if patch["substack_article"] else None
            if "platforms" in patch and isinstance(patch["platforms"], list):
                rec.platforms_json = json.dumps(patch["platforms"])
            rec.updated_at = utc_now_iso()
            db.add(rec)
            db.commit()
            db.refresh(rec)
            return serialize_post(rec)

    def delete_post(self, post_id: str) -> bool:
        with Session(self._engine) as db:
            rec = db.get(PostRecord, post_id)
            if rec is None:
                return False
            db.delete(rec)
            db.commit()
            return True

    def save_media_bytes(
        self,
        *,
        data: bytes,
        mime_type: str = "image/png",
        backend: str = "upload",
        prompt: str | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> dict[str, Any]:
        media_id = uuid.uuid4().hex
        ext = "jpg" if "jpeg" in mime_type or "jpg" in mime_type else ("webp" if "webp" in mime_type else "png")
        file_path = self._media_dir / f"{media_id}.{ext}"
        file_path.write_bytes(data)
        rec = MediaRecord(
            id=media_id,
            mime_type=mime_type,
            file_path=str(file_path),
            width=width,
            height=height,
            backend=backend,
            prompt=prompt,
        )
        with Session(self._engine) as db:
            db.add(rec)
            db.commit()
        data_url = f"data:{mime_type};base64,{base64.b64encode(data).decode('ascii')}"
        return {
            "media_id": media_id,
            "image_url": f"/api/media/{media_id}",
            "data_url": data_url,
            "mime_type": mime_type,
            "backend": backend,
            "width": width,
            "height": height,
        }

    def read_media(self, media_id: str) -> tuple[bytes, str] | None:
        with Session(self._engine) as db:
            rec = db.get(MediaRecord, media_id)
            if rec is None:
                return None
            path = Path(rec.file_path)
            if not path.is_file():
                return None
            return path.read_bytes(), rec.mime_type

    async def publish_post(self, post_id: str, *, only_unpublished: bool = False) -> dict[str, Any]:
        with Session(self._engine) as db:
            rec = db.get(PostRecord, post_id)
            if rec is None:
                raise ValueError("Post not found")
            snapshot = serialize_post(rec)

        creds = self._load_raw_credentials()
        app_cfg = self.get_app_settings()
        platforms: list[str] = list(snapshot.get("platforms") or [])
        channel_states: dict[str, str] = dict(snapshot.get("channel_states") or {})
        channel_errors: dict[str, str] = dict(snapshot.get("channel_errors") or {})
        channel_ids: dict[str, str] = {}
        permalink: str | None = snapshot.get("permalink")

        image_bytes: bytes | None = None
        image_mime = "image/png"
        if snapshot.get("media_id"):
            loaded = self.read_media(str(snapshot["media_id"]))
            if loaded:
                image_bytes, image_mime = loaded
        public_img_url = str(snapshot["image_url"]) if str(snapshot.get("image_url") or "").startswith("https://") else None

        image_host = {
            "provider": str(app_cfg.get("image_host_provider") or "none"),
            "cloudinary_cloud_name": str(app_cfg.get("cloudinary_cloud_name") or ""),
            "cloudinary_upload_preset": str(app_cfg.get("cloudinary_upload_preset") or ""),
            "imgbb_api_key": str(creds.get("imgbb_api_key") or ""),
        }

        client, owns = self._get_http_client()
        try:
            for plat in platforms:
                if only_unpublished and channel_states.get(plat) == "PUBLISHED":
                    continue
                try:
                    if plat == "linkedin":
                        res = await publish_linkedin(
                            client,
                            creds=creds,
                            text=str(snapshot.get("post_text") or ""),
                            image_bytes=image_bytes,
                            image_mime=image_mime,
                            linkedin_version=self._settings.linkedin_api_version,
                        )
                        channel_states["linkedin"] = "PUBLISHED"
                        channel_errors.pop("linkedin", None)
                        channel_ids["linkedin_post_id"] = res["id"]
                        li_patch: dict[str, Any] = {}
                        if res.get("refreshed_access_token"):
                            li_patch["linkedin_access_token"] = res["refreshed_access_token"]
                        if res.get("refreshed_refresh_token"):
                            li_patch["linkedin_refresh_token"] = res["refreshed_refresh_token"]
                        if li_patch:
                            self.save_credentials(li_patch)
                    elif plat == "twitter":
                        res = await publish_x(
                            client,
                            creds=creds,
                            text=str(snapshot.get("x_post_text") or snapshot.get("post_text") or ""),
                            image_bytes=image_bytes,
                            image_mime=image_mime,
                        )
                        channel_states["twitter"] = "PUBLISHED"
                        channel_errors.pop("twitter", None)
                        channel_ids["x_post_id"] = res["id"]
                        x_patch: dict[str, Any] = {}
                        if res.get("refreshed_access_token"):
                            x_patch["x_oauth2_access_token"] = res["refreshed_access_token"]
                        if res.get("refreshed_refresh_token"):
                            x_patch["x_oauth2_refresh_token"] = res["refreshed_refresh_token"]
                        if x_patch:
                            self.save_credentials(x_patch)
                    elif plat == "facebook":
                        res = await publish_facebook(
                            client,
                            creds=creds,
                            text=str(snapshot.get("facebook_post") or snapshot.get("post_text") or ""),
                            image_bytes=image_bytes,
                            image_mime=image_mime,
                        )
                        channel_states["facebook"] = "PUBLISHED"
                        channel_errors.pop("facebook", None)
                        channel_ids["facebook_post_id"] = res["id"]
                    elif plat == "instagram":
                        res = await publish_instagram(
                            client,
                            creds=creds,
                            caption=str(snapshot.get("instagram_caption") or snapshot.get("post_text") or ""),
                            public_image_url=public_img_url,
                            image_bytes=image_bytes,
                            image_mime=image_mime,
                            image_host=image_host,
                        )
                        channel_states["instagram"] = "PUBLISHED"
                        channel_errors.pop("instagram", None)
                        channel_ids["instagram_post_id"] = res["id"]
                    elif plat == "substack":
                        res = await publish_substack(
                            client,
                            creds=creds,
                            headline=snapshot.get("headline"),
                            article=snapshot.get("substack_article") or str(snapshot.get("post_text") or ""),
                            existing_substack_post_id=str(snapshot.get("substack_post_id") or "") or None,
                            image_bytes=image_bytes,
                            image_mime=image_mime,
                        )
                        channel_states["substack"] = str(res["status"])
                        channel_errors.pop("substack", None)
                        channel_ids["substack_url"] = str(res["url"])
                        if res.get("draft_id"):
                            channel_ids["substack_post_id"] = str(res["draft_id"])
                        if res.get("updated_cookie"):
                            self.save_credentials({"substack_session_cookie": str(res["updated_cookie"])})
                        permalink = str(res["url"])
                except Exception as exc:  # noqa: BLE001
                    channel_states[plat] = "FAILED"
                    channel_errors[plat] = str(exc)
        finally:
            if owns:
                await client.aclose()

        overall = compute_overall_status(platforms, channel_states)
        err_summary = " | ".join(f"{k}: {v}" for k, v in channel_errors.items() if v)
        with Session(self._engine) as db:
            rec = db.get(PostRecord, post_id)
            if rec is None:
                raise ValueError("Post not found")
            rec.status = overall
            rec.channel_states_json = json.dumps(channel_states)
            rec.channel_errors_json = json.dumps(channel_errors)
            rec.channel_ids_json = json.dumps({**_json_loads_safe(rec.channel_ids_json, {}), **channel_ids})
            rec.permalink = permalink
            rec.error = err_summary or None
            rec.updated_at = utc_now_iso()
            db.add(rec)
            db.commit()
            db.refresh(rec)
            serialized = serialize_post(rec)

        self._add_notification(
            event_type="PUBLISH_FAILED" if overall == "FAILED" else "PUBLISH_COMPLETE",
            title="Published Successfully" if overall == "PUBLISHED" else ("Substack Draft Created" if overall == "DRAFT_CREATED" else "Publish Finished"),
            message=err_summary or f"Processed across {', '.join(platforms)}.",
            post_id=post_id,
        )
        return serialized

    # ------------------------------------------------------------------
    # RAG Voice Memory + Generation + Vision + Covers + Pipeline
    # ------------------------------------------------------------------
    async def _load_voice_examples(self, query: str, top_k: int = 3) -> list[VoiceMemoryCandidate]:
        with Session(self._engine) as db:
            rows = list(
                db.exec(
                    select(PostRecord)
                    .where(PostRecord.status.in_(["PUBLISHED", "DRAFT_CREATED", "APPROVED", "AWAITING_APPROVAL"]))  # type: ignore[attr-defined]
                    .order_by(desc(PostRecord.created_at))
                    .limit(40)
                )
            )
        candidates = [
            VoiceMemoryCandidate(
                post_id=r.post_id,
                topic_label=r.topic_label or r.topic_key or "General",
                content=r.post_text,
                editorial_score=r.editorial_score if r.editorial_score is not None else 75,
            )
            for r in rows
            if (r.post_text or "").strip() and len(r.post_text.strip()) >= 80
        ]
        if not candidates:
            return []

        q_embed: list[float] | None = None
        c_embeds: list[list[float]] | None = None
        embeddings = await self._llm.embed([query] + [c.content[:500] for c in candidates[:12]])
        if embeddings and len(embeddings) >= 2:
            q_embed = embeddings[0]
            c_embeds = embeddings[1:]
        return retrieve_voice_examples(query, candidates[:12], top_k=top_k, query_embedding=q_embed, candidate_embeddings=c_embeds)

    async def generate_content(
        self,
        *,
        prompt: str,
        platforms: list[str],
        topic: str = "",
        tone: str = "",
        articles: list[SourceArticleInput] | None = None,
        use_voice_memory: bool = True,
        include_hooks: bool = True,
        model_override: str | None = None,
    ) -> GeneratedOmnichannelBundle:
        cfg = self.get_app_settings()
        voice_examples = await self._load_voice_examples(f"{topic} {prompt}") if use_voice_memory else []
        return await self._pipeline.generate_omnichannel(
            prompt=prompt,
            platforms=platforms,
            topic=topic,
            tone=tone,
            articles=articles,
            voice_examples=voice_examples,
            deep_model=model_override or str(cfg["llm_deep_model"]),
            fast_model=str(cfg["llm_fast_model"]),
            include_hooks=include_hooks,
        )

    async def refine_content(self, *, current_text: str, instruction: str, platform: str, tone: str = "") -> dict[str, Any]:
        cfg = self.get_app_settings()
        return await self._pipeline.refine_copy(
            current_text=current_text,
            instruction=instruction,
            platform=platform,
            tone=tone,
            fast_model=str(cfg["llm_fast_model"]),
        )

    async def analyze_vision_post(self, *, image_base64: str, user_hint: str = "", tone: str = "") -> VisionPostAnalysis:
        cfg = self.get_app_settings()
        return await self._pipeline.analyze_image_for_post(
            image_base64=image_base64,
            user_hint=user_hint,
            tone=tone,
            vision_model=str(cfg["llm_vision_model"]),
        )

    async def generate_cover(
        self,
        *,
        headline: str,
        prompt: str = "",
        badge: str = "POSTHUB",
        subtitle: str = "@postshub · Local Studio",
        theme_id: str = "midnight_cobalt",
        aspect_ratio: CoverAspectRatio = "16:9",
        backend: CoverBackendId | None = None,
        overlay_text: bool = True,
        auto_craft_prompt: bool = False,
        post_text: str = "",
        topic_label: str = "",
    ) -> dict[str, Any]:
        cfg = self.get_app_settings()
        chosen_backend: CoverBackendId = backend or cfg["cover_backend"]
        effective_prompt = prompt.strip()
        if chosen_backend != "pillow" and auto_craft_prompt and not effective_prompt and post_text.strip():
            effective_prompt = await self._pipeline.craft_image_prompt(
                post_text=post_text,
                topic_label=topic_label or badge,
                fast_model=str(cfg["llm_fast_model"]),
            )
        png, used_backend, width, height = await self._covers.generate(
            backend=chosen_backend,
            headline=headline,
            prompt=effective_prompt,
            badge=badge,
            subtitle=subtitle,
            theme_id=theme_id,
            aspect_ratio=aspect_ratio,
            overlay_text=overlay_text,
        )
        saved = self.save_media_bytes(
            data=png,
            mime_type="image/png",
            backend=used_backend,
            prompt=effective_prompt or headline,
            width=width,
            height=height,
        )
        saved["prompt"] = effective_prompt or headline
        return saved

    # ------------------------------------------------------------------
    # Feeds, Schedule, Automated Topic Pipeline, Backup, Analytics
    # ------------------------------------------------------------------
    def list_custom_feeds(self) -> list[dict[str, Any]]:
        with Session(self._engine) as db:
            rows = list(db.exec(select(CustomFeedRecord).order_by(desc(CustomFeedRecord.created_at))))
            return [r.model_dump() for r in rows]

    def add_custom_feed(self, *, label: str, url: str, feed_type: str = "rss", topic_key: str = "ai_engineering") -> dict[str, Any]:
        clean_url = assert_safe_public_https_url(url)
        rec = CustomFeedRecord(
            id=f"feed_{uuid.uuid4().hex[:10]}",
            label=label.strip()[:120] or clean_url,
            url=clean_url,
            feed_type="html" if feed_type == "html" else ("atom" if feed_type == "atom" else "rss"),
            topic_key=topic_key.strip() or "ai_engineering",
            enabled=True,
        )
        with Session(self._engine) as db:
            db.add(rec)
            db.commit()
            db.refresh(rec)
            return rec.model_dump()

    def delete_custom_feed(self, feed_id: str) -> bool:
        with Session(self._engine) as db:
            rec = db.get(CustomFeedRecord, feed_id)
            if rec is None:
                return False
            db.delete(rec)
            db.commit()
            return True

    async def fetch_curated_feeds(self, topic_key: str, *, custom_urls: list[str] | None = None) -> dict[str, Any]:
        with Session(self._engine) as db:
            db_feeds = list(db.exec(select(CustomFeedRecord).where(CustomFeedRecord.enabled == True)))  # noqa: E712
            history_rows = list(db.exec(select(ArticleHistoryRecord).order_by(desc(ArticleHistoryRecord.used_at)).limit(200)))

        custom_pairs: list[tuple[str, str]] = [
            (f.feed_type, f.url) for f in db_feeds if f.topic_key in (topic_key, "all", "")
        ]
        for u in custom_urls or []:
            custom_pairs.append(("rss", u))

        client, owns = self._get_http_client()
        try:
            fetched = await fetch_topic_feeds(topic_key, custom_urls=custom_pairs, client=client)
        finally:
            if owns:
                await client.aclose()

        raw_articles = fetched["articles"]
        assert isinstance(raw_articles, list)
        ranked, deduped_count = dedupe_and_rank_articles(
            raw_articles,
            topic_query=f"{fetched['topicLabel']} {fetched['angle']}",
            seen_url_hashes={h.url_hash for h in history_rows},
            seen_titles=[h.title for h in history_rows],
            limit=6,
        )
        return {
            "topicKey": fetched["topicKey"],
            "topicLabel": fetched["topicLabel"],
            "angle": fetched["angle"],
            "dedupedCount": deduped_count,
            "articles": [
                {
                    "title": a.title,
                    "link": a.link,
                    "summary": a.summary,
                    "source": a.source,
                    "relevance_score": a.relevance_score,
                }
                for a in ranked
            ],
        }

    def get_schedule(self) -> dict[str, Any]:
        with Session(self._engine) as db:
            rec = db.get(ScheduleRecord, "default")
            if rec is None:
                rec = ScheduleRecord(key="default")
                db.add(rec)
                db.commit()
                db.refresh(rec)
            return {
                "enabled": rec.enabled,
                "cron": rec.cron,
                "times": _json_loads_safe(rec.times_json, ["09:00"]),
                "timezone": rec.timezone,
                "active_topics": _json_loads_safe(rec.active_topics_json, ["ai", "ai_engineering", "data_engineering", "github"]),
                "platforms": _json_loads_safe(rec.platforms_json, ["linkedin", "twitter"]),
                "posts_per_day": rec.posts_per_day,
                "auto_publish_enabled": rec.auto_publish_enabled,
                "auto_publish_min_score": rec.auto_publish_min_score,
                "generate_cover": rec.generate_cover,
            }

    def save_schedule(self, patch: dict[str, Any]) -> dict[str, Any]:
        with Session(self._engine) as db:
            rec = db.get(ScheduleRecord, "default")
            if rec is None:
                rec = ScheduleRecord(key="default")
            if "enabled" in patch:
                rec.enabled = bool(patch["enabled"])
            if "cron" in patch and patch["cron"]:
                rec.cron = str(patch["cron"])
            if "times" in patch and isinstance(patch["times"], list):
                rec.times_json = json.dumps(patch["times"])
            if "timezone" in patch and patch["timezone"]:
                rec.timezone = str(patch["timezone"])
            if "active_topics" in patch and isinstance(patch["active_topics"], list):
                rec.active_topics_json = json.dumps(patch["active_topics"])
            if "platforms" in patch and isinstance(patch["platforms"], list):
                rec.platforms_json = json.dumps(patch["platforms"])
            if "posts_per_day" in patch and patch["posts_per_day"] is not None:
                rec.posts_per_day = max(1, min(6, int(patch["posts_per_day"])))
            if "auto_publish_enabled" in patch:
                rec.auto_publish_enabled = bool(patch["auto_publish_enabled"])
            if "auto_publish_min_score" in patch and patch["auto_publish_min_score"] is not None:
                rec.auto_publish_min_score = max(50, min(100, int(patch["auto_publish_min_score"])))
            if "generate_cover" in patch:
                rec.generate_cover = bool(patch["generate_cover"])
            rec.updated_at = utc_now_iso()
            db.add(rec)
            db.commit()
        return self.get_schedule()

    async def trigger_pipeline(self, topic_key: str, *, from_scheduler: bool = False) -> dict[str, Any]:
        """Execute full Fetch -> RAG Dedupe -> Local LLM -> Editorial Critic -> Cover -> Queue/Auto-Publish."""
        schedule = self.get_schedule()
        curated = await self.fetch_curated_feeds(topic_key)
        articles = [
            SourceArticleInput(title=a["title"], link=a.get("link", ""), summary=a.get("summary", ""))
            for a in curated["articles"]
        ]
        platforms = list(schedule.get("platforms") or ["linkedin", "twitter"])
        prompt = (
            f"Synthesize the most concrete engineering takeaways from these sources on {curated['topicLabel']} ({curated['angle']})."
            if articles
            else f"Share practical, specific technical insights on {curated['topicLabel']}: {curated['angle']}."
        )
        bundle = await self.generate_content(
            prompt=prompt,
            platforms=platforms,
            topic=str(curated["topicLabel"]),
            articles=articles,
            use_voice_memory=True,
            include_hooks=True,
        )

        headline = (
            bundle.substack_article.title
            if isinstance(bundle.substack_article, SubstackArticle)
            else (articles[0].title[:120] if articles else str(curated["topicLabel"]))
        )
        media_id: str | None = None
        image_url: str | None = None
        image_prompt: str | None = None
        if schedule.get("generate_cover", True):
            cover = await self.generate_cover(
                headline=headline,
                badge=str(curated["topicLabel"])[:24],
                post_text=bundle.platforms.get("linkedin") or next(iter(bundle.platforms.values()), prompt),
                topic_label=str(curated["topicLabel"]),
                auto_craft_prompt=True,
            )
            media_id = str(cover["media_id"])
            image_url = str(cover["image_url"])
            image_prompt = str(cover.get("prompt") or "")

        created = self.create_post(
            {
                "topic_key": curated["topicKey"],
                "topic_label": curated["topicLabel"],
                "headline": headline,
                "status": "AWAITING_APPROVAL",
                "post_text": bundle.platforms.get("linkedin") or next(iter(bundle.platforms.values()), prompt),
                "x_post_text": bundle.platforms.get("twitter"),
                "facebook_post": bundle.platforms.get("facebook"),
                "instagram_caption": bundle.platforms.get("instagram"),
                "substack_article": bundle.substack_article.model_dump() if bundle.substack_article else None,
                "platforms": platforms,
                "hook_variants": [h.model_dump() for h in bundle.hook_variants],
                "editorial_scorecard": bundle.scorecard.model_dump(),
                "editorial_score": bundle.scorecard.overall_score,
                "media_id": media_id,
                "image_url": image_url,
                "image_prompt": image_prompt,
            }
        )

        # Persist ingested article fingerprints for future Local RAG deduplication
        if articles:
            with Session(self._engine) as db:
                for art in articles[:5]:
                    if not art.link:
                        continue
                    fp = url_fingerprint(art.link)
                    if db.get(ArticleHistoryRecord, fp) is None:
                        db.add(
                            ArticleHistoryRecord(
                                url_hash=fp,
                                url=art.link,
                                title=art.title[:240],
                                topic_key=str(curated["topicKey"]),
                                post_id=created["post_id"],
                            )
                        )
                db.commit()

        should_auto_publish = (
            from_scheduler
            and bool(schedule.get("auto_publish_enabled"))
            and bundle.scorecard.passed
            and bundle.scorecard.overall_score >= int(schedule.get("auto_publish_min_score") or 85)
        )
        if should_auto_publish:
            created = await self.publish_post(created["post_id"])
        else:
            self._add_notification(
                event_type="DRAFTED",
                title="Local AI Draft Ready",
                message=f"{curated['topicLabel']} draft scored {bundle.scorecard.overall_score}/100 ({curated['dedupedCount']} duplicates filtered).",
                post_id=created["post_id"],
            )

        return {
            "postId": created["post_id"],
            "post": created,
            "dedupedCount": curated["dedupedCount"],
            "autoPublished": should_auto_publish,
        }

    def list_notifications(self, limit: int = 50) -> list[dict[str, Any]]:
        with Session(self._engine) as db:
            rows = list(db.exec(select(NotificationRecord).order_by(desc("created_at_ms")).limit(limit)))
            return [
                {
                    "id": r.id,
                    "event_type": r.event_type,
                    "title": r.title,
                    "message": r.message,
                    "post_id": r.post_id,
                    "read": r.read,
                    "created_at": r.created_at_ms,
                }
                for r in rows
            ]

    def mark_notifications_read(self, notification_id: str | None = None) -> None:
        with Session(self._engine) as db:
            if notification_id:
                rec = db.get(NotificationRecord, notification_id)
                if rec:
                    rec.read = True
                    db.add(rec)
            else:
                for rec in db.exec(select(NotificationRecord).where(NotificationRecord.read == False)):  # noqa: E712
                    rec.read = True
                    db.add(rec)
            db.commit()

    def get_analytics(self) -> dict[str, Any]:
        with Session(self._engine) as db:
            posts = list(db.exec(select(PostRecord)))
        by_status: dict[str, int] = {}
        by_topic: dict[str, int] = {}
        by_platform: dict[str, int] = {}
        scored_vals: list[int] = []
        for p in posts:
            by_status[p.status] = by_status.get(p.status, 0) + 1
            tk = p.topic_label or p.topic_key or "Manual"
            by_topic[tk] = by_topic.get(tk, 0) + 1
            for plat in _json_loads_safe(p.platforms_json, []):
                by_platform[plat] = by_platform.get(plat, 0) + 1
            if p.editorial_score is not None:
                scored_vals.append(p.editorial_score)
        published = by_status.get("PUBLISHED", 0) + by_status.get("DRAFT_CREATED", 0)
        pending = by_status.get("AWAITING_APPROVAL", 0) + by_status.get("DRAFTED", 0)
        avg_score = round(sum(scored_vals) / len(scored_vals)) if scored_vals else 0
        return {
            "total_posts": len(posts),
            "published_posts": published,
            "pending_approval": pending,
            "failed_posts": by_status.get("FAILED", 0),
            "avg_editorial_score": avg_score,
            "by_status": by_status,
            "by_topic": by_topic,
            "by_platform": by_platform,
        }

    def export_backup(self, *, include_credentials: bool = False, passphrase: str = "") -> dict[str, Any]:
        """Export portable `schema_version: 1` JSON; credentials require PBKDF2+Fernet passphrase encryption."""
        posts = self.list_posts(limit=1000)["items"]
        payload: dict[str, Any] = {
            "schema_version": 1,
            "app": "postshub",
            "exported_at": utc_now_iso(),
            "posts": posts,
            "schedule_config": self.get_schedule(),
            "custom_feeds": self.list_custom_feeds(),
            "notifications": self.list_notifications(100),
            "app_settings": self.get_app_settings(),
        }
        if include_credentials:
            raw_creds = self._load_raw_credentials()
            payload["encrypted_credentials"] = encrypt_backup_credentials(raw_creds, passphrase)
        return payload

    def import_backup(self, payload: dict[str, Any], *, passphrase: str = "") -> dict[str, int]:
        if payload.get("schema_version") != 1 or payload.get("app") != "postshub":
            raise ValueError("Invalid PostHub backup payload (expected schema_version=1, app='postshub').")
        imported_posts = 0
        for item in payload.get("posts") or []:
            if isinstance(item, dict) and item.get("post_id"):
                if self.get_post(str(item["post_id"])) is None:
                    self.create_post(item)
                    imported_posts += 1
        if isinstance(payload.get("schedule_config"), dict):
            self.save_schedule(payload["schedule_config"])
        imported_feeds = 0
        for feed in payload.get("custom_feeds") or []:
            if isinstance(feed, dict) and feed.get("url"):
                try:
                    self.add_custom_feed(
                        label=str(feed.get("label") or ""),
                        url=str(feed["url"]),
                        feed_type=str(feed.get("feed_type") or "rss"),
                        topic_key=str(feed.get("topic_key") or "ai_engineering"),
                    )
                    imported_feeds += 1
                except ValueError:
                    continue
        if isinstance(payload.get("encrypted_credentials"), dict):
            decrypted = decrypt_backup_credentials(payload["encrypted_credentials"], passphrase)
            self.save_credentials(decrypted)
        elif isinstance(payload.get("credentials"), dict):
            self.save_credentials(payload["credentials"])
        return {"imported_posts": imported_posts, "imported_feeds": imported_feeds}

    def clear_all_data(self) -> None:
        with Session(self._engine) as db:
            for model_cls in (
                PostRecord,
                MediaRecord,
                EncryptedCredentialRecord,
                ScheduleRecord,
                CustomFeedRecord,
                NotificationRecord,
                ArticleHistoryRecord,
            ):
                for row in db.exec(select(model_cls)):
                    db.delete(row)
            db.commit()
        for f in self._media_dir.glob("*"):
            if f.is_file():
                f.unlink(missing_ok=True)

    def cover_backends_info(self) -> dict[str, Any]:
        return detect_cover_backends()
