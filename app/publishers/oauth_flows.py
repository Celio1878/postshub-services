"""Local BYO OAuth 2.0 PKCE + OAuth 1.0a flows and account discovery for LinkedIn, X, and Meta."""

from __future__ import annotations

import base64
import hashlib
import secrets
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qs, quote, urlencode

import httpx

from app.core.config import Settings
from app.publishers.channels import META_GRAPH, build_oauth1_header

LINKEDIN_AUTH_URL = "https://www.linkedin.com/oauth/v2/authorization"
LINKEDIN_TOKEN_URL = "https://www.linkedin.com/oauth/v2/accessToken"
LINKEDIN_USERINFO_URL = "https://api.linkedin.com/v2/userinfo"
LINKEDIN_ME_URL = "https://api.linkedin.com/v2/me"

X_OAUTH2_AUTH_URL = "https://x.com/i/oauth2/authorize"
X_OAUTH2_TOKEN_URL = "https://api.x.com/2/oauth2/token"
X_USERS_ME_URL = "https://api.x.com/2/users/me"
X_REQUEST_TOKEN_URL = "https://api.twitter.com/oauth/request_token"
X_AUTHENTICATE_URL = "https://api.twitter.com/oauth/authenticate"
X_ACCESS_TOKEN_URL = "https://api.twitter.com/oauth/access_token"

FB_AUTH_URL = "https://www.facebook.com/v21.0/dialog/oauth"


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def generate_pkce_pair() -> tuple[str, str]:
    """Generate `(code_verifier, S256 code_challenge)` for OAuth 2.0 PKCE."""
    verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return verifier, _b64url(digest)


@dataclass
class PendingOAuthSession:
    """Ephemeral in-memory OAuth state stored strictly for the local loopback session (15-min TTL)."""

    platform: str
    state: str
    client_id: str
    client_secret: str
    redirect_uri: str
    code_verifier: str = ""
    oauth_token_secret: str = ""
    source: str = "web"
    created_at: float = field(default_factory=time.time)


class LocalOAuthStateStore:
    """Ephemeral OAuth state registry with automatic expiration."""

    def __init__(self, ttl_sec: int = 900) -> None:
        self._ttl = ttl_sec
        self._sessions: dict[str, PendingOAuthSession] = {}

    def put(self, session: PendingOAuthSession) -> None:
        self._purge()
        self._sessions[session.state] = session

    def pop(self, state: str) -> PendingOAuthSession | None:
        self._purge()
        return self._sessions.pop(state, None)

    def _purge(self) -> None:
        cutoff = time.time() - self._ttl
        stale = [k for k, v in self._sessions.items() if v.created_at < cutoff]
        for k in stale:
            self._sessions.pop(k, None)


def resolve_oauth_app_creds(
    platform: str,
    creds: dict[str, Any],
    settings: Settings,
) -> tuple[str, str, str]:
    """Resolve `(client_id, client_secret, source)` from vault BYO keys or local `.env` settings."""
    p = "twitter" if platform == "x" else platform
    if p == "linkedin":
        cid = str(creds.get("linkedin_client_id") or settings.linkedin_client_id or "").strip()
        csec = str(creds.get("linkedin_client_secret") or settings.linkedin_client_secret or "").strip()
        src = "vault" if creds.get("linkedin_client_id") else ("env" if settings.linkedin_client_id else "none")
        return cid, csec, src
    if p in ("meta", "facebook", "instagram"):
        cid = str(creds.get("facebook_app_id") or settings.facebook_app_id or "").strip()
        csec = str(creds.get("facebook_app_secret") or settings.facebook_app_secret or "").strip()
        src = "vault" if creds.get("facebook_app_id") else ("env" if settings.facebook_app_id else "none")
        return cid, csec, src
    if p == "twitter":
        cid = str(creds.get("x_client_id") or settings.x_client_id or "").strip()
        csec = str(creds.get("x_client_secret") or settings.x_client_secret or "").strip()
        src = "vault" if creds.get("x_client_id") else ("env" if settings.x_client_id else "none")
        return cid, csec, src
    if p == "twitter_oauth1":
        cid = str(creds.get("x_consumer_key") or settings.x_consumer_key or "").strip()
        csec = str(creds.get("x_consumer_key_secret") or settings.x_consumer_key_secret or "").strip()
        src = "vault" if creds.get("x_consumer_key") else ("env" if settings.x_consumer_key else "none")
        return cid, csec, src
    return "", "", "none"


def build_linkedin_auth_url(client_id: str, redirect_uri: str, state: str) -> str:
    q = urlencode(
        {
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "scope": "openid profile w_member_social email",
            "state": state,
        }
    )
    return f"{LINKEDIN_AUTH_URL}?{q}"


def build_x_oauth2_auth_url(client_id: str, redirect_uri: str, state: str, code_challenge: str) -> str:
    q = urlencode(
        {
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "scope": "tweet.read tweet.write users.read media.write offline.access",
            "state": state,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }
    )
    return f"{X_OAUTH2_AUTH_URL}?{q}"


def build_meta_auth_url(app_id: str, redirect_uri: str, state: str) -> str:
    q = urlencode(
        {
            "client_id": app_id,
            "redirect_uri": redirect_uri,
            "state": state,
            "scope": "pages_show_list,pages_read_engagement,pages_manage_posts,instagram_basic,instagram_content_publish,business_management",
        }
    )
    return f"{FB_AUTH_URL}?{q}"


async def discover_linkedin_identity(
    client: httpx.AsyncClient,
    access_token: str,
    *,
    linkedin_version: str = "202604",
) -> dict[str, str]:
    """Resolve LinkedIn `author_urn` via `/v2/userinfo` with `/v2/me` fallback."""
    tok = access_token.strip()
    r = await client.get(LINKEDIN_USERINFO_URL, headers={"Authorization": f"Bearer {tok}"}, timeout=15.0)
    if r.is_success:
        data = r.json()
        sub = str(data.get("sub") or "").strip()
        if sub:
            name = str(data.get("name") or f"{data.get('given_name', '')} {data.get('family_name', '')}".strip() or "LinkedIn User")
            return {"authorUrn": f"urn:li:person:{sub}", "name": name, "sub": sub}

    me = await client.get(
        LINKEDIN_ME_URL,
        headers={"Authorization": f"Bearer {tok}", "LinkedIn-Version": linkedin_version},
        timeout=15.0,
    )
    if me.is_success:
        mdata = me.json()
        pid = str(mdata.get("id") or "").strip()
        if pid:
            name = f"{mdata.get('localizedFirstName', '')} {mdata.get('localizedLastName', '')}".strip() or "LinkedIn User"
            return {"authorUrn": f"urn:li:person:{pid}", "name": name, "sub": pid}

    raise ValueError(f"LinkedIn identity discovery failed ({r.status_code})")


async def upgrade_meta_user_token(
    client: httpx.AsyncClient,
    *,
    short_or_user_token: str,
    app_id: str,
    app_secret: str,
) -> tuple[str, bool]:
    """Upgrade a short-lived Meta user token to a 60-day long-lived user token (yields permanent Page tokens)."""
    if not (short_or_user_token and app_id and app_secret):
        return short_or_user_token, False
    r = await client.get(
        f"{META_GRAPH}/oauth/access_token",
        params={
            "grant_type": "fb_exchange_token",
            "client_id": app_id,
            "client_secret": app_secret,
            "fb_exchange_token": short_or_user_token,
        },
        timeout=20.0,
    )
    if r.is_success:
        tok = str(r.json().get("access_token") or "").strip()
        if tok:
            return tok, True
    return short_or_user_token, False


async def discover_meta_accounts(
    client: httpx.AsyncClient,
    *,
    access_token: str,
    preferred_page_id: str | None = None,
) -> dict[str, Any]:
    """Discover Facebook Pages & linked Instagram Business Accounts with direct Page Token `/me` fallback."""
    clean_tok = access_token.strip()
    pages: list[dict[str, Any]] = []

    r = await client.get(
        f"{META_GRAPH}/me/accounts",
        params={"fields": "id,name,access_token,instagram_business_account{id,username}", "access_token": clean_tok},
        timeout=20.0,
    )
    if r.is_success:
        for item in r.json().get("data") or []:
            ig = item.get("instagram_business_account") or {}
            ig_id = str(ig.get("id") or "")
            pages.append(
                {
                    "id": str(item.get("id") or ""),
                    "name": str(item.get("name") or "Facebook Page"),
                    "access_token": str(item.get("access_token") or clean_tok),
                    "has_instagram": bool(ig_id),
                    "instagram_id": ig_id,
                    "instagram_username": str(ig.get("username") or ""),
                }
            )

    if not pages:
        me = await client.get(
            f"{META_GRAPH}/me",
            params={"fields": "id,name,instagram_business_account{id,username}", "access_token": clean_tok},
            timeout=20.0,
        )
        if me.is_success and me.json().get("id"):
            mdata = me.json()
            ig = mdata.get("instagram_business_account") or {}
            ig_id = str(ig.get("id") or "")
            pages.append(
                {
                    "id": str(mdata["id"]),
                    "name": str(mdata.get("name") or "Facebook Page"),
                    "access_token": clean_tok,
                    "has_instagram": bool(ig_id),
                    "instagram_id": ig_id,
                    "instagram_username": str(ig.get("username") or ""),
                }
            )

    if not pages:
        raise ValueError(f"Meta Page lookup failed ({r.status_code}): no manageable Facebook Pages found.")

    selected = next((p for p in pages if preferred_page_id and p["id"] == preferred_page_id), pages[0])
    out: dict[str, Any] = {
        "facebook_page_id": selected["id"],
        "facebook_access_token": selected["access_token"] or clean_tok,
        "facebook_page_name": selected["name"],
        "pages": pages,
    }
    if selected["has_instagram"]:
        out["instagram_account_id"] = selected["instagram_id"]
        out["instagram_access_token"] = selected["access_token"] or clean_tok
        out["instagram_username"] = selected["instagram_username"]
    return out


async def start_x_oauth1(
    client: httpx.AsyncClient,
    *,
    consumer_key: str,
    consumer_secret: str,
    callback_url: str,
    state: str,
) -> dict[str, str]:
    """Start 3-legged X OAuth 1.0a with automatic fallback to `oob` 7-digit PIN."""
    mode = "redirect" if callback_url and callback_url != "oob" else "oob"
    effective_cb = callback_url
    if mode == "redirect" and state:
        sep = "&" if "?" in callback_url else "?"
        effective_cb = f"{callback_url}{sep}state={quote(state, safe='')}"

    async def _req(cb: str) -> httpx.Response:
        auth = build_oauth1_header(
            method="POST",
            url=X_REQUEST_TOKEN_URL,
            consumer_key=consumer_key,
            consumer_secret=consumer_secret,
            extra_params={"oauth_callback": cb},
        )
        return await client.post(
            X_REQUEST_TOKEN_URL,
            headers={"Authorization": auth, "Content-Type": "application/x-www-form-urlencoded"},
            timeout=15.0,
        )

    resp = await _req(effective_cb)
    if not resp.is_success and mode != "oob" and ("415" in resp.text or "Callback URL" in resp.text):
        mode = "oob"
        resp = await _req("oob")
    if not resp.is_success:
        raise ValueError(f"X OAuth 1.0a request_token failed ({resp.status_code}): {resp.text[:200]}")

    parsed = {k: v[0] for k, v in parse_qs(resp.text).items() if v}
    oauth_token = parsed.get("oauth_token", "")
    oauth_secret = parsed.get("oauth_token_secret", "")
    if not oauth_token or not oauth_secret:
        raise ValueError("X did not return OAuth 1.0a request token.")
    return {
        "auth_url": f"{X_AUTHENTICATE_URL}?oauth_token={quote(oauth_token)}",
        "oauth_token": oauth_token,
        "oauth_token_secret": oauth_secret,
        "mode": mode,
    }


async def exchange_x_oauth1(
    client: httpx.AsyncClient,
    *,
    consumer_key: str,
    consumer_secret: str,
    oauth_token: str,
    oauth_token_secret: str,
    oauth_verifier: str,
) -> dict[str, str]:
    """Exchange X OAuth 1.0a verifier/PIN for permanent user access token & secret."""
    auth = build_oauth1_header(
        method="POST",
        url=X_ACCESS_TOKEN_URL,
        consumer_key=consumer_key,
        consumer_secret=consumer_secret,
        token=oauth_token,
        token_secret=oauth_token_secret,
        extra_params={"oauth_verifier": oauth_verifier},
    )
    resp = await client.post(
        X_ACCESS_TOKEN_URL,
        headers={"Authorization": auth, "Content-Type": "application/x-www-form-urlencoded"},
        data={"oauth_verifier": oauth_verifier},
        timeout=15.0,
    )
    if not resp.is_success:
        raise ValueError(f"X OAuth 1.0a exchange failed ({resp.status_code}): {resp.text[:200]}")
    parsed = {k: v[0] for k, v in parse_qs(resp.text).items() if v}
    tok = parsed.get("oauth_token", "")
    sec = parsed.get("oauth_token_secret", "")
    if not tok or not sec:
        raise ValueError("X did not return OAuth 1.0a access tokens.")
    return {
        "x_access_token": tok,
        "x_access_token_secret": sec,
        "x_username": parsed.get("screen_name", ""),
    }
