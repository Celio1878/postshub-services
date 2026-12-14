"""Direct local HTTP publishers, credential verification, media upload, and Substack step-up reauth."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import re
import secrets
import time
from typing import Any
from urllib.parse import parse_qsl, quote, urlparse

import httpx

from app.publishers.substack_prosemirror import (
    assert_valid_ascii_secret,
    html_to_prosemirror_doc,
    html_to_prosemirror_json,
    parse_substack_session_input,
    sanitize_ascii_header_value,
)

LINKEDIN_VERSION = "202604"
META_GRAPH = "https://graph.facebook.com/v21.0"
DEFAULT_BROWSER_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def compute_overall_status(platforms: list[str], channel_states: dict[str, str]) -> str:
    """Compute overall post status while preserving `DRAFT_CREATED` distinct from `PUBLISHED`."""
    if not platforms:
        return "FAILED"
    ok_count = 0
    draft_only_count = 0
    failed_count = 0
    for plat in platforms:
        st = channel_states.get(plat, "FAILED")
        if st == "PUBLISHED":
            ok_count += 1
        elif st == "DRAFT_CREATED":
            ok_count += 1
            draft_only_count += 1
        else:
            failed_count += 1

    if failed_count == 0 and draft_only_count == len(platforms):
        return "DRAFT_CREATED"
    if failed_count == 0:
        return "PUBLISHED"
    if ok_count > 0:
        return "PARTIALLY_PUBLISHED"
    return "FAILED"


def _pct(value: str) -> str:
    return quote(value, safe="~")


def build_oauth1_header(
    *,
    method: str,
    url: str,
    consumer_key: str,
    consumer_secret: str,
    token: str = "",
    token_secret: str = "",
    extra_params: dict[str, str] | None = None,
) -> str:
    """Build RFC 5849 OAuth 1.0a HMAC-SHA1 Authorization header for X API."""
    oauth_params: dict[str, str] = {
        "oauth_consumer_key": consumer_key,
        "oauth_nonce": secrets.token_hex(12),
        "oauth_signature_method": "HMAC-SHA1",
        "oauth_timestamp": str(int(time.time())),
        "oauth_version": "1.0",
    }
    if token:
        oauth_params["oauth_token"] = token
    if extra_params:
        oauth_params.update(extra_params)

    parsed = urlparse(url)
    all_params: list[tuple[str, str]] = list(oauth_params.items()) + parse_qsl(parsed.query, keep_blank_values=True)
    all_params.sort(key=lambda kv: (kv[0], kv[1]))
    param_str = "&".join(f"{_pct(k)}={_pct(v)}" for k, v in all_params)
    base_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
    base_string = f"{method.upper()}&{_pct(base_url)}&{_pct(param_str)}"
    signing_key = f"{_pct(consumer_secret)}&{_pct(token_secret)}"
    digest = hmac.new(signing_key.encode("utf-8"), base_string.encode("utf-8"), hashlib.sha1).digest()
    oauth_params["oauth_signature"] = base64.b64encode(digest).decode("ascii")
    pairs = ", ".join(f'{_pct(k)}="{_pct(oauth_params[k])}"' for k in sorted(oauth_params))
    return f"OAuth {pairs}"


def extract_substack_cookie(raw: str) -> str:
    """Extract clean `substack.sid` value from raw cookie header, cURL command, or plain string."""
    return parse_substack_session_input(raw).get("cookie", "")


def normalize_substack_host(pub_id_or_url: str) -> str:
    """Normalize Substack publication subdomain or custom domain to hostname."""
    clean = re.sub(r"^https?://", "", (pub_id_or_url or "").strip()).rstrip("/").split("/")[0]
    return clean if "." in clean else f"{clean}.substack.com"


def build_substack_headers(
    creds: dict[str, Any],
    *,
    host: str = "substack.com",
    cookie_override: str = "",
    connect_sid_override: str = "",
    user_agent_override: str = "",
) -> dict[str, str]:
    """Build Substack HTTP headers with validated ASCII cookies and a sanitized browser User-Agent."""
    raw_cookie = cookie_override or str(creds.get("substack_session_cookie") or "")
    cookie = assert_valid_ascii_secret(extract_substack_cookie(raw_cookie), "Substack session cookie")
    raw_connect = connect_sid_override or str(creds.get("substack_connect_sid") or "")
    connect_sid = assert_valid_ascii_secret(raw_connect, "Substack connect.sid") if raw_connect.strip() else cookie
    ua = sanitize_ascii_header_value(
        user_agent_override or str(creds.get("substack_user_agent") or ""),
        fallback=DEFAULT_BROWSER_UA,
    )
    headers: dict[str, str] = {
        "User-Agent": ua,
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Cookie": f"substack.sid={cookie}; connect.sid={connect_sid}",
    }
    if host != "substack.com":
        headers["Origin"] = f"https://{host}"
        headers["Referer"] = f"https://{host}/publish/post"
    return headers


def _extract_set_cookie_sid(resp: httpx.Response) -> str | None:
    for header_val in resp.headers.get_list("set-cookie"):
        match = re.search(r"substack\.sid=([^;\s]+)", header_val)
        if match and match.group(1).strip():
            return match.group(1).strip()
    return None


async def _upload_public_image_if_configured(
    client: httpx.AsyncClient,
    *,
    image_bytes: bytes | None,
    mime_type: str,
    image_host: dict[str, str],
) -> str | None:
    if not image_bytes:
        return None
    provider = image_host.get("provider", "none")
    b64 = base64.b64encode(image_bytes).decode("ascii")
    if provider == "cloudinary" and image_host.get("cloudinary_cloud_name") and image_host.get("cloudinary_upload_preset"):
        resp = await client.post(
            f"https://api.cloudinary.com/v1_1/{image_host['cloudinary_cloud_name']}/image/upload",
            data={
                "file": f"data:{mime_type};base64,{b64}",
                "upload_preset": image_host["cloudinary_upload_preset"],
            },
            timeout=30.0,
        )
        if resp.is_success:
            return str(resp.json().get("secure_url") or "") or None
    if provider == "imgbb" and image_host.get("imgbb_api_key"):
        resp = await client.post(
            "https://api.imgbb.com/1/upload",
            data={"key": image_host["imgbb_api_key"], "image": b64},
            timeout=30.0,
        )
        if resp.is_success:
            return str((resp.json().get("data") or {}).get("url") or "") or None
    return None


async def _upload_linkedin_ugc_image(
    client: httpx.AsyncClient,
    *,
    token: str,
    author_urn: str,
    image_bytes: bytes,
    image_mime: str,
) -> str | None:
    reg = await client.post(
        "https://api.linkedin.com/v2/assets?action=registerUpload",
        headers={
            "Authorization": f"Bearer {token}",
            "X-Restli-Protocol-Version": "2.0.0",
            "Content-Type": "application/json",
        },
        json={
            "registerUploadRequest": {
                "recipes": ["urn:li:digitalmediaRecipe:feedshare-image"],
                "owner": author_urn,
                "serviceRelationships": [{"relationshipType": "OWNER", "identifier": "urn:li:userGeneratedContent"}],
            }
        },
        timeout=20.0,
    )
    if not reg.is_success:
        return None
    val = reg.json().get("value") or {}
    asset = str(val.get("asset") or "")
    upload_url = str(
        ((val.get("uploadMechanism") or {}).get("com.linkedin.digitalmedia.uploading.MediaUploadHttpRequest") or {}).get(
            "uploadUrl"
        )
        or ""
    )
    if not (asset and upload_url):
        return None
    put_resp = await client.put(
        upload_url,
        headers={"Authorization": f"Bearer {token}", "Content-Type": image_mime},
        content=image_bytes,
        timeout=30.0,
    )
    return asset if put_resp.is_success else None


async def publish_linkedin(
    client: httpx.AsyncClient,
    *,
    creds: dict[str, Any],
    text: str,
    image_bytes: bytes | None = None,
    image_mime: str = "image/png",
    linkedin_version: str = LINKEDIN_VERSION,
) -> dict[str, str]:
    """Publish to LinkedIn via `/rest/posts` with `/v2/ugcPosts` fallback (400/426/403/404) and token refresh."""
    token_raw = str(creds.get("linkedin_access_token") or "").strip()
    author_urn = str(creds.get("linkedin_author_urn") or "").strip()
    if not token_raw or not author_urn:
        raise ValueError("LinkedIn credentials are not configured.")
    token = assert_valid_ascii_secret(token_raw, "LinkedIn access token")

    refreshed_token = ""
    refreshed_refresh = ""

    async def _attempt(active_token: str) -> str:
        image_urn: str | None = None
        if image_bytes:
            init_resp = await client.post(
                "https://api.linkedin.com/rest/images?action=initializeUpload",
                headers={
                    "Authorization": f"Bearer {active_token}",
                    "LinkedIn-Version": linkedin_version,
                    "X-Restli-Protocol-Version": "2.0.0",
                    "Content-Type": "application/json",
                },
                json={"initializeUploadRequest": {"owner": author_urn}},
                timeout=20.0,
            )
            if init_resp.is_success:
                val = init_resp.json().get("value") or {}
                upload_url = val.get("uploadUrl")
                img_id = val.get("image")
                if upload_url and img_id:
                    put_resp = await client.put(
                        upload_url,
                        headers={"Authorization": f"Bearer {active_token}", "Content-Type": image_mime},
                        content=image_bytes,
                        timeout=30.0,
                    )
                    if put_resp.is_success:
                        image_urn = str(img_id)

        rest_body: dict[str, Any] = {
            "author": author_urn,
            "commentary": text,
            "visibility": "PUBLIC",
            "distribution": {"feedDistribution": "MAIN_FEED", "targetEntities": [], "thirdPartyDistributionChannels": []},
            "lifecycleState": "PUBLISHED",
            "isReshareDisabledByAuthor": False,
        }
        if image_urn:
            rest_body["content"] = {"media": {"id": image_urn}}

        resp = await client.post(
            "https://api.linkedin.com/rest/posts",
            headers={
                "Authorization": f"Bearer {active_token}",
                "LinkedIn-Version": linkedin_version,
                "X-Restli-Protocol-Version": "2.0.0",
                "Content-Type": "application/json",
            },
            json=rest_body,
            timeout=20.0,
        )
        if resp.is_success:
            return resp.headers.get("x-restli-id") or str(resp.json().get("id") or "published")

        if resp.status_code == 401:
            raise PermissionError("LINKEDIN_401")

        if resp.status_code in (400, 403, 404, 426):
            ugc_asset: str | None = None
            if image_bytes:
                ugc_asset = await _upload_linkedin_ugc_image(
                    client,
                    token=active_token,
                    author_urn=author_urn,
                    image_bytes=image_bytes,
                    image_mime=image_mime,
                )
            share_content: dict[str, Any] = {
                "shareCommentary": {"text": text},
                "shareMediaCategory": "IMAGE" if ugc_asset else "NONE",
            }
            if ugc_asset:
                share_content["media"] = [{"status": "READY", "media": ugc_asset}]
            ugc_resp = await client.post(
                "https://api.linkedin.com/v2/ugcPosts",
                headers={
                    "Authorization": f"Bearer {active_token}",
                    "X-Restli-Protocol-Version": "2.0.0",
                    "Content-Type": "application/json",
                },
                json={
                    "author": author_urn,
                    "lifecycleState": "PUBLISHED",
                    "specificContent": {"com.linkedin.ugc.ShareContent": share_content},
                    "visibility": {"com.linkedin.ugc.MemberNetworkVisibility": "PUBLIC"},
                },
                timeout=20.0,
            )
            if ugc_resp.is_success:
                return ugc_resp.headers.get("x-restli-id") or str(ugc_resp.json().get("id") or "published")
            if ugc_resp.status_code == 401:
                raise PermissionError("LINKEDIN_401")
            raise RuntimeError(f"LinkedIn publish failed ({ugc_resp.status_code}): {ugc_resp.text[:200]}")

        raise RuntimeError(f"LinkedIn publish failed ({resp.status_code}): {resp.text[:200]}")

    try:
        post_id = await _attempt(token)
    except PermissionError:
        refresh = str(creds.get("linkedin_refresh_token") or "").strip()
        client_id = str(creds.get("linkedin_client_id") or "").strip()
        client_secret = str(creds.get("linkedin_client_secret") or "").strip()
        if not (refresh and client_id and client_secret):
            raise RuntimeError("LinkedIn token expired; reconnect in Settings.") from None
        ref_resp = await client.post(
            "https://www.linkedin.com/oauth/v2/accessToken",
            data={
                "grant_type": "refresh_token",
                "refresh_token": refresh,
                "client_id": client_id,
                "client_secret": client_secret,
            },
            timeout=15.0,
        )
        if not ref_resp.is_success:
            raise RuntimeError(f"LinkedIn token refresh failed ({ref_resp.status_code}).") from None
        ref_data = ref_resp.json()
        refreshed_token = str(ref_data.get("access_token") or "")
        refreshed_refresh = str(ref_data.get("refresh_token") or "")
        if not refreshed_token:
            raise RuntimeError("LinkedIn token refresh returned no access_token.") from None
        post_id = await _attempt(refreshed_token)

    result = {"id": post_id}
    if refreshed_token:
        result["refreshed_access_token"] = refreshed_token
    if refreshed_refresh:
        result["refreshed_refresh_token"] = refreshed_refresh
    return result


async def _refresh_x_oauth2(client: httpx.AsyncClient, creds: dict[str, Any]) -> tuple[str, str]:
    refresh_tok = str(creds.get("x_oauth2_refresh_token") or "").strip()
    client_id = str(creds.get("x_client_id") or "").strip()
    client_secret = str(creds.get("x_client_secret") or "").strip()
    if not (refresh_tok and client_id):
        raise RuntimeError("X OAuth 2.0 token expired; reconnect in Settings.")
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    if client_secret:
        b64 = base64.b64encode(f"{client_id}:{client_secret}".encode()).decode("ascii")
        headers["Authorization"] = f"Basic {b64}"
    resp = await client.post(
        "https://api.x.com/2/oauth2/token",
        headers=headers,
        data={"grant_type": "refresh_token", "refresh_token": refresh_tok, "client_id": client_id},
        timeout=15.0,
    )
    if not resp.is_success:
        raise RuntimeError(f"X token refresh failed ({resp.status_code}).")
    data = resp.json()
    new_access = str(data.get("access_token") or "")
    new_refresh = str(data.get("refresh_token") or "")
    if not new_access:
        raise RuntimeError("X token refresh returned no access_token.")
    return new_access, new_refresh


async def _upload_x_media(
    client: httpx.AsyncClient,
    *,
    creds: dict[str, Any],
    image_bytes: bytes,
    image_mime: str,
    oauth2_token: str | None = None,
) -> str | None:
    if oauth2_token:
        resp = await client.post(
            "https://api.x.com/2/media/upload",
            headers={"Authorization": f"Bearer {oauth2_token}"},
            data={"media_category": "tweet_image"},
            files={"media": ("cover.png", image_bytes, image_mime)},
            timeout=30.0,
        )
        if resp.is_success:
            data = resp.json()
            media_id = (data.get("data") or {}).get("id") or data.get("media_id_string")
            return str(media_id) if media_id else None
        return None

    upload_url = "https://upload.twitter.com/1.1/media/upload.json"
    auth = build_oauth1_header(
        method="POST",
        url=upload_url,
        consumer_key=str(creds["x_consumer_key"]),
        consumer_secret=str(creds["x_consumer_key_secret"]),
        token=str(creds["x_access_token"]),
        token_secret=str(creds["x_access_token_secret"]),
    )
    resp = await client.post(
        upload_url,
        headers={"Authorization": auth},
        files={"media": ("cover.png", image_bytes, image_mime)},
        timeout=30.0,
    )
    if resp.is_success:
        data = resp.json()
        media_id = data.get("media_id_string") or data.get("media_id")
        return str(media_id) if media_id else None
    return None


async def publish_x(
    client: httpx.AsyncClient,
    *,
    creds: dict[str, Any],
    text: str,
    image_bytes: bytes | None = None,
    image_mime: str = "image/png",
) -> dict[str, str]:
    """Publish to X (Twitter) with optional image upload and automatic OAuth 2.0 token refresh."""
    url = "https://api.x.com/2/tweets"
    oauth2_raw = str(creds.get("x_oauth2_access_token") or "").strip()
    oauth2 = assert_valid_ascii_secret(oauth2_raw, "X OAuth 2.0 access token") if oauth2_raw else ""
    refreshed_access = ""
    refreshed_refresh = ""

    if oauth2:
        async def _post_oauth2(tok: str) -> httpx.Response:
            media_id: str | None = None
            if image_bytes:
                media_id = await _upload_x_media(
                    client, creds=creds, image_bytes=image_bytes, image_mime=image_mime, oauth2_token=tok
                )
            body: dict[str, Any] = {"text": text[:280]}
            if media_id:
                body["media"] = {"media_ids": [media_id]}
            return await client.post(
                url,
                headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
                json=body,
                timeout=20.0,
            )

        resp = await _post_oauth2(oauth2)
        if resp.status_code == 401 and creds.get("x_oauth2_refresh_token"):
            refreshed_access, refreshed_refresh = await _refresh_x_oauth2(client, creds)
            resp = await _post_oauth2(refreshed_access)
    elif all(creds.get(k) for k in ("x_consumer_key", "x_consumer_key_secret", "x_access_token", "x_access_token_secret")):
        ck = assert_valid_ascii_secret(str(creds["x_consumer_key"]), "X consumer key")
        cs = assert_valid_ascii_secret(str(creds["x_consumer_key_secret"]), "X consumer secret")
        at = assert_valid_ascii_secret(str(creds["x_access_token"]), "X access token")
        ats = assert_valid_ascii_secret(str(creds["x_access_token_secret"]), "X access token secret")
        media_id = None
        if image_bytes:
            media_id = await _upload_x_media(
                client,
                creds={**creds, "x_consumer_key": ck, "x_consumer_key_secret": cs, "x_access_token": at, "x_access_token_secret": ats},
                image_bytes=image_bytes,
                image_mime=image_mime,
            )
        x_body: dict[str, Any] = {"text": text[:280]}
        if media_id:
            x_body["media"] = {"media_ids": [media_id]}
        auth = build_oauth1_header(
            method="POST",
            url=url,
            consumer_key=ck,
            consumer_secret=cs,
            token=at,
            token_secret=ats,
        )
        resp = await client.post(
            url,
            headers={"Authorization": auth, "Content-Type": "application/json"},
            json=x_body,
            timeout=20.0,
        )
    else:
        raise ValueError("X (Twitter) credentials are not configured.")

    if not resp.is_success:
        raise RuntimeError(f"X publish failed ({resp.status_code}): {resp.text[:200]}")
    tweet_id = str((resp.json().get("data") or {}).get("id") or "published")
    out: dict[str, str] = {"id": tweet_id}
    if refreshed_access:
        out["refreshed_access_token"] = refreshed_access
    if refreshed_refresh:
        out["refreshed_refresh_token"] = refreshed_refresh
    return out


async def publish_facebook(
    client: httpx.AsyncClient,
    *,
    creds: dict[str, Any],
    text: str,
    image_bytes: bytes | None = None,
    image_mime: str = "image/png",
) -> dict[str, str]:
    """Publish text or photo to a Facebook Page via Meta Graph API v21.0."""
    token_raw = str(creds.get("facebook_access_token") or "").strip()
    page_id = str(creds.get("facebook_page_id") or "").strip()
    if not token_raw or not page_id:
        raise ValueError("Facebook Page credentials are not configured.")
    token = assert_valid_ascii_secret(token_raw, "Facebook Page access token")

    if image_bytes:
        resp = await client.post(
            f"{META_GRAPH}/{page_id}/photos",
            data={"message": text, "access_token": token},
            files={"source": ("cover.png", image_bytes, image_mime)},
            timeout=30.0,
        )
    else:
        resp = await client.post(
            f"{META_GRAPH}/{page_id}/feed",
            data={"message": text, "access_token": token},
            timeout=20.0,
        )
    if not resp.is_success:
        raise RuntimeError(f"Facebook publish failed ({resp.status_code}): {resp.text[:200]}")
    data = resp.json()
    return {"id": str(data.get("post_id") or data.get("id") or "published")}


async def publish_instagram(
    client: httpx.AsyncClient,
    *,
    creds: dict[str, Any],
    caption: str,
    public_image_url: str | None = None,
    image_bytes: bytes | None = None,
    image_mime: str = "image/png",
    image_host: dict[str, str] | None = None,
    poll_interval_sec: float = 2.0,
) -> dict[str, str]:
    """Publish photo + caption to Instagram Business with container readiness polling (`FINISHED`)."""
    token_raw = str(creds.get("instagram_access_token") or creds.get("facebook_access_token") or "").strip()
    account_id = str(creds.get("instagram_account_id") or "").strip()
    if not token_raw or not account_id:
        raise ValueError("Instagram Business credentials are not configured.")
    token = assert_valid_ascii_secret(token_raw, "Instagram access token")

    img_url = public_image_url
    if not img_url and image_bytes and image_host:
        img_url = await _upload_public_image_if_configured(
            client, image_bytes=image_bytes, mime_type=image_mime, image_host=image_host
        )
    if not img_url:
        raise ValueError("Instagram requires a public HTTPS image URL (or configure Cloudinary/ImgBB in Settings).")

    create_resp = await client.post(
        f"{META_GRAPH}/{account_id}/media",
        data={"image_url": img_url, "caption": caption[:2200], "access_token": token},
        timeout=25.0,
    )
    if not create_resp.is_success:
        raise RuntimeError(f"Instagram container creation failed ({create_resp.status_code}): {create_resp.text[:200]}")
    creation_id = str(create_resp.json().get("id") or "")

    # Poll container readiness until FINISHED (avoids Meta error 9007)
    for _ in range(10):
        status_resp = await client.get(
            f"{META_GRAPH}/{creation_id}",
            params={"fields": "status_code,status", "access_token": token},
            timeout=15.0,
        )
        if status_resp.is_success:
            st = str(status_resp.json().get("status_code") or "").upper()
            if st == "FINISHED":
                break
            if st in ("ERROR", "EXPIRED"):
                raise RuntimeError(f"Instagram media processing failed ({st}).")
        await asyncio.sleep(poll_interval_sec)

    pub_resp = await client.post(
        f"{META_GRAPH}/{account_id}/media_publish",
        data={"creation_id": creation_id, "access_token": token},
        timeout=25.0,
    )
    if not pub_resp.is_success:
        raise RuntimeError(f"Instagram publish failed ({pub_resp.status_code}): {pub_resp.text[:200]}")
    return {"id": str(pub_resp.json().get("id") or creation_id)}


async def _fetch_substack_author_id(
    client: httpx.AsyncClient,
    *,
    host: str,
    headers: dict[str, str],
) -> int | None:
    try:
        r = await client.get("https://substack.com/api/v1/user/profile/self", headers=headers, timeout=10.0)
        if r.is_success and isinstance(r.json(), dict) and r.json().get("id"):
            return int(r.json()["id"])
    except Exception:  # noqa: BLE001
        pass
    try:
        r = await client.get(f"https://{host}/api/v1/publication/users", headers=headers, timeout=10.0)
        if r.is_success and isinstance(r.json(), list) and r.json():
            uid = r.json()[0].get("id")
            if uid:
                return int(uid)
    except Exception:  # noqa: BLE001
        pass
    return None


async def _upload_substack_cover_best_effort(
    client: httpx.AsyncClient,
    *,
    host: str,
    headers: dict[str, str],
    image_bytes: bytes | None,
    image_mime: str,
) -> str | None:
    if not image_bytes:
        return None
    try:
        upload_headers = {k: v for k, v in headers.items() if k.lower() != "content-type"}
        resp = await client.post(
            f"https://{host}/api/v1/image",
            headers=upload_headers,
            files={"image": ("cover.png", image_bytes, image_mime)},
            timeout=20.0,
        )
        if resp.is_success:
            url = resp.json().get("url")
            return str(url) if url else None
    except Exception:  # noqa: BLE001
        return None
    return None


async def publish_substack(
    client: httpx.AsyncClient,
    *,
    creds: dict[str, Any],
    headline: str | None,
    article: dict[str, Any] | str,
    existing_substack_post_id: str | None = None,
    image_bytes: bytes | None = None,
    image_mime: str = "image/png",
) -> dict[str, Any]:
    """Create/reuse Substack draft and publish with silent `/reauthenticate/start` auto-elevation."""
    cookie = extract_substack_cookie(str(creds.get("substack_session_cookie") or ""))
    pub_id = str(creds.get("substack_publication_id") or "").strip()
    if not cookie or not pub_id:
        raise ValueError("Substack cookie and publication are not configured.")

    host = normalize_substack_host(pub_id)
    if isinstance(article, dict):
        title = str(article.get("title") or headline or "Newsletter Update").strip()
        subtitle = str(article.get("subtitle") or "").strip()
        body_html = str(article.get("body_html") or "")
    else:
        title = (headline or "Newsletter Update").strip()
        subtitle = ""
        body_html = str(article or "")

    headers = build_substack_headers(creds, host=host)
    draft_id = ""

    if existing_substack_post_id:
        try:
            existing_resp = await client.get(
                f"https://{host}/api/v1/drafts/{existing_substack_post_id}",
                headers=headers,
                timeout=15.0,
            )
            if existing_resp.is_success and existing_resp.json().get("id"):
                draft_id = str(existing_resp.json()["id"])
        except Exception:  # noqa: BLE001
            draft_id = ""

    if not draft_id:
        author_id = await _fetch_substack_author_id(client, host=host, headers=headers)
        bylines = [{"id": author_id, "is_guest": False}] if author_id else []
        cover_url = await _upload_substack_cover_best_effort(
            client, host=host, headers=headers, image_bytes=image_bytes, image_mime=image_mime
        )
        draft_payload: dict[str, Any] = {
            "draft_title": title,
            "draft_subtitle": subtitle,
            "draft_body": html_to_prosemirror_json(body_html),
            "draft_bylines": bylines,
            "audience": "everyone",
            "write_comment_permissions": "everyone",
            "type": "newsletter",
        }
        if cover_url:
            draft_payload["cover_image"] = cover_url

        draft_resp = await client.post(
            f"https://{host}/api/v1/drafts",
            headers=headers,
            json=draft_payload,
            timeout=25.0,
        )
        if not draft_resp.is_success:
            raise RuntimeError(f"Substack draft creation failed ({draft_resp.status_code}): {draft_resp.text[:200]}")
        draft_id = str(draft_resp.json().get("id") or "")

    draft_url = f"https://{host}/publish/post/{draft_id}"
    send_email = bool(creds.get("substack_send_email", True))
    pub_payload = {"send": send_email, "share_automatically": False}

    pub_resp = await client.post(
        f"https://{host}/api/v1/drafts/{draft_id}/publish",
        headers=headers,
        json=pub_payload,
        timeout=25.0,
    )
    updated_cookie = _extract_set_cookie_sid(pub_resp)

    if pub_resp.is_success:
        slug = str(pub_resp.json().get("slug") or "")
        live_url = f"https://{host}/p/{slug}" if slug else draft_url
        return {
            "status": "PUBLISHED",
            "url": live_url,
            "draft_id": draft_id,
            **({"updated_cookie": updated_cookie} if updated_cookie else {}),
        }

    # Attempt publication-host silent step-up elevation when Substack responds 403 reauthentication_required
    reauth_email = ""
    if pub_resp.status_code == 403:
        try:
            err_body = pub_resp.json()
        except ValueError:
            err_body = {}
        if isinstance(err_body, dict) and err_body.get("type") == "reauthentication_required":
            reauth_resp = await client.post(
                f"https://{host}/api/v1/reauthenticate/start",
                headers=headers,
                json={},
                timeout=20.0,
            )
            rotated = _extract_set_cookie_sid(reauth_resp)
            if rotated:
                updated_cookie = rotated
                headers = build_substack_headers(creds, host=host, cookie_override=rotated)
            if reauth_resp.is_success:
                rdata = reauth_resp.json() if reauth_resp.text else {}
                if isinstance(rdata, dict) and not rdata.get("method"):
                    retry_resp = await client.post(
                        f"https://{host}/api/v1/drafts/{draft_id}/publish",
                        headers=headers,
                        json=pub_payload,
                        timeout=25.0,
                    )
                    if retry_resp.is_success:
                        retry_rotated = _extract_set_cookie_sid(retry_resp)
                        if retry_rotated:
                            updated_cookie = retry_rotated
                        slug = str(retry_resp.json().get("slug") or "")
                        live_url = f"https://{host}/p/{slug}" if slug else draft_url
                        return {
                            "status": "PUBLISHED",
                            "url": live_url,
                            "draft_id": draft_id,
                            **({"updated_cookie": updated_cookie} if updated_cookie else {}),
                        }
                elif isinstance(rdata, dict) and rdata.get("email"):
                    reauth_email = str(rdata["email"])

    return {
        "status": "DRAFT_CREATED",
        "url": draft_url,
        "draft_id": draft_id,
        "reauth_required": True,
        "reauth_email": reauth_email,
        **({"updated_cookie": updated_cookie} if updated_cookie else {}),
    }


async def verify_credentials_health(client: httpx.AsyncClient, creds: dict[str, Any]) -> dict[str, str]:
    """Verify configured credentials directly against each platform API."""
    health: dict[str, str] = {
        "linkedin": "missing",
        "twitter": "missing",
        "facebook": "missing",
        "instagram": "missing",
        "substack": "missing",
    }
    if creds.get("linkedin_access_token") and creds.get("linkedin_author_urn"):
        try:
            r = await client.get(
                "https://api.linkedin.com/v2/userinfo",
                headers={"Authorization": f"Bearer {creds['linkedin_access_token']}"},
                timeout=10.0,
            )
            health["linkedin"] = "valid" if r.is_success else "expired"
        except Exception:  # noqa: BLE001
            health["linkedin"] = "expired"

    if creds.get("x_oauth2_access_token"):
        try:
            r = await client.get(
                "https://api.x.com/2/users/me",
                headers={"Authorization": f"Bearer {creds['x_oauth2_access_token']}"},
                timeout=10.0,
            )
            if r.status_code == 401 and creds.get("x_oauth2_refresh_token"):
                try:
                    new_tok, _ = await _refresh_x_oauth2(client, creds)
                    health["twitter"] = "valid" if new_tok else "expired"
                except Exception:  # noqa: BLE001
                    health["twitter"] = "expired"
            else:
                health["twitter"] = "valid" if r.is_success else "expired"
        except Exception:  # noqa: BLE001
            health["twitter"] = "expired"
    elif all(creds.get(k) for k in ("x_consumer_key", "x_consumer_key_secret", "x_access_token", "x_access_token_secret")):
        try:
            url = "https://api.x.com/2/users/me"
            auth = build_oauth1_header(
                method="GET",
                url=url,
                consumer_key=str(creds["x_consumer_key"]),
                consumer_secret=str(creds["x_consumer_key_secret"]),
                token=str(creds["x_access_token"]),
                token_secret=str(creds["x_access_token_secret"]),
            )
            r = await client.get(url, headers={"Authorization": auth}, timeout=10.0)
            health["twitter"] = "valid" if r.is_success else "expired"
        except Exception:  # noqa: BLE001
            health["twitter"] = "expired"

    if creds.get("facebook_access_token") and creds.get("facebook_page_id"):
        try:
            r = await client.get(
                f"{META_GRAPH}/{creds['facebook_page_id']}",
                params={"fields": "id", "access_token": str(creds["facebook_access_token"])},
                timeout=10.0,
            )
            health["facebook"] = "valid" if r.is_success else "expired"
        except Exception:  # noqa: BLE001
            health["facebook"] = "expired"

    ig_tok = creds.get("instagram_access_token") or creds.get("facebook_access_token")
    if ig_tok and creds.get("instagram_account_id"):
        try:
            r = await client.get(
                f"{META_GRAPH}/{creds['instagram_account_id']}",
                params={"fields": "id", "access_token": str(ig_tok)},
                timeout=10.0,
            )
            health["instagram"] = "valid" if r.is_success else "expired"
        except Exception:  # noqa: BLE001
            health["instagram"] = "expired"

    if creds.get("substack_session_cookie") and creds.get("substack_publication_id"):
        try:
            host = normalize_substack_host(str(creds["substack_publication_id"]))
            r = await client.get(
                f"https://{host}/api/v1/drafts?filter=draft&limit=1",
                headers=build_substack_headers(creds, host=host),
                timeout=10.0,
            )
            health["substack"] = "valid" if r.is_success else "expired"
        except Exception:  # noqa: BLE001
            health["substack"] = "expired"

    return health


__all__ = [
    "LINKEDIN_VERSION",
    "META_GRAPH",
    "build_oauth1_header",
    "build_substack_headers",
    "compute_overall_status",
    "extract_substack_cookie",
    "html_to_prosemirror_doc",
    "html_to_prosemirror_json",
    "normalize_substack_host",
    "publish_facebook",
    "publish_instagram",
    "publish_linkedin",
    "publish_substack",
    "publish_x",
    "verify_credentials_health",
]
