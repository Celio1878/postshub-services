"""Unit tests for Fernet encryption, SSRF protection, and multi-channel publishing helpers."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.core.crypto import (
    LocalSecretVault,
    decrypt_backup_credentials,
    encrypt_backup_credentials,
)
from app.core.ssrf import assert_safe_public_https_url, is_safe_public_https_url
from app.publishers.channels import (
    build_oauth1_header,
    compute_overall_status,
    extract_substack_cookie,
    html_to_prosemirror_doc,
    html_to_prosemirror_json,
    normalize_substack_host,
    publish_facebook,
    publish_instagram,
    publish_linkedin,
    publish_substack,
    publish_x,
)
from app.publishers.substack_prosemirror import (
    assert_valid_ascii_secret,
    parse_substack_session_input,
    sanitize_ascii_header_value,
)


def test_fernet_vault_encrypts_and_protects_key_file(tmp_path: Path) -> None:
    vault = LocalSecretVault(tmp_path, use_keyring=False)
    key_path = tmp_path / ".master.key"
    assert key_path.is_file()
    if os.name == "posix":
        assert (key_path.stat().st_mode & 0o777) == 0o600

    token = vault.encrypt_dict({"linkedin_access_token": "secret-token-123", "x_username": "aldeon"})
    assert "secret-token-123" not in token
    restored = vault.decrypt_dict(token)
    assert restored["linkedin_access_token"] == "secret-token-123"
    assert restored["x_username"] == "aldeon"


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://example.com/feed.xml",
        "https://127.0.0.1/feed",
        "https://localhost/feed",
        "https://169.254.169.254/latest/meta-data",
        "https://10.0.0.5/rss",
        "https://192.168.1.10/rss",
        "https://intranet.internal/feed",
        "file:///etc/passwd",
    ],
)
def test_ssrf_guard_blocks_unsafe_urls(bad_url: str) -> None:
    assert not is_safe_public_https_url(bad_url)
    with pytest.raises(ValueError):
        assert_safe_public_https_url(bad_url)


def test_ssrf_guard_allows_public_https() -> None:
    assert assert_safe_public_https_url("https://huggingface.co/blog/feed.xml") == "https://huggingface.co/blog/feed.xml"


def test_compute_overall_status_preserves_draft_created() -> None:
    assert compute_overall_status(["substack"], {"substack": "DRAFT_CREATED"}) == "DRAFT_CREATED"
    assert compute_overall_status(["linkedin", "substack"], {"linkedin": "PUBLISHED", "substack": "DRAFT_CREATED"}) == "PUBLISHED"
    assert compute_overall_status(["linkedin", "twitter"], {"linkedin": "PUBLISHED", "twitter": "FAILED"}) == "PARTIALLY_PUBLISHED"
    assert compute_overall_status(["linkedin"], {"linkedin": "FAILED"}) == "FAILED"


def test_substack_helpers_and_oauth1_header() -> None:
    assert extract_substack_cookie("foo=bar; substack.sid=abc123xyz; Path=/") == "abc123xyz"
    assert normalize_substack_host("aldeon") == "aldeon.substack.com"
    assert normalize_substack_host("https://blog.aldeon.app/") == "blog.aldeon.app"

    doc = html_to_prosemirror_doc("<h2>Heading</h2><p>Paragraph text</p><ul><li>Bullet one</li></ul>")
    assert doc["type"] == "doc"
    assert len(doc["content"]) == 3
    assert doc["content"][0]["type"] == "heading"

    header = build_oauth1_header(
        method="POST",
        url="https://api.x.com/2/tweets",
        consumer_key="ck",
        consumer_secret="cs",
        token="tk",
        token_secret="ts",
    )
    assert header.startswith("OAuth ")
    assert 'oauth_signature_method="HMAC-SHA1"' in header
    assert "oauth_signature=" in header


def test_substack_curl_parser_and_prosemirror_json_string() -> None:
    parsed = parse_substack_session_input(
        "curl 'https://aldeon.substack.com/api/v1/drafts' "
        "-H 'user-agent: Mozilla/5.0 TestBrowser/1.0' "
        "-b 'connect.sid=s%3Aconn123; substack.sid=s%3Asub456'"
    )
    assert parsed["cookie"] == "s%3Asub456"
    assert parsed["connect_sid"] == "s%3Aconn123"
    assert parsed["user_agent"] == "Mozilla/5.0 TestBrowser/1.0"

    pm_json = html_to_prosemirror_json(
        '<h2>Title</h2><p>Hello <strong>bold</strong> and <a href="https://aldeon.app">link</a></p><ol><li>One</li></ol>'
    )
    assert isinstance(pm_json, str)
    import json

    parsed_doc = json.loads(pm_json)
    assert parsed_doc["type"] == "doc"
    assert parsed_doc["content"][0]["type"] == "heading"
    para_nodes = parsed_doc["content"][1]["content"]
    assert any(n.get("marks") == [{"type": "strong"}] for n in para_nodes)
    assert any(
        n.get("marks") == [{"type": "link", "attrs": {"href": "https://aldeon.app"}}] for n in para_nodes
    )
    assert parsed_doc["content"][2]["type"] == "ordered_list"


def test_backup_passphrase_roundtrip_and_wrong_passphrase() -> None:
    creds = {"linkedin_access_token": "tok-123", "substack_session_cookie": "s%3Aabc"}
    env = encrypt_backup_credentials(creds, "correct-horse-99")
    assert "tok-123" not in env["ciphertext"]
    assert decrypt_backup_credentials(env, "correct-horse-99") == creds
    with pytest.raises(ValueError):
        decrypt_backup_credentials(env, "wrong-passphrase")


async def test_substack_publish_sends_json_string_and_silent_elevation() -> None:
    import json

    import httpx

    seen_draft_body: list[object] = []
    publish_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal publish_calls
        url = str(request.url)
        if url.endswith("/user/profile/self"):
            return httpx.Response(200, json={"id": 777})
        if url.endswith("/api/v1/drafts"):
            body = json.loads(request.content.decode("utf-8"))
            seen_draft_body.append(body["draft_body"])
            assert body["draft_bylines"] == [{"id": 777, "is_guest": False}]
            return httpx.Response(200, json={"id": "d_101"})
        if url.endswith("/drafts/d_101/publish"):
            publish_calls += 1
            if publish_calls == 1:
                return httpx.Response(403, json={"type": "reauthentication_required"})
            return httpx.Response(
                200,
                json={"id": "p_101", "slug": "hello-world"},
                headers={"Set-Cookie": "substack.sid=s%3Arotated; Path=/; HttpOnly"},
            )
        if url.endswith("/api/v1/reauthenticate/start"):
            # Silent elevation returns 200 without `method`
            return httpx.Response(200, json={})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res = await publish_substack(
            client,
            creds={
                "substack_session_cookie": "s%3Aorig",
                "substack_publication_id": "aldeon",
                "substack_send_email": False,
            },
            headline="Hello",
            article={"title": "Hello", "subtitle": "Sub", "body_html": "<p>World</p>"},
        )
    assert isinstance(seen_draft_body[0], str)
    assert res["status"] == "PUBLISHED"
    assert res["url"] == "https://aldeon.substack.com/p/hello-world"
    assert res["updated_cookie"] == "s%3Arotated"


async def test_linkedin_x_facebook_instagram_parity() -> None:
    import json

    import httpx

    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        if "rest/images" in url:
            return httpx.Response(426, json={"code": "INVALID_VERSION"})
        if "rest/posts" in url:
            return httpx.Response(426, json={"code": "INVALID_VERSION"})
        if "v2/assets" in url:
            return httpx.Response(
                200,
                json={
                    "value": {
                        "asset": "urn:li:digitalmediaAsset:1",
                        "uploadMechanism": {
                            "com.linkedin.digitalmedia.uploading.MediaUploadHttpRequest": {
                                "uploadUrl": "https://upload.linkedin.test/put"
                            }
                        },
                    }
                },
            )
        if "upload.linkedin.test" in url:
            return httpx.Response(201)
        if "v2/ugcPosts" in url:
            return httpx.Response(201, headers={"x-restli-id": "urn:li:ugcPost:99"}, json={"id": "99"})
        if "api.x.com/2/media/upload" in url:
            return httpx.Response(200, json={"data": {"id": "media_55"}})
        if "api.x.com/2/tweets" in url:
            body = json.loads(request.content.decode("utf-8"))
            assert body["media"] == {"media_ids": ["media_55"]}
            return httpx.Response(201, json={"data": {"id": "tw_88"}})
        if "/photos" in url:
            assert b'name="message"' in request.content
            return httpx.Response(200, json={"post_id": "fb_77"})
        if "/ig_1/media" in url and "media_publish" not in url:
            return httpx.Response(200, json={"id": "cr_1"})
        if "/cr_1" in url:
            return httpx.Response(200, json={"status_code": "FINISHED"})
        if "/ig_1/media_publish" in url:
            return httpx.Response(200, json={"id": "ig_post_1"})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        li = await publish_linkedin(
            client,
            creds={"linkedin_access_token": "lt", "linkedin_author_urn": "urn:li:person:1"},
            text="hi",
            image_bytes=b"png",
        )
        assert li["id"] == "urn:li:ugcPost:99"

        tw = await publish_x(client, creds={"x_oauth2_access_token": "xt"}, text="tweet", image_bytes=b"png")
        assert tw["id"] == "tw_88"

        fb = await publish_facebook(
            client, creds={"facebook_access_token": "ft", "facebook_page_id": "pg1"}, text="fb", image_bytes=b"png"
        )
        assert fb["id"] == "fb_77"

        ig = await publish_instagram(
            client,
            creds={"instagram_access_token": "it", "instagram_account_id": "ig_1"},
            caption="ig",
            public_image_url="https://cdn.example.com/a.png",
            poll_interval_sec=0.0,
        )
        assert ig["id"] == "ig_post_1"
    assert any("/cr_1" in c for c in calls)


def test_ascii_header_sanitization_and_masked_rejection() -> None:
    parsed = parse_substack_session_input(
        "curl 'https://aldeon.substack.com' "
        "-H 'user-agent: Mozilla/5.0 Café\u200bBrowser' "
        "-b 'connect.sid=\u200bs%3Aconn1\u00a0; substack.sid=“s%3Asub_ok”'"
    )
    assert parsed["cookie"] == "s%3Asub_ok"
    assert parsed["connect_sid"] == "s%3Aconn1"
    assert parsed["user_agent"] == "Mozilla/5.0 CafBrowser"

    assert sanitize_ascii_header_value("Custom\n\rUA — v1", fallback="fallback") == "Custom UA  v1"
    assert assert_valid_ascii_secret(" \u200btok_ascii_123\ufeff ", "Test Token") == "tok_ascii_123"

    with pytest.raises(ValueError, match="masked or corrupted"):
        assert_valid_ascii_secret("●●●●●●●●", "Substack session cookie")

    with pytest.raises(ValueError, match="non-ASCII"):
        assert_valid_ascii_secret("bad_tok_é", "LinkedIn access token")
