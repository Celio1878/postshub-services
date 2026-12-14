"""Substack HTML sanitization, full ProseMirror AST serialization, and cURL/cookie parsing."""

from __future__ import annotations

import html
import json
import re
from html.parser import HTMLParser
from typing import Any


def sanitize_substack_html(raw_html: str) -> str:
    """Strip unsafe tags and inline event handlers before ProseMirror conversion."""
    cleaned = re.sub(r"<(script|style|iframe|object|embed)[^>]*>[\s\S]*?</\1>", "", raw_html or "", flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+on[a-z]+\s*=\s*(\"[^\"]*\"|'[^']*'|[^\s>]+)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"javascript\s*:", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def unescape_and_clean_html(raw_html: str) -> str:
    """Decode double-escaped entities while preserving valid HTML structure."""
    text = sanitize_substack_html(raw_html)
    if "&lt;" in text and "&gt;" in text and "<p" not in text.lower():
        text = html.unescape(text)
    return sanitize_substack_html(text)


class _ProseMirrorBuilder(HTMLParser):
    """Convert sanitized HTML into a valid Substack ProseMirror document AST."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.nodes: list[dict[str, Any]] = []
        self._block_stack: list[dict[str, Any]] = []
        self._list_stack: list[dict[str, Any]] = []
        self._mark_stack: list[dict[str, Any]] = []
        self._in_code_block = False
        self._code_lines: list[str] = []

    def _current_marks(self) -> list[dict[str, Any]]:
        return [dict(m) for m in self._mark_stack]

    def _append_text(self, text: str) -> None:
        if not text:
            return
        if self._in_code_block:
            self._code_lines.append(text)
            return
        if not self._block_stack:
            stripped = text.strip()
            if not stripped:
                return
            self._block_stack.append({"type": "paragraph", "content": []})
        node: dict[str, Any] = {"type": "text", "text": text}
        marks = self._current_marks()
        if marks:
            node["marks"] = marks
        self._block_stack[-1]["content"].append(node)

    def _flush_block(self) -> None:
        if not self._block_stack:
            return
        block = self._block_stack.pop()
        content = block.get("content") or []
        if not content:
            return
        if self._list_stack:
            li_node = {"type": "list_item", "content": [block]}
            self._list_stack[-1]["content"].append(li_node)
        else:
            self.nodes.append(block)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): v or "" for k, v in attrs}
        if t in ("h1", "h2", "h3", "h4"):
            self._flush_block()
            level = 2 if t in ("h1", "h2") else 3
            self._block_stack.append({"type": "heading", "attrs": {"level": level}, "content": []})
        elif t == "p":
            self._flush_block()
            self._block_stack.append({"type": "paragraph", "content": []})
        elif t == "blockquote":
            self._flush_block()
            self._block_stack.append({"type": "blockquote_open", "content": []})
        elif t in ("ul", "ol"):
            self._flush_block()
            list_type = "bullet_list" if t == "ul" else "ordered_list"
            self._list_stack.append({"type": list_type, "content": []})
        elif t == "li":
            self._flush_block()
            self._block_stack.append({"type": "paragraph", "content": []})
        elif t == "pre":
            self._flush_block()
            self._in_code_block = True
            self._code_lines = []
        elif t == "hr":
            self._flush_block()
            self.nodes.append({"type": "horizontal_rule"})
        elif t == "br":
            if self._block_stack:
                self._block_stack[-1]["content"].append({"type": "hard_break"})
        elif t in ("strong", "b"):
            self._mark_stack.append({"type": "strong"})
        elif t in ("em", "i"):
            self._mark_stack.append({"type": "em"})
        elif t == "code" and not self._in_code_block:
            self._mark_stack.append({"type": "code"})
        elif t == "a":
            href = attr_map.get("href", "").strip()
            if href.startswith(("https://", "http://", "mailto:")):
                self._mark_stack.append({"type": "link", "attrs": {"href": href}})

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("h1", "h2", "h3", "h4", "p", "li"):
            self._flush_block()
        elif t == "blockquote":
            if self._block_stack and self._block_stack[-1]["type"] == "blockquote_open":
                inner = self._block_stack.pop()
                if inner["content"]:
                    self.nodes.append(
                        {
                            "type": "blockquote",
                            "content": [{"type": "paragraph", "content": inner["content"]}],
                        }
                    )
            else:
                self._flush_block()
        elif t in ("ul", "ol"):
            self._flush_block()
            if self._list_stack:
                lst = self._list_stack.pop()
                if lst["content"]:
                    self.nodes.append(lst)
        elif t == "pre":
            if self._in_code_block:
                self._in_code_block = False
                code_text = "".join(self._code_lines).strip("\n")
                self._code_lines = []
                if code_text:
                    self.nodes.append({"type": "code_block", "content": [{"type": "text", "text": code_text}]})
        elif t in ("strong", "b", "em", "i", "code", "a"):
            if self._mark_stack:
                self._mark_stack.pop()

    def handle_data(self, data: str) -> None:
        self._append_text(data)


def html_to_prosemirror_doc(raw_html: str) -> dict[str, Any]:
    """Convert sanitized newsletter HTML into a Substack ProseMirror AST dictionary."""
    cleaned = unescape_and_clean_html(raw_html)
    builder = _ProseMirrorBuilder()
    builder.feed(cleaned)
    builder.close()
    builder._flush_block()
    while builder._list_stack:
        lst = builder._list_stack.pop()
        if lst["content"]:
            builder.nodes.append(lst)

    nodes = builder.nodes
    if not nodes:
        plain = re.sub(r"<[^>]+>", " ", cleaned).strip() or " "
        nodes = [{"type": "paragraph", "content": [{"type": "text", "text": plain}]}]
    return {"type": "doc", "content": nodes}


def html_to_prosemirror_json(raw_html: str) -> str:
    """Serialize Substack ProseMirror document as the JSON-encoded string required by `/api/v1/drafts`."""
    return json.dumps(html_to_prosemirror_doc(raw_html), ensure_ascii=False)


_INVISIBLE_CHARS_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_MASKED_SECRET_RE = re.compile(r"^[*●•]{4,}$")


def strip_copy_paste_artifacts(raw: str) -> str:
    """Strip zero-width invisibles, normalize NBSP to ASCII space, and trim wrapping quotes."""
    text = _INVISIBLE_CHARS_RE.sub("", raw or "").replace("\u00a0", " ").strip()
    return text.strip("'\"“”‘’").strip()


def sanitize_ascii_header_value(raw: str, *, fallback: str = "") -> str:
    """Normalize a non-secret header (e.g. User-Agent) to single-line printable ASCII."""
    cleaned = strip_copy_paste_artifacts(raw)
    cleaned = re.sub(r"[\r\n]+", " ", cleaned)
    ascii_only = "".join(ch for ch in cleaned if 32 <= ord(ch) <= 126).strip()[:300]
    return ascii_only or fallback


def assert_valid_ascii_secret(value: str, label: str) -> str:
    """Validate that an outbound token/cookie is printable ASCII and not a UI mask placeholder."""
    cleaned = strip_copy_paste_artifacts(value)
    if not cleaned:
        raise ValueError(f"{label} is missing — please configure it in Settings.")
    if _MASKED_SECRET_RE.fullmatch(cleaned) or any(ch in cleaned for ch in ("●", "•")):
        raise ValueError(
            f"{label} appears masked or corrupted — please paste a fresh value and click Save/Auto-Detect in Settings."
        )
    if any(ord(ch) < 32 or ord(ch) > 126 for ch in cleaned):
        raise ValueError(
            f"{label} contains non-ASCII characters that cannot be sent in HTTP headers — please paste a fresh ASCII value in Settings."
        )
    return cleaned


def parse_substack_session_input(raw_input: str) -> dict[str, str]:
    """Parse plain `substack.sid`, `Cookie:` header, or DevTools cURL into clean session components."""
    text = strip_copy_paste_artifacts(raw_input or "")
    if not text:
        return {"cookie": ""}

    sid_match = re.search(r"(?:substack\.sid\s*=\s*|substack\.sid%3D)([^;\s'\"\\]+)", text)
    connect_match = re.search(r"(?:connect\.sid\s*=\s*|connect\.sid%3D)([^;\s'\"\\]+)", text)
    ua_match = re.search(r"-H\s+['\"]user-agent:\s*([^'\"]+)['\"]", text, flags=re.IGNORECASE)

    cookie = strip_copy_paste_artifacts(sid_match.group(1)) if sid_match else text
    result: dict[str, str] = {"cookie": cookie}
    if connect_match and connect_match.group(1).strip():
        result["connect_sid"] = strip_copy_paste_artifacts(connect_match.group(1))
    if ua_match and ua_match.group(1).strip():
        clean_ua = sanitize_ascii_header_value(ua_match.group(1))
        if clean_ua:
            result["user_agent"] = clean_ua
    return result
