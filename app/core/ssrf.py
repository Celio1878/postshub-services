"""Strict SSRF guard for user-supplied RSS/Atom/HTML feed URLs."""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlparse


def is_safe_public_https_url(raw_url: str, *, resolve_dns: bool = False) -> bool:
    """Validate that a URL is HTTPS and does not target loopback, RFC1918, or link-local hosts."""
    try:
        parsed = urlparse(raw_url.strip())
    except ValueError:
        return False
    if parsed.scheme != "https" or not parsed.hostname:
        return False

    host = parsed.hostname.lower().strip(".")
    if host in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}:
        return False
    if host.endswith((".local", ".internal", ".localhost", ".lan")):
        return False

    try:
        ip = ipaddress.ip_address(host)
        if not ip.is_global:
            return False
    except ValueError:
        pass

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, None)
            for info in infos:
                addr = info[4][0]
                ip = ipaddress.ip_address(addr)
                if not ip.is_global:
                    return False
        except OSError:
            return False

    return True


def assert_safe_public_https_url(raw_url: str, *, resolve_dns: bool = False) -> str:
    """Return normalized URL if safe, otherwise raise ValueError."""
    clean = raw_url.strip()
    if not is_safe_public_https_url(clean, resolve_dns=resolve_dns):
        raise ValueError(f"Blocked unsafe or non-HTTPS feed URL: {clean[:120]}")
    return clean
