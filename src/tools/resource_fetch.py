"""
Fetch a student's image or PDF from a resource URL.

Clients send a URL, never file bytes. Because the server fetches the URL, it is
guarded against SSRF:
  - https only; no credentials in the URL; port 443 only
  - every resolved address must be public (no private, loopback, link-local,
    multicast or reserved ranges), checked before connecting
  - redirects are not followed
  - optional host allowlist (RESOURCE_HOST_ALLOWLIST in .env, comma-separated)
  - size cap, time limit, and the type is decided by file signature, not by headers

Residual risk: DNS can change between the check and the connection (DNS rebinding).
Run the server behind an egress firewall that blocks private ranges as well.
"""

import ipaddress
import socket
from urllib.parse import urlsplit

import httpx

from config import RESOURCE_HOST_ALLOWLIST, RESOURCE_MAX_BYTES, RESOURCE_TIMEOUT_SECONDS

SIGNATURES = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"%PDF-", "application/pdf"),
)


class ResourceError(ValueError):
    pass


def _sniff(data: bytes) -> str:
    for sig, mime in SIGNATURES:
        if data.startswith(sig):
            return mime
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    raise ResourceError("resource is not a PNG, JPEG, WebP, GIF or PDF file")


def _check_url(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme != "https":
        raise ResourceError("resource_url must use https")
    if not parts.hostname:
        raise ResourceError("resource_url has no host")
    if parts.username or parts.password:
        raise ResourceError("resource_url must not contain credentials")
    if parts.port not in (None, 443):
        raise ResourceError("resource_url must use the default https port")
    host = parts.hostname.lower()
    if RESOURCE_HOST_ALLOWLIST and host not in RESOURCE_HOST_ALLOWLIST:
        raise ResourceError(f"host '{host}' is not on the resource allowlist")
    try:
        infos = socket.getaddrinfo(host, 443, proto=socket.IPPROTO_TCP)
    except socket.gaierror as e:
        raise ResourceError(f"cannot resolve host '{host}'") from e
    for info in infos:
        addr = ipaddress.ip_address(info[4][0])
        if not addr.is_global:
            raise ResourceError("resource_url resolves to a non-public address")
    return url


def fetch_resource(url: str) -> tuple[bytes, str]:
    """Return (bytes, mime_type) for an allowed image or PDF URL."""
    _check_url(url)
    try:
        with httpx.Client(timeout=RESOURCE_TIMEOUT_SECONDS, follow_redirects=False) as client:
            with client.stream("GET", url, headers={"Accept": "image/*,application/pdf"}) as r:
                if r.status_code != 200:
                    raise ResourceError(f"resource returned HTTP {r.status_code}")
                declared = r.headers.get("content-length")
                if declared and int(declared) > RESOURCE_MAX_BYTES:
                    raise ResourceError("resource is larger than the size limit")
                chunks, total = [], 0
                for chunk in r.iter_bytes():
                    total += len(chunk)
                    if total > RESOURCE_MAX_BYTES:
                        raise ResourceError("resource is larger than the size limit")
                    chunks.append(chunk)
    except httpx.HTTPError as e:
        raise ResourceError(f"could not fetch resource: {e.__class__.__name__}") from e
    data = b"".join(chunks)
    if not data:
        raise ResourceError("resource is empty")
    return data, _sniff(data)
