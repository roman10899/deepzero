"""Security hardening: SSRF/DNS guard, HTML sanitization, Unicode cleanup, anti-bot detection."""

from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
import unicodedata
from urllib.parse import urlparse

from selectolax.lexbor import LexborHTMLParser

# Forbidden networks for outbound crawling (SSRF & cloud metadata defense).
_FORBIDDEN_NETWORKS = (
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("100.64.0.0/10"),  # CGNAT
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),  # Link-local / Cloud Metadata
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.0.2.0/24"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("198.18.0.0/15"),
    ipaddress.ip_network("198.51.100.0/24"),
    ipaddress.ip_network("203.0.113.0/24"),
    ipaddress.ip_network("224.0.0.0/4"),
    ipaddress.ip_network("240.0.0.0/4"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("::/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("ff00::/8"),
)

# Invisible zero-width, bidi-override, and formatting characters used in Unicode smuggling.
_INVISIBLE_CHARS_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad\u034f\u061c\u180e]"
)

# Inline CSS declarations that hide text from humans while leaving it visible to scrapers.
_HIDDEN_STYLE_RE = re.compile(
    r"(?:display\s*:\s*none"
    r"|visibility\s*:\s*hidden"
    r"|opacity\s*:\s*0(?:\.0+)?(?:\s*;|\s*$)"
    r"|font-size\s*:\s*0(?:px|pt|em|rem|%)?(?:\s*;|\s*$)"
    r"|clip\s*:\s*rect\(\s*0)",
    re.IGNORECASE,
)

# Anti-bot / CAPTCHA challenge page signatures.
_ANTIBOT_RE = re.compile(
    r"(?:cf-browser-verification"
    r"|challenge-platform"
    r"|__cf_chl_"
    r"|cf-turnstile"
    r"|g-recaptcha"
    r"|h-captcha"
    r"|verify\s+you\s+are\s+human"
    r"|checking\s+your\s+browser\s+before\s+accessing"
    r"|just\s+a\s+moment\.\.\."
    r"|unusual\s+traffic\s+from\s+your\s+computer\s+network"
    r"|ddos-guard)",
    re.IGNORECASE,
)


def is_safe_ip(ip_str: str) -> bool:
    """Return True if ip_str is a publicly routable IPv4/IPv6 address."""
    try:
        ip_obj = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    return not any(ip_obj in net for net in _FORBIDDEN_NETWORKS)


def is_loopback_host(host: str | None) -> bool:
    """Return True if host is localhost or a loopback IP address."""
    if not host:
        return False
    h = host.strip().lower().strip("[]")
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def url_origin(url: str) -> str:
    """Return normalized scheme://host[:port] origin string."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    port = parsed.port
    if port and not ((parsed.scheme == "http" and port == 80) or (parsed.scheme == "https" and port == 443)):
        return f"{parsed.scheme.lower()}://{host}:{port}"
    return f"{parsed.scheme.lower()}://{host}"


async def validate_crawl_url(
    url: str,
    allowed_origins: set[str] | None = None,
) -> tuple[bool, str | None]:
    """Validate URL scheme and resolved DNS IPs to block SSRF / private-network targets.

    Returns (is_allowed, error_reason).
    """
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"}:
        return False, f"ssrf_blocked_scheme: {parsed.scheme}"
    host = parsed.hostname
    if not host:
        return False, "ssrf_blocked_empty_host"

    if allowed_origins and url_origin(url) in allowed_origins:
        return True, None

    if host.lower() in {"localhost", "metadata.google.internal"} or host.lower().endswith(".localhost"):
        return False, f"ssrf_blocked_host: {host}"

    # Direct IP literal check before DNS.
    raw_host = host.strip("[]")
    try:
        ipaddress.ip_address(raw_host)
        if not is_safe_ip(raw_host):
            return False, f"ssrf_blocked_ip: {raw_host}"
        return True, None
    except ValueError:
        pass

    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        return False, f"dns_error: {exc}"

    if not infos:
        return False, f"dns_empty: {host}"

    for info in infos:
        ip_str = str(info[4][0])
        if not is_safe_ip(ip_str):
            return False, f"ssrf_blocked_resolved_ip: {host}->{ip_str}"

    return True, None


def strip_invisible_unicode(text: str) -> str:
    """Apply NFC normalization and strip zero-width / bidi-smuggling characters."""
    normalized = unicodedata.normalize("NFC", text)
    return _INVISIBLE_CHARS_RE.sub("", normalized)


def sanitize_html_for_extraction(html: str) -> str:
    """Remove HTML comments and hidden/non-visible DOM nodes before text extraction.

    Hardens against indirect prompt injection hidden via display:none, aria-hidden,
    zero-size fonts, templates, scripts, or HTML comments.
    """
    if not html:
        return ""
    tree = LexborHTMLParser(html)

    # Remove non-content / invisible tags unconditionally.
    # Also drop Wikipedia sup.reference markers (cuts 194->0 citation noise on wiki pages).
    for tag in ("script", "style", "noscript", "template", "svg", "iframe", "object", "embed", "sup.reference"):
        for node in tree.css(tag):
            node.decompose()

    # Remove explicitly hidden elements.
    for node in tree.css("[hidden], [aria-hidden='true']"):
        node.decompose()

    # Remove elements styled invisible inline.
    for node in tree.css("[style]"):
        style = node.attributes.get("style") or ""
        if _HIDDEN_STYLE_RE.search(style):
            node.decompose()

    # Remove HTML comments safely.
    cleaned = tree.html or html
    cleaned = re.sub(r"<!--.*?-->", "", cleaned, flags=re.DOTALL)
    return cleaned


def is_antibot_page(status_code: int, html: str, clean_text: str) -> bool:
    """Detect CAPTCHA / Cloudflare / bot-challenge pages so we don't waste LLM tokens."""
    if status_code in {403, 429, 503} and _ANTIBOT_RE.search(html or ""):
        return True
    # Only classify 200 OK pages as bot challenges when extracted readable text is short.
    if len(clean_text.strip()) < 600 and _ANTIBOT_RE.search(html or ""):
        return True
    return False
