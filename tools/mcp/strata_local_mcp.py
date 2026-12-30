#!/usr/bin/env python3
"""Lightweight native Streamable-HTTP MCP server for ratatoskr (Pi-like ~/workspace tools + web_fetch/web_search).

- Pure Python 3 stdlib (~20-30 MiB RSS, zero Docker, zero GPU/VRAM usage).
- Speaks MCP Streamable HTTP (2025-06-18) on POST /mcp + GET /health.
- LAN-restricted (127.0.0.0/8, 192.168.1.0/24, ::1).
- All filesystem/bash tools strictly scoped to WORKSPACE (/home/ron/workspace).
- web_fetch blocks private/loopback/link-local IPs (SSRF protection).
"""
from __future__ import annotations

import base64
import fnmatch
import html
import ipaddress
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

HOST = os.environ.get("RATATOSKR_MCP_HOST") or os.environ.get("TURING_MCP_HOST", "0.0.0.0")
PORT = int(os.environ.get("RATATOSKR_MCP_PORT") or os.environ.get("TURING_MCP_PORT", "8930"))
MEDIA_PORT = int(os.environ.get("RATATOSKR_MEDIA_PORT") or os.environ.get("TURING_MEDIA_PORT", "8932"))
ADVERTISE_IP = os.environ.get("RATATOSKR_ADVERTISE_IP") or os.environ.get("TURING_ADVERTISE_IP", "192.168.1.101")
MEDIA_CACHE_DIR = Path(os.environ.get("RATATOSKR_MEDIA_CACHE") or os.environ.get("TURING_MEDIA_CACHE", "/tmp/ratatoskr-cast-cache"))
MEDIA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
WORKSPACE = Path(os.environ.get("RATATOSKR_MCP_WORKSPACE") or os.environ.get("TURING_MCP_WORKSPACE", "/home/ron/workspace")).resolve()
WORKSPACE.mkdir(parents=True, exist_ok=True)
MEMORY_FILE = Path(os.environ.get("RATATOSKR_MCP_MEMORY") or os.environ.get("TURING_MCP_MEMORY", str(Path.home() / ".local/share/ratatoskr-mcp/memory.json")))
MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)
KIWIX_URL = (os.environ.get("RATATOSKR_KIWIX_URL") or os.environ.get("TURING_KIWIX_URL", "http://127.0.0.1:8931")).rstrip("/")

ALLOWED_NETS = [
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("192.168.1.0/24"),
    ipaddress.ip_network("::1/128"),
]
MEDIA_ALLOWED_NETS = ALLOWED_NETS + [
    ipaddress.ip_network("192.168.20.0/24"),
]

PROTOCOL_VERSION = "2025-06-18"
SERVER_INFO = {"name": "ratatoskr-mcp", "version": "1.0.0"}
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64; rv:134.0) Gecko/20100101 Firefox/134.0"


def _client_allowed(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        return any(ip in net for net in ALLOWED_NETS)
    except ValueError:
        return False


def _resolve_workspace_path(rel_path: str) -> Path:
    if not rel_path or rel_path.strip() in (".", "/"):
        return WORKSPACE
    p = Path(rel_path)
    target = (WORKSPACE / p).resolve() if not p.is_absolute() else p.resolve()
    if not target.is_relative_to(WORKSPACE):
        raise ValueError(f"path escapes workspace ({WORKSPACE}): {rel_path!r}")
    return target


def _check_public_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"unsupported URL scheme: {parsed.scheme!r}")
    host = parsed.hostname
    if not host:
        raise ValueError("URL missing hostname")
    try:
        infos = socket.getaddrinfo(
            host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM
        )
    except socket.gaierror as e:
        raise ValueError(f"DNS resolution failed for {host!r}: {e}") from e
    for info in infos:
        addr = ipaddress.ip_address(info[4][0])
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
            addr = addr.ipv4_mapped
        if addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_multicast or addr.is_reserved:
            raise ValueError(f"blocked non-public address {addr} for host {host!r}")


class _TextExtractor(HTMLParser):
    SKIP_TAGS = {"script", "style", "noscript", "svg", "head"}
    BLOCK_TAGS = {
        "p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
        "pre", "blockquote", "section", "article",
    }

    def __init__(self) -> None:
        super().__init__()
        self._skip = 0
        self._in_title = False
        self._parts: list[str] = []
        self.title_parts: list[str] = []
        self.meta: dict[str, str] = {}
        self.images: list[tuple[str, str]] = []  # (src, alt)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        ad = {k.lower(): (v or "") for k, v in attrs}
        if t == "title":
            self._in_title = True
        elif t == "meta":
            key = (ad.get("property") or ad.get("name") or "").lower().strip()
            val = ad.get("content", "").strip()
            if key in ("og:title", "og:description", "description", "og:image", "twitter:image", "og:site_name") and val:
                self.meta.setdefault(key, val)
        elif t == "img":
            src = (ad.get("src") or ad.get("data-src") or "").strip()
            alt = ad.get("alt", "").strip()
            if src and not src.startswith("data:") and len(self.images) < 12:
                self.images.append((src, alt))
        if t in self.SKIP_TAGS:
            self._skip += 1
        elif self._skip == 0 and t in self.BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = False
        if t in self.SKIP_TAGS and self._skip > 0:
            self._skip -= 1
        elif self._skip == 0 and t in self.BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        if self._skip == 0:
            self._parts.append(data)

    def get_title(self) -> str:
        return re.sub(r"\s+", " ", "".join(self.title_parts)).strip()

    def get_text(self) -> str:
        raw = "".join(self._parts)
        raw = re.sub(r"[ \t\r]+", " ", raw)
        raw = re.sub(r"\n[ \t]*\n+", "\n\n", raw)
        return raw.strip()


def _detect_image_mime(data: bytes, ctype_hint: str = "") -> str | None:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"GIF87a") or data.startswith(b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    ct = ctype_hint.split(";", 1)[0].strip().lower()
    if ct in ("image/png", "image/jpeg", "image/jpg", "image/webp", "image/gif"):
        return "image/jpeg" if ct == "image/jpg" else ct
    return None


def _fetch_image_block(source: str, max_bytes: int = 6_291_456) -> tuple[dict[str, Any], str]:
    src = source.strip()
    if not src:
        raise ValueError("image source must not be empty")
    if src.startswith(("http://", "https://")):
        _check_public_url(src)
        req = urllib.request.Request(src, headers={"User-Agent": USER_AGENT, "Accept": "image/*,*/*;q=0.5"})
        with urllib.request.urlopen(req, timeout=15) as r:
            final_url = r.geturl()
            if final_url != src:
                _check_public_url(final_url)
            ctype = r.headers.get("Content-Type", "")
            raw = r.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise ValueError(f"image exceeds {max_bytes // (1024 * 1024)} MiB limit")
        mime = _detect_image_mime(raw, ctype)
        if not mime:
            raise ValueError(f"unsupported or non-image content ({ctype or 'unknown'})")
        label = final_url
    elif src.startswith("/content/"):
        url = f"{KIWIX_URL}{src}"
        with urllib.request.urlopen(url, timeout=15) as r:
            ctype = r.headers.get("Content-Type", "")
            raw = r.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise ValueError(f"image exceeds {max_bytes // (1024 * 1024)} MiB limit")
        mime = _detect_image_mime(raw, ctype)
        if not mime:
            raise ValueError(f"unsupported or non-image content from Kiwix ({ctype or 'unknown'})")
        label = src
    else:
        fpath = _resolve_workspace_path(src)
        if not fpath.is_file():
            raise FileNotFoundError(f"image file not found in ~/workspace: {src}")
        raw = fpath.read_bytes()
        if len(raw) > max_bytes:
            raise ValueError(f"image exceeds {max_bytes // (1024 * 1024)} MiB limit")
        mime = _detect_image_mime(raw)
        if not mime:
            raise ValueError(f"file is not a supported PNG/JPEG/WebP/GIF image: {src}")
        label = f"~/workspace/{fpath.relative_to(WORKSPACE)}"

    return {"type": "image", "data": base64.b64encode(raw).decode("ascii"), "mimeType": mime}, f"{label} ({mime}, {len(raw) // 1024} KiB)"


def _ddg_parse_html(body: str, max_results: int) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    link_re = re.compile(
        r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        re.IGNORECASE | re.DOTALL,
    )
    snip_re = re.compile(
        r'<a[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>'
        r'|<div[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</div>',
        re.IGNORECASE | re.DOTALL,
    )
    links = link_re.findall(body)
    snips = [html.unescape(re.sub(r"<[^>]+>", "", a or b)).strip() for a, b in snip_re.findall(body)]
    for idx, (href, raw_title) in enumerate(links):
        if len(results) >= max_results:
            break
        href = html.unescape(href)
        if "duckduckgo.com/l/?" in href:
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
            href = qs.get("uddg", [href])[0]
        elif href.startswith("//"):
            href = "https:" + href
        title = html.unescape(re.sub(r"<[^>]+>", "", raw_title)).strip()
        snippet = snips[idx] if idx < len(snips) else ""
        if title and href.startswith(("http://", "https://")):
            results.append({"title": title, "url": href, "snippet": snippet})
    return results


def _ddg_parse_lite(body: str, max_results: int) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    link_re = re.compile(r'<a[^>]*class="result-link"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.IGNORECASE | re.DOTALL)
    snip_re = re.compile(r'<td[^>]*class="result-snippet"[^>]*>(.*?)</td>', re.IGNORECASE | re.DOTALL)
    links = link_re.findall(body)
    snips = [html.unescape(re.sub(r"<[^>]+>", "", s)).strip() for s in snip_re.findall(body)]
    for idx, (href, raw_title) in enumerate(links):
        if len(results) >= max_results:
            break
        href = html.unescape(href)
        if "duckduckgo.com/l/?" in href:
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
            href = qs.get("uddg", [href])[0]
        elif href.startswith("//"):
            href = "https:" + href
        title = html.unescape(re.sub(r"<[^>]+>", "", raw_title)).strip()
        snippet = snips[idx] if idx < len(snips) else ""
        if title and href.startswith(("http://", "https://")):
            results.append({"title": title, "url": href, "snippet": snippet})
    return results


# ---- Tool implementations ----

def tool_read(args: dict[str, Any]) -> str:
    path = _resolve_workspace_path(str(args["path"]))
    if not path.is_file():
        raise FileNotFoundError(f"not a file: {args['path']}")
    offset = max(1, int(args.get("offset", 1)))
    limit = min(1000, max(1, int(args.get("limit", 200))))
    data = path.read_bytes()
    if b"\x00" in data[:4096]:
        return f"[binary file: {path.relative_to(WORKSPACE)}, {len(data)} bytes]"
    lines = data.decode("utf-8", errors="replace").splitlines()
    total = len(lines)
    chunk = lines[offset - 1 : offset - 1 + limit]
    out_lines = [f"{offset + i}: {ln}" for i, ln in enumerate(chunk)]
    text = "\n".join(out_lines)
    if len(text) > 32768:
        text = text[:32768] + "\n... [truncated at 32 KiB]"
    return f"File: {path.relative_to(WORKSPACE)} (lines {offset}..{offset + len(chunk) - 1} of {total})\n{text}"


def tool_write(args: dict[str, Any]) -> str:
    path = _resolve_workspace_path(str(args["path"]))
    content = str(args["content"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return f"Wrote {len(content.encode('utf-8'))} bytes to {path.relative_to(WORKSPACE)}"


def tool_edit(args: dict[str, Any]) -> str:
    path = _resolve_workspace_path(str(args["path"]))
    if not path.is_file():
        raise FileNotFoundError(f"not a file: {args['path']}")
    old_text = str(args["old_text"])
    new_text = str(args["new_text"])
    replace_all = bool(args.get("replace_all", False))
    text = path.read_text(encoding="utf-8")
    count = text.count(old_text)
    if count == 0:
        raise ValueError("old_text not found in file")
    if count > 1 and not replace_all:
        raise ValueError(f"old_text matched {count} times; provide more context or set replace_all=true")
    updated = text.replace(old_text, new_text) if replace_all else text.replace(old_text, new_text, 1)
    path.write_text(updated, encoding="utf-8")
    replaced = count if replace_all else 1
    return f"Updated {path.relative_to(WORKSPACE)} ({replaced} replacement(s))"


def tool_list_dir(args: dict[str, Any]) -> str:
    path = _resolve_workspace_path(str(args.get("path", ".")))
    if not path.is_dir():
        raise NotADirectoryError(f"not a directory: {args.get('path', '.')}")
    entries = sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    lines = []
    for e in entries[:200]:
        kind = "/" if e.is_dir() else f" ({e.stat().st_size} B)"
        lines.append(f"{e.name}{kind}")
    rel = "." if path == WORKSPACE else str(path.relative_to(WORKSPACE))
    return f"Directory: {rel} ({len(entries)} entries)\n" + ("\n".join(lines) if lines else "(empty)")


def tool_find(args: dict[str, Any]) -> str:
    root = _resolve_workspace_path(str(args.get("path", ".")))
    pattern = str(args.get("pattern", "*"))
    matches: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in sorted(dirnames) if d not in (".git", "node_modules", "__pycache__", ".venv")]
        for fn in sorted(filenames):
            if fnmatch.fnmatch(fn, pattern):
                full = Path(dirpath) / fn
                if full.resolve().is_relative_to(WORKSPACE):
                    matches.append(str(full.relative_to(WORKSPACE)))
                    if len(matches) >= 200:
                        return "\n".join(matches) + "\n... [capped at 200 matches]"
    return "\n".join(matches) if matches else "(no matches)"


def tool_grep(args: dict[str, Any]) -> str:
    root = _resolve_workspace_path(str(args.get("path", ".")))
    pattern = str(args["pattern"])
    flags = re.IGNORECASE if bool(args.get("ignore_case", False)) else 0
    rx = re.compile(pattern, flags)
    glob = str(args.get("glob", "*"))
    hits: list[str] = []
    files = [root] if root.is_file() else []
    if root.is_dir():
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in sorted(dirnames) if d not in (".git", "node_modules", "__pycache__", ".venv")]
            for fn in sorted(filenames):
                if fnmatch.fnmatch(fn, glob):
                    p = Path(dirpath) / fn
                    if p.resolve().is_relative_to(WORKSPACE):
                        files.append(p)
    for f in files:
        try:
            raw = f.read_bytes()
            if len(raw) > 2_000_000 or b"\x00" in raw[:4096]:
                continue
            for idx, ln in enumerate(raw.decode("utf-8", errors="replace").splitlines(), 1):
                if rx.search(ln):
                    hits.append(f"{f.relative_to(WORKSPACE)}:{idx}: {ln[:240]}")
                    if len(hits) >= 100:
                        return "\n".join(hits) + "\n... [capped at 100 matches]"
        except OSError:
            continue
    return "\n".join(hits) if hits else "(no matches)"


def tool_bash(args: dict[str, Any]) -> str:
    cmd = str(args["command"])
    cwd = _resolve_workspace_path(str(args.get("cwd", ".")))
    if not cwd.is_dir():
        raise NotADirectoryError(f"cwd is not a directory: {args.get('cwd', '.')}")
    timeout = min(120, max(1, int(args.get("timeout", 30))))
    env = os.environ.copy()
    env["HOME"] = str(WORKSPACE)
    env["PWD"] = str(cwd)
    proc = subprocess.run(
        ["bash", "-lc", cmd],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    out = proc.stdout
    if proc.stderr:
        out += ("\n" if out else "") + "[stderr]\n" + proc.stderr
    if len(out) > 24576:
        out = out[:24576] + "\n... [truncated at 24 KiB]"
    return f"exit_code={proc.returncode}\n{out}" if out else f"exit_code={proc.returncode}"


def tool_web_search(args: dict[str, Any]) -> str:
    query = str(args["query"]).strip()
    if not query:
        raise ValueError("query must not be empty")
    max_results = min(15, max(1, int(args.get("max_results", 8))))
    data = urllib.parse.urlencode({"q": query}).encode("utf-8")
    results: list[dict[str, str]] = []
    for url, parser in (
        ("https://html.duckduckgo.com/html/", _ddg_parse_html),
        ("https://lite.duckduckgo.com/lite/", _ddg_parse_lite),
    ):
        try:
            req = urllib.request.Request(
                url,
                data=data,
                headers={"User-Agent": USER_AGENT, "Content-Type": "application/x-www-form-urlencoded"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as r:
                body = r.read(512_000).decode("utf-8", errors="replace")
            results = parser(body, max_results)
            if results:
                break
        except Exception:
            continue
    if not results:
        return f"No results found for: {query}"
    lines = []
    for i, item in enumerate(results, 1):
        lines.append(f"{i}. {item['title']}\n   {item['url']}\n   {item['snippet']}")
    return "\n\n".join(lines)


def tool_web_fetch(args: dict[str, Any]) -> Any:
    url = str(args["url"]).strip()
    _check_public_url(url)
    max_chars = min(40000, max(500, int(args.get("max_chars", 16000))))
    include_image = bool(args.get("include_image", True))
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html, text/plain, application/json;q=0.9, */*;q=0.5",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        final_url = r.geturl()
        if final_url != url:
            _check_public_url(final_url)
        ctype = r.headers.get("Content-Type", "")
        raw = r.read(1_048_576)
    text = raw.decode("utf-8", errors="replace")
    meta_lines = [f"URL: {final_url}", f"Content-Type: {ctype}"]
    lead_img_url = None
    discovered_imgs: list[str] = []
    if "html" in ctype.lower() or "<html" in text[:512].lower():
        ext = _TextExtractor()
        ext.feed(text)
        page_title = ext.meta.get("og:title") or ext.get_title()
        page_desc = ext.meta.get("og:description") or ext.meta.get("description") or ""
        if page_title:
            meta_lines.append(f"Title: {page_title}")
        if page_desc:
            meta_lines.append(f"Description: {page_desc[:400]}")
        og_img = ext.meta.get("og:image") or ext.meta.get("twitter:image")
        if og_img:
            lead_img_url = urllib.parse.urljoin(final_url, og_img)
            discovered_imgs.append(lead_img_url)
        for src, _alt in ext.images:
            abs_u = urllib.parse.urljoin(final_url, src)
            if abs_u.startswith(("http://", "https://")) and abs_u not in discovered_imgs:
                if not any(bad in abs_u.lower() for bad in ("favicon", "sprite", "pixel", "1x1", ".svg")):
                    discovered_imgs.append(abs_u)
                    if len(discovered_imgs) >= 6:
                        break
        if not lead_img_url and discovered_imgs:
            lead_img_url = discovered_imgs[0]
        if discovered_imgs:
            meta_lines.append("Images: " + ", ".join(discovered_imgs[:5]))
        text = ext.get_text()
    if len(text) > max_chars:
        text = text[:max_chars] + f"\n... [truncated at {max_chars} chars]"
    body_text = "\n".join(meta_lines) + "\n\n" + text
    if include_image and lead_img_url:
        try:
            img_block, _info = _fetch_image_block(lead_img_url, max_bytes=4_194_304)
            return [{"type": "text", "text": body_text}, img_block]
        except Exception:
            pass
    return body_text


def tool_show_image(args: dict[str, Any]) -> list[dict[str, Any]]:
    source = str(args["source"]).strip()
    caption = str(args.get("caption", "")).strip()
    img_block, info = _fetch_image_block(source)
    msg = f"{caption}\n({info})" if caption else f"Displayed image: {info}"
    return [{"type": "text", "text": msg}, img_block]


def tool_wiki_search(args: dict[str, Any]) -> str:
    query = str(args["query"]).strip()
    if not query:
        raise ValueError("query must not be empty")
    limit = min(20, max(1, int(args.get("max_results", 8))))
    url = f"{KIWIX_URL}/search?pattern={urllib.parse.quote(query)}&pageLength={limit}&format=xml"
    with urllib.request.urlopen(url, timeout=15) as r:
        raw = r.read(512_000)
    root = ET.fromstring(raw)
    channel = root.find("channel")
    if channel is None:
        return f"No offline Wikipedia results for: {query}"
    ns = {"os": "http://a9.com/-/spec/opensearch/1.1/"}
    total = channel.findtext("os:totalResults", default="0", namespaces=ns)
    items = channel.findall("item")
    if not items:
        return f"No offline Wikipedia results for: {query}"
    lines = [f"Offline Wikipedia search for {query!r} ({total} total matches, showing {len(items)}):"]
    for i, item in enumerate(items, 1):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        desc = html.unescape(re.sub(r"<[^>]+>", "", (item.findtext("description") or ""))).strip()
        desc = re.sub(r"\s+", " ", desc)[:240]
        book = item.find("book")
        book_title = (book.findtext("title") or "").strip() if book is not None else ""
        tag = f" [{book_title}]" if book_title else ""
        lines.append(f"{i}. {title}{tag}\n   path: {link}\n   {desc}")
    return "\n\n".join(lines)


def tool_wiki_read(args: dict[str, Any]) -> str:
    path = str(args["path"]).strip()
    if not path:
        raise ValueError("path must not be empty (use a path returned by wiki_search, or an article title)")
    if not path.startswith("/"):
        # Allow passing a plain article title like "Haswell_(microarchitecture)"
        path = "/content/wikipedia_en_all_nopic/" + urllib.parse.quote(path.replace(" ", "_"))
    max_chars = min(40000, max(500, int(args.get("max_chars", 16000))))
    offset = max(0, int(args.get("offset", 0)))
    include_image = bool(args.get("include_image", True))
    url = f"{KIWIX_URL}{path}"
    try:
        with urllib.request.urlopen(url, timeout=15) as r:
            raw = r.read(2_097_152)
    except urllib.error.HTTPError as e:
        if e.code == 404 and "/wikipedia_en_all_nopic/" in path:
            fallback = path.replace("/wikipedia_en_all_nopic/", "/wikipedia_en_top_maxi/")
            with urllib.request.urlopen(f"{KIWIX_URL}{fallback}", timeout=15) as r:
                raw = r.read(2_097_152)
            path = fallback
        else:
            raise
    ext = _TextExtractor()
    ext.feed(raw.decode("utf-8", errors="replace"))
    text = ext.get_text()
    total = len(text)
    chunk = text[offset : offset + max_chars]
    suffix = f"\n... [showing chars {offset}..{offset + len(chunk)} of {total}]" if offset + len(chunk) < total else ""
    body_text = f"Offline Wikipedia: {path}\n\n{chunk}{suffix}"
    if include_image and offset == 0 and ext.images:
        base_dir = path.rsplit("/", 1)[0] + "/"
        for src, _alt in ext.images:
            if any(bad in src.lower() for bad in ("icon", "logo", "flag_of", ".svg", "wikimedia", "ambox")):
                continue
            img_path = urllib.parse.urljoin(base_dir, src)
            if img_path.startswith("/content/"):
                try:
                    img_block, _info = _fetch_image_block(img_path, max_bytes=4_194_304)
                    return [{"type": "text", "text": body_text}, img_block]
                except Exception:
                    continue
    return body_text


# ---- Google Cast tools (pychromecast, works across LAN + IoT via Avahi mDNS) ----

_CAST_LOCK = threading.Lock()
_CAST_CONNECTIONS: dict[str, Any] = {}  # key: "host:port" -> live Chromecast (kept connected so DefaultMediaReceiver stays alive)


def _discover_casts(timeout: float = 4.0):
    import pychromecast
    chromecasts, browser = pychromecast.get_chromecasts(timeout=timeout)
    return chromecasts, browser


def _get_live_cast(device: str, timeout: float = 4.0):
    target = device.strip().lower()
    if not target:
        raise ValueError("device name or IP is required")
    # First check already-connected pool
    for cc in list(_CAST_CONNECTIONS.values()):
        ci = cc.cast_info
        name_l = (ci.friendly_name or "").lower()
        host_l = (ci.host or "").lower()
        if name_l == target or host_l == target or target in name_l:
            try:
                if cc.socket_client and cc.socket_client.is_connected:
                    return cc
            except Exception:
                pass

    chromecasts, browser = _discover_casts(timeout=timeout)
    exact = None
    partial = None
    for cc in chromecasts:
        ci = cc.cast_info
        name_l = (ci.friendly_name or "").lower()
        host_l = (ci.host or "").lower()
        if name_l == target or host_l == target:
            exact = cc
            break
        if target in name_l and partial is None:
            partial = cc
    chosen = exact or partial
    if chosen is None:
        names = [f"{cc.cast_info.friendly_name} ({cc.cast_info.host}:{cc.cast_info.port})" for cc in chromecasts]
        browser.stop_discovery()
        raise ValueError(f"Cast device {device!r} not found. Available: {', '.join(names) or 'none'}")
    key = f"{chosen.cast_info.host}:{chosen.cast_info.port}"
    old = _CAST_CONNECTIONS.pop(key, None)
    if old is not None and old is not chosen:
        try:
            old.disconnect(timeout=1.0)
        except Exception:
            pass
    try:
        chosen.wait(timeout=8.0)
    finally:
        browser.stop_discovery()
    _CAST_CONNECTIONS[key] = chosen
    return chosen


def _format_cast_status(cc) -> str:
    ci = cc.cast_info
    st = cc.status
    mc = cc.media_controller
    ms = mc.status if mc else None
    lines = [
        f"Device: {ci.friendly_name} ({ci.model_name}, {ci.cast_type}) @ {ci.host}:{ci.port}",
    ]
    if st:
        lines.append(
            f"Volume: {int(round(st.volume_level * 100))}% ({st.volume_level:.2f})"
            f" | Muted: {st.volume_muted} | App: {st.display_name or 'Idle'}"
        )
        if st.status_text:
            lines.append(f"App status: {st.status_text}")
    if ms and ms.player_state and ms.player_state != "UNKNOWN":
        title = ms.title or "(untitled)"
        artist = f" - {ms.artist}" if getattr(ms, "artist", None) else ""
        pos = f"{int(ms.current_time)}s" if ms.current_time is not None else "?"
        dur = f"{int(ms.duration)}s" if ms.duration else "?"
        lines.append(f"Media: [{ms.player_state}] {title}{artist} ({pos}/{dur})")
    return "\n".join(lines)


def tool_cast_list(args: dict[str, Any]) -> str:
    timeout = min(10.0, max(2.0, float(args.get("timeout", 4.0))))
    with _CAST_LOCK:
        chromecasts, browser = _discover_casts(timeout=timeout)
        try:
            if not chromecasts:
                return "No Cast devices discovered."
            lines = [f"Discovered {len(chromecasts)} Cast device(s):"]
            for i, cc in enumerate(chromecasts, 1):
                ci = cc.cast_info
                lines.append(f"{i}. {ci.friendly_name} ({ci.model_name}, {ci.cast_type}) @ {ci.host}:{ci.port}")
            return "\n".join(lines)
        finally:
            browser.stop_discovery()


def tool_cast_status(args: dict[str, Any]) -> str:
    device = str(args["device"])
    with _CAST_LOCK:
        cc = _get_live_cast(device)
        try:
            cc.media_controller.update_status()
            time.sleep(0.3)
        except Exception:
            pass
        return _format_cast_status(cc)


def tool_cast_volume(args: dict[str, Any]) -> str:
    device = str(args["device"])
    level = args.get("level")
    delta = args.get("delta")
    mute = args.get("mute")
    if level is None and delta is None and mute is None:
        raise ValueError("provide at least one of: level (0.0..1.0), delta (-1.0..1.0), or mute (true/false)")
    with _CAST_LOCK:
        cc = _get_live_cast(device)
        if mute is not None:
            cc.set_volume_muted(bool(mute))
        if level is not None:
            v = float(level)
            if v > 1.0:
                v = v / 100.0
            v = max(0.0, min(1.0, v))
            cc.set_volume(v)
        elif delta is not None:
            cur = cc.status.volume_level if cc.status else 0.5
            d = float(delta)
            if abs(d) > 1.0:
                d = d / 100.0
            cc.set_volume(max(0.0, min(1.0, cur + d)))
        time.sleep(0.4)
        return _format_cast_status(cc)


def tool_cast_playback(args: dict[str, Any]) -> str:
    device = str(args["device"])
    action = str(args["action"]).strip().lower()
    with _CAST_LOCK:
        cc = _get_live_cast(device)
        mc = cc.media_controller
        if action == "play":
            mc.play()
        elif action == "pause":
            mc.pause()
        elif action == "stop":
            mc.stop()
        elif action == "rewind":
            mc.rewind()
        elif action == "skip":
            mc.skip()
        elif action == "seek":
            pos = float(args["position_sec"])
            mc.seek(pos)
        elif action == "quit_app":
            cc.quit_app()
        else:
            raise ValueError(f"unknown action {action!r}; use play, pause, stop, rewind, skip, seek, or quit_app")
        time.sleep(0.5)
        return f"Executed {action!r} on {cc.cast_info.friendly_name}.\n" + _format_cast_status(cc)


def tool_cast_play_media(args: dict[str, Any]) -> str:
    device = str(args["device"])
    url = str(args["url"]).strip()
    if not url.startswith(("http://", "https://")):
        raise ValueError("url must start with http:// or https://")
    content_type = str(args.get("content_type", "audio/mp3"))
    title = str(args.get("title", "")) or None
    with _CAST_LOCK:
        cc = _get_live_cast(device)
        mc = cc.media_controller
        mc.play_media(url, content_type, title=title)
        mc.block_until_active(timeout=12.0)
        time.sleep(0.5)
        return f"Started media on {cc.cast_info.friendly_name}.\n" + _format_cast_status(cc)


def _prune_media_cache(max_bytes: int = 150 * 1024 * 1024) -> None:
    files = sorted(MEDIA_CACHE_DIR.glob("*.*"), key=lambda p: p.stat().st_mtime)
    total = sum(p.stat().st_size for p in files if p.is_file())
    for p in files:
        if total <= max_bytes:
            break
        try:
            sz = p.stat().st_size
            p.unlink()
            total -= sz
        except OSError:
            pass


def _resolve_ytm_song(query: str) -> dict[str, Any]:
    from ytmusicapi import YTMusic
    yt = YTMusic()
    results = yt.search(query, filter="songs", limit=3) or yt.search(query, filter="videos", limit=3)
    if not results:
        raise ValueError(f"no YouTube Music matches found for {query!r}")
    pick = next((r for r in results if r.get("videoId")), None)
    if not pick:
        raise ValueError(f"no playable videoId found for {query!r}")
    vid = re.sub(r"[^A-Za-z0-9_-]", "", str(pick["videoId"]))
    title = pick.get("title") or query
    artists = ", ".join(a.get("name", "") for a in (pick.get("artists") or []) if a.get("name"))
    thumbs = pick.get("thumbnails") or []
    thumb = thumbs[-1].get("url") if thumbs else None

    cached = list(MEDIA_CACHE_DIR.glob(f"{vid}.*"))
    cached = [p for p in cached if p.suffix.lower() in (".m4a", ".mp4", ".mp3", ".webm", ".opus") and p.stat().st_size > 4096]
    if cached:
        media_file = cached[0]
        media_file.touch()
    else:
        _prune_media_cache()
        out_tmpl = str(MEDIA_CACHE_DIR / f"{vid}.%(ext)s")
        proc = subprocess.run(
            [
                "yt-dlp",
                "-f", "bestaudio[ext=m4a]/bestaudio[ext=mp4]/bestaudio",
                "--no-playlist",
                "--no-part",
                "-o", out_tmpl,
                f"https://music.youtube.com/watch?v={vid}",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"yt-dlp download failed for {vid}: {proc.stderr.strip()[:300]}")
        found = [p for p in MEDIA_CACHE_DIR.glob(f"{vid}.*") if p.suffix.lower() in (".m4a", ".mp4", ".mp3", ".webm", ".opus")]
        if not found:
            raise RuntimeError(f"yt-dlp produced no audio file for {vid}")
        media_file = found[0]
        # Remux fragmented DASH M4A (ftypdash) into standard faststart M4A so Chromecast plays the full track
        if media_file.suffix.lower() in (".m4a", ".mp4"):
            raw_hdr = media_file.read_bytes()[:16]
            if b"dash" in raw_hdr:
                fixed = MEDIA_CACHE_DIR / f"{vid}.fixed.m4a"
                remux = subprocess.run(
                    ["ffmpeg", "-y", "-v", "error", "-i", str(media_file), "-vn", "-c:a", "copy", "-movflags", "+faststart", str(fixed)],
                    capture_output=True, text=True, timeout=30,
                )
                if remux.returncode == 0 and fixed.is_file() and fixed.stat().st_size > 4096:
                    fixed.replace(media_file)
                else:
                    fixed.unlink(missing_ok=True)

    ext = media_file.suffix.lstrip(".").lower()
    ctype = {
        "m4a": "audio/mp4",
        "mp4": "audio/mp4",
        "webm": "audio/webm",
        "opus": "audio/ogg",
        "mp3": "audio/mpeg",
    }.get(ext, "audio/mp4")
    stream_url = f"http://{ADVERTISE_IP}:{MEDIA_PORT}/media/{media_file.name}"
    return {
        "video_id": vid,
        "title": title,
        "artist": artists,
        "thumb": thumb,
        "stream_url": stream_url,
        "content_type": ctype,
        "size_bytes": media_file.stat().st_size,
    }


def tool_cast_play_song(args: dict[str, Any]) -> str:
    query = str(args["query"]).strip()
    if not query:
        raise ValueError("query must not be empty")
    device = str(args.get("device", "")).strip()
    resolve_only = bool(args.get("resolve_only", False))
    track = _resolve_ytm_song(query)
    display = f"{track['title']} - {track['artist']}" if track["artist"] else track["title"]
    if resolve_only:
        return (
            f"Matched: {display}\n"
            f"YouTube Music: https://music.youtube.com/watch?v={track['video_id']}\n"
            f"Local stream: {track['stream_url']} ({track['content_type']}, {track['size_bytes'] // 1024} KiB)"
        )
    if not device:
        raise ValueError("device name or IP is required (use cast_list to see available devices)")
    with _CAST_LOCK:
        cc = _get_live_cast(device)
        mc = cc.media_controller
        mc.play_media(
            track["stream_url"],
            track["content_type"],
            title=display,
            thumb=track["thumb"],
        )
        mc.block_until_active(timeout=12.0)
        time.sleep(0.5)
        return (
            f"Playing on {cc.cast_info.friendly_name}: {display}\n"
            f"Source: https://music.youtube.com/watch?v={track['video_id']}\n"
            + _format_cast_status(cc)
        )


def tool_make_chart(args: dict[str, Any]) -> list[dict[str, Any]]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chart_type = str(args.get("chart_type", "bar")).strip().lower()
    title = str(args.get("title", "")).strip()
    x_label = str(args.get("x_label", "")).strip()
    y_label = str(args.get("y_label", "")).strip()
    labels = [str(x) for x in (args.get("labels") or [])]
    series = args.get("series") or []
    if not series and args.get("values"):
        series = [{"name": args.get("label") or title or "Value", "values": args["values"]}]
    if not series:
        raise ValueError("provide 'series' ([{name, values}]) or 'values'")

    theme = str(args.get("theme", "dark")).strip().lower()
    dark = theme != "light"
    bg = "#14161a" if dark else "#ffffff"
    fg = "#e8eaed" if dark else "#1f2328"
    grid_c = "#2c313a" if dark else "#e5e7eb"
    palette = ["#3b82f6", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6", "#06b6d4", "#ec4899"]

    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=150)
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)

    if chart_type == "pie":
        vals = [float(v) for v in series[0].get("values", [])]
        pie_labels = labels if len(labels) == len(vals) else [str(i + 1) for i in range(len(vals))]
        wedges, texts, autotexts = ax.pie(
            vals, labels=pie_labels, autopct="%1.1f%%", startangle=140,
            colors=[palette[i % len(palette)] for i in range(len(vals))],
            textprops={"color": fg, "fontsize": 10},
        )
        for t in autotexts:
            t.set_color("#ffffff")
            t.set_fontweight("bold")
    elif chart_type == "barh":
        n = len(series)
        k = len(series[0].get("values", []))
        ys = list(range(k))
        h = 0.78 / max(1, n)
        for i, s in enumerate(series):
            vals = [float(v) for v in s.get("values", [])]
            offs = [y + (i - (n - 1) / 2.0) * h for y in ys]
            ax.barh(offs, vals, height=h * 0.92, label=s.get("name") or f"Series {i+1}", color=palette[i % len(palette)])
        if labels:
            ax.set_yticks(ys)
            ax.set_yticklabels(labels)
    elif chart_type in ("line", "area"):
        for i, s in enumerate(series):
            vals = [float(v) for v in s.get("values", [])]
            xs = list(range(len(vals)))
            c = palette[i % len(palette)]
            ax.plot(xs, vals, marker="o", linewidth=2.2, markersize=5, label=s.get("name") or f"Series {i+1}", color=c)
            if chart_type == "area":
                ax.fill_between(xs, vals, alpha=0.22, color=c)
        if labels:
            ax.set_xticks(list(range(len(labels))))
            ax.set_xticklabels(labels, rotation=20 if len(labels) > 6 else 0, ha="right" if len(labels) > 6 else "center")
    elif chart_type == "scatter":
        for i, s in enumerate(series):
            xs = [float(v) for v in (s.get("x") or range(len(s.get("values", []))))]
            ys = [float(v) for v in s.get("values", [])]
            ax.scatter(xs, ys, s=55, alpha=0.88, label=s.get("name") or f"Series {i+1}", color=palette[i % len(palette)])
    elif chart_type == "hist":
        for i, s in enumerate(series):
            vals = [float(v) for v in s.get("values", [])]
            ax.hist(vals, bins=int(args.get("bins", 12)), alpha=0.72, label=s.get("name") or f"Series {i+1}", color=palette[i % len(palette)])
    else:  # bar
        n = len(series)
        k = len(series[0].get("values", []))
        xs = list(range(k))
        w = 0.78 / max(1, n)
        for i, s in enumerate(series):
            vals = [float(v) for v in s.get("values", [])]
            offs = [x + (i - (n - 1) / 2.0) * w for x in xs]
            ax.bar(offs, vals, width=w * 0.92, label=s.get("name") or f"Series {i+1}", color=palette[i % len(palette)])
        if labels:
            ax.set_xticks(xs)
            ax.set_xticklabels(labels, rotation=20 if len(labels) > 6 else 0, ha="right" if len(labels) > 6 else "center")

    if title:
        ax.set_title(title, color=fg, fontsize=13, fontweight="bold", pad=12)
    if chart_type != "pie":
        if x_label:
            ax.set_xlabel(x_label, color=fg, fontsize=10)
        if y_label:
            ax.set_ylabel(y_label, color=fg, fontsize=10)
        ax.tick_params(colors=fg, labelsize=9)
        ax.grid(True, linestyle="--", alpha=0.5, color=grid_c)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(grid_c)
        if len(series) > 1 or (series[0].get("name") and len(series) == 1):
            leg = ax.legend(frameon=False, fontsize=9)
            for txt in leg.get_texts():
                txt.set_color(fg)

    fig.tight_layout()
    rel_out = str(args.get("output_path") or "").strip()
    if not rel_out:
        slug = re.sub(r"[^a-z0-9]+", "-", (title or chart_type).lower()).strip("-")[:40] or "chart"
        rel_out = f"charts/{slug}-{int(time.time())}.png"
    out_path = _resolve_workspace_path(rel_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="png", facecolor=bg, dpi=150)
    plt.close(fig)

    png_b64 = base64.b64encode(out_path.read_bytes()).decode("ascii")
    return [
        {"type": "text", "text": f"Saved {chart_type} chart to ~/workspace/{out_path.relative_to(WORKSPACE)} ({out_path.stat().st_size // 1024} KiB)."},
        {"type": "image", "data": png_b64, "mimeType": "image/png"},
    ]


def _load_memory() -> dict[str, Any]:
    if not MEMORY_FILE.is_file():
        return {}
    try:
        data = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_memory(mem: dict[str, Any]) -> None:
    MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = MEMORY_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(mem, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(MEMORY_FILE)


def tool_memory_save(args: dict[str, Any]) -> str:
    key = str(args["key"]).strip()
    content = str(args["content"]).strip()
    if not key or not content:
        raise ValueError("key and content are required")
    tags = [str(t).strip() for t in (args.get("tags") or []) if str(t).strip()]
    mem = _load_memory()
    mem[key] = {"content": content, "tags": tags, "updated_at": int(time.time())}
    _save_memory(mem)
    return f"Saved memory {key!r} ({len(mem)} total memories)."


def tool_memory_search(args: dict[str, Any]) -> str:
    query = str(args.get("query", "")).strip().lower()
    mem = _load_memory()
    if not mem:
        return "No saved memories yet."
    hits = []
    for k, v in sorted(mem.items(), key=lambda kv: kv[1].get("updated_at", 0), reverse=True):
        txt = str(v.get("content", ""))
        tags = v.get("tags") or []
        hay = f"{k} {txt} {' '.join(tags)}".lower()
        if not query or all(tok in hay for tok in query.split()):
            tstr = f" [{', '.join(tags)}]" if tags else ""
            hits.append(f"- {k}{tstr}: {txt}")
    return "\n".join(hits[:50]) if hits else f"No memories matched {query!r}."


def tool_memory_delete(args: dict[str, Any]) -> str:
    key = str(args["key"]).strip()
    mem = _load_memory()
    if key not in mem:
        return f"Memory {key!r} not found."
    del mem[key]
    _save_memory(mem)
    return f"Deleted memory {key!r} ({len(mem)} remaining)."


def tool_extract_document(args: dict[str, Any]) -> str:
    path = _resolve_workspace_path(str(args["path"]))
    if not path.is_file():
        raise FileNotFoundError(f"file not found in ~/workspace: {args['path']}")
    max_chars = min(60000, max(500, int(args.get("max_chars", 24000))))
    if path.suffix.lower() == ".pdf":
        proc = subprocess.run(["pdftotext", str(path), "-"], capture_output=True, text=True, timeout=25)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or "pdftotext failed")
        text = proc.stdout.strip()
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
    if len(text) > max_chars:
        text = text[:max_chars] + f"\n... [truncated at {max_chars} chars]"
    return f"Extracted {path.relative_to(WORKSPACE)} ({len(text)} chars):\n\n{text}"


TOOLS = [
    {
        "name": "read",
        "description": "Read a file inside ~/workspace with 1-indexed line numbers.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to ~/workspace"},
                "offset": {"type": "integer", "description": "1-indexed starting line (default 1)"},
                "limit": {"type": "integer", "description": "Max lines to read (default 200, max 1000)"},
            },
            "required": ["path"],
        },
        "fn": tool_read,
    },
    {
        "name": "write",
        "description": "Create or overwrite a file inside ~/workspace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to ~/workspace"},
                "content": {"type": "string", "description": "Full file content"},
            },
            "required": ["path", "content"],
        },
        "fn": tool_write,
    },
    {
        "name": "edit",
        "description": "Exact search-and-replace edit in a file inside ~/workspace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to ~/workspace"},
                "old_text": {"type": "string", "description": "Exact text to replace"},
                "new_text": {"type": "string", "description": "Replacement text"},
                "replace_all": {"type": "boolean", "description": "Replace all occurrences (default false)"},
            },
            "required": ["path", "old_text", "new_text"],
        },
        "fn": tool_edit,
    },
    {
        "name": "list_dir",
        "description": "List files and directories inside ~/workspace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory relative to ~/workspace (default '.')"},
            },
        },
        "fn": tool_list_dir,
    },
    {
        "name": "find",
        "description": "Find files by glob pattern inside ~/workspace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Filename glob pattern (e.g. '*.py')"},
                "path": {"type": "string", "description": "Subdirectory relative to ~/workspace (default '.')"},
            },
            "required": ["pattern"],
        },
        "fn": tool_find,
    },
    {
        "name": "grep",
        "description": "Search file contents by regex inside ~/workspace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regular expression pattern"},
                "path": {"type": "string", "description": "File or directory relative to ~/workspace (default '.')"},
                "glob": {"type": "string", "description": "Optional filename glob filter (default '*')"},
                "ignore_case": {"type": "boolean", "description": "Case-insensitive search (default false)"},
            },
            "required": ["pattern"],
        },
        "fn": tool_grep,
    },
    {
        "name": "bash",
        "description": "Execute a bash command with working directory inside ~/workspace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Bash command to run"},
                "cwd": {"type": "string", "description": "Working directory relative to ~/workspace (default '.')"},
                "timeout": {"type": "integer", "description": "Timeout in seconds (default 30, max 120)"},
            },
            "required": ["command"],
        },
        "fn": tool_bash,
    },
    {
        "name": "web_search",
        "description": "Search the public web and return titles, URLs, and snippets.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "max_results": {"type": "integer", "description": "Number of results (default 8, max 15)"},
            },
            "required": ["query"],
        },
        "fn": tool_web_search,
    },
    {
        "name": "web_fetch",
        "description": "Fetch a public HTTP/HTTPS web page and return extracted text, metadata, image URLs, and (by default) its lead photo inline.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Public http:// or https:// URL"},
                "max_chars": {"type": "integer", "description": "Max characters to return (default 16000, max 40000)"},
                "include_image": {"type": "boolean", "description": "Attach the page's lead/og:image photo inline (default true)"},
            },
            "required": ["url"],
        },
        "fn": tool_web_fetch,
    },
    {
        "name": "show_image",
        "description": "Display a photo or image inline in the chat from ~/workspace, an offline Wikipedia /content/... path, or a public http(s):// image URL.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "Relative ~/workspace path, Kiwix /content/... image path, or public http(s):// image URL"},
                "caption": {"type": "string", "description": "Optional caption to show with the image"},
            },
            "required": ["source"],
        },
        "fn": tool_show_image,
    },
    {
        "name": "wiki_search",
        "description": "Search the local offline Wikipedia (Kiwix Xapian full-text index) for articles.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "max_results": {"type": "integer", "description": "Number of results (default 8, max 20)"},
            },
            "required": ["query"],
        },
        "fn": tool_wiki_search,
    },
    {
        "name": "wiki_read",
        "description": "Read an offline Wikipedia article by the path returned from wiki_search (or article title), optionally attaching its lead photo inline.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Article path from wiki_search (e.g. /content/wikipedia_en_top_maxi_2026-12/Haswell_(microarchitecture)) or title"},
                "offset": {"type": "integer", "description": "Character offset for pagination (default 0)"},
                "max_chars": {"type": "integer", "description": "Max characters to return (default 16000, max 40000)"},
                "include_image": {"type": "boolean", "description": "Attach the article's lead photo inline when available (default true)"},
            },
            "required": ["path"],
        },
        "fn": tool_wiki_read,
    },
    {
        "name": "cast_list",
        "description": "Discover local Google Cast devices and speaker groups across LAN and IoT subnets.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "timeout": {"type": "number", "description": "Discovery timeout in seconds (default 4, max 10)"},
            },
        },
        "fn": tool_cast_list,
    },
    {
        "name": "cast_status",
        "description": "Get volume, mute state, active app, and media playback status of a Cast device or speaker group.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "device": {"type": "string", "description": "Device friendly name (exact or substring, e.g. 'Kitchen hub') or IP"},
            },
            "required": ["device"],
        },
        "fn": tool_cast_status,
    },
    {
        "name": "cast_volume",
        "description": "Set volume (0.0-1.0 or 0-100), adjust relative volume (delta), or mute/unmute a Cast device or group.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "device": {"type": "string", "description": "Device friendly name or IP"},
                "level": {"type": "number", "description": "Target volume (0.0..1.0, or 0..100)"},
                "delta": {"type": "number", "description": "Relative volume change (e.g. +0.1 or -0.1)"},
                "mute": {"type": "boolean", "description": "Set mute state (true/false)"},
            },
            "required": ["device"],
        },
        "fn": tool_cast_volume,
    },
    {
        "name": "cast_playback",
        "description": "Control media playback on a Cast device (play, pause, stop, rewind, skip, seek, quit_app).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "device": {"type": "string", "description": "Device friendly name or IP"},
                "action": {"type": "string", "enum": ["play", "pause", "stop", "rewind", "skip", "seek", "quit_app"]},
                "position_sec": {"type": "number", "description": "Target position in seconds (required for action='seek')"},
            },
            "required": ["device", "action"],
        },
        "fn": tool_cast_playback,
    },
    {
        "name": "cast_play_media",
        "description": "Play an audio or video URL on a Cast device or speaker group.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "device": {"type": "string", "description": "Device friendly name or IP"},
                "url": {"type": "string", "description": "HTTP/HTTPS media URL"},
                "content_type": {"type": "string", "description": "MIME type (default 'audio/mp3')"},
                "title": {"type": "string", "description": "Optional display title"},
            },
            "required": ["device", "url"],
        },
        "fn": tool_cast_play_media,
    },
    {
        "name": "cast_play_song",
        "description": "Search YouTube Music for a song and play it on a local Cast device or speaker group.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "device": {"type": "string", "description": "Cast device or speaker group name (e.g. 'Kitchen hub', 'Main floor', 'All the speakers')"},
                "query": {"type": "string", "description": "Song name and/or artist to search on YouTube Music"},
                "resolve_only": {"type": "boolean", "description": "If true, only search & verify the stream without playing (default false)"},
            },
            "required": ["device", "query"],
        },
        "fn": tool_cast_play_song,
    },
    {
        "name": "make_chart",
        "description": "Render a high-DPI PNG chart (bar, barh, line, area, scatter, pie, hist) via matplotlib, save to ~/workspace/charts/, and return it inline as an image.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "chart_type": {"type": "string", "enum": ["bar", "barh", "line", "area", "scatter", "pie", "hist"], "description": "Chart type (default 'bar')"},
                "title": {"type": "string", "description": "Chart title"},
                "x_label": {"type": "string", "description": "X-axis label"},
                "y_label": {"type": "string", "description": "Y-axis label"},
                "labels": {"type": "array", "items": {"type": "string"}, "description": "Category / X-axis labels"},
                "series": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "values": {"type": "array", "items": {"type": "number"}},
                            "x": {"type": "array", "items": {"type": "number"}},
                        },
                        "required": ["values"],
                    },
                    "description": "One or more data series",
                },
                "values": {"type": "array", "items": {"type": "number"}, "description": "Shorthand single series values"},
                "theme": {"type": "string", "enum": ["dark", "light"], "description": "Color theme (default 'dark')"},
                "output_path": {"type": "string", "description": "Optional output path relative to ~/workspace"},
            },
        },
        "fn": tool_make_chart,
    },
    {
        "name": "memory_save",
        "description": "Save a persistent cross-chat memory (facts, preferences, projects, setup details) under a short key.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "Short unique memory key (e.g. 'hardware-ratatoskr', 'music-taste')"},
                "content": {"type": "string", "description": "Fact or preference to remember"},
                "tags": {"type": "array", "items": {"type": "string"}, "description": "Optional tags"},
            },
            "required": ["key", "content"],
        },
        "fn": tool_memory_save,
    },
    {
        "name": "memory_search",
        "description": "Search or list persistent cross-chat memories (omit query to list all).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Optional search terms (blank lists all memories)"},
            },
        },
        "fn": tool_memory_search,
    },
    {
        "name": "memory_delete",
        "description": "Delete a saved memory by key.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "Memory key to remove"},
            },
            "required": ["key"],
        },
        "fn": tool_memory_delete,
    },
    {
        "name": "extract_document",
        "description": "Extract text from a PDF or text document stored in ~/workspace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to ~/workspace"},
                "max_chars": {"type": "integer", "description": "Max characters to return (default 24000, max 60000)"},
            },
            "required": ["path"],
        },
        "fn": tool_extract_document,
    },
]
TOOL_MAP = {t["name"]: t["fn"] for t in TOOLS}
TOOL_DEFS = [{k: t[k] for k in ("name", "description", "inputSchema")} for t in TOOLS]


def handle_rpc(msg: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    method = msg.get("method")
    rid = msg.get("id")
    params = msg.get("params") or {}

    if rid is None:
        return None, None

    if method == "initialize":
        sid = uuid.uuid4().hex
        return {
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": SERVER_INFO,
            },
        }, sid

    if method == "ping":
        return {"jsonrpc": "2.0", "id": rid, "result": {}}, None

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": rid, "result": {"tools": TOOL_DEFS}}, None

    if method == "tools/call":
        name = params.get("name", "")
        args = params.get("arguments") or {}
        fn = TOOL_MAP.get(name)
        if fn is None:
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "error": {"code": -32602, "message": f"unknown tool: {name!r}"},
            }, None
        try:
            res = fn(args)
            content = res if isinstance(res, list) else [{"type": "text", "text": str(res)}]
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {"content": content, "isError": False},
            }, None
        except Exception as e:
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "result": {"content": [{"type": "text", "text": f"Error: {e}"}], "isError": True},
            }, None

    return {
        "jsonrpc": "2.0",
        "id": rid,
        "error": {"code": -32601, "message": f"method not found: {method!r}"},
    }, None


class McpHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"[ratatoskr-mcp] {self.client_address[0]} - {fmt % args}\n")
        sys.stderr.flush()

    def _send_json(self, status: int, obj: Any, extra_headers: dict[str, str] | None = None) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _check_access(self) -> bool:
        if not _client_allowed(self.client_address[0]):
            self._send_json(403, {"error": "forbidden: LAN access only"})
            return False
        return True

    def do_GET(self) -> None:
        if not self._check_access():
            return
        if self.path in ("/health", "/"):
            self._send_json(
                200,
                {
                    "status": "ok",
                    "server": SERVER_INFO,
                    "workspace": str(WORKSPACE),
                    "tools": [t["name"] for t in TOOLS],
                },
            )
            return
        self._send_json(404, {"error": "not found"})

    def do_DELETE(self) -> None:
        if not self._check_access():
            return
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self) -> None:
        if not self._check_access():
            return
        if self.path.rstrip("/") != "/mcp":
            self._send_json(404, {"error": "not found; use POST /mcp"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(min(length, 4_194_304))
            payload = json.loads(raw.decode("utf-8"))
        except Exception as e:
            self._send_json(
                400,
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"parse error: {e}"}},
            )
            return

        if isinstance(payload, list):
            resps = []
            sid = None
            for item in payload:
                resp, new_sid = handle_rpc(item)
                if new_sid:
                    sid = new_sid
                if resp is not None:
                    resps.append(resp)
            if not resps:
                self.send_response(202)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self._send_json(200, resps, {"Mcp-Session-Id": sid} if sid else None)
            return

        resp, sid = handle_rpc(payload)
        if resp is None:
            self.send_response(202)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self._send_json(200, resp, {"Mcp-Session-Id": sid} if sid else None)


class MediaHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"[ratatoskr-media] {self.client_address[0]} - {fmt % args}\n")
        sys.stderr.flush()

    def _allowed(self) -> bool:
        try:
            ip = ipaddress.ip_address(self.client_address[0])
            if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
                ip = ip.ipv4_mapped
            return any(ip in net for net in MEDIA_ALLOWED_NETS)
        except ValueError:
            return False

    def _serve(self, head_only: bool) -> None:
        if not self._allowed():
            self.send_error(403, "Forbidden")
            return
        if not self.path.startswith("/media/"):
            self.send_error(404, "Not Found")
            return
        fname = os.path.basename(urllib.parse.unquote(self.path[len("/media/"):].split("?", 1)[0]))
        if not re.fullmatch(r"[A-Za-z0-9_-]+\.(m4a|mp4|mp3|webm|opus)", fname):
            self.send_error(404, "Not Found")
            return
        fpath = (MEDIA_CACHE_DIR / fname).resolve()
        if not fpath.is_file() or not fpath.is_relative_to(MEDIA_CACHE_DIR.resolve()):
            self.send_error(404, "Not Found")
            return
        size = fpath.stat().st_size
        ext = fpath.suffix.lstrip(".").lower()
        ctype = {"m4a": "audio/mp4", "mp4": "audio/mp4", "webm": "audio/webm", "opus": "audio/ogg", "mp3": "audio/mpeg"}.get(ext, "audio/mp4")
        start, end = 0, size - 1
        status = 200
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            part = rng[6:].split(",", 1)[0].strip()
            lo, _, hi = part.partition("-")
            if lo:
                start = int(lo)
                end = int(hi) if hi else size - 1
            elif hi:
                start = max(0, size - int(hi))
                end = size - 1
            if start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            end = min(end, size - 1)
            status = 206
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Range")
        self.send_header("Content-Length", str(length))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if head_only:
            return
        try:
            with fpath.open("rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    buf = f.read(min(65536, remaining))
                    if not buf:
                        break
                    self.wfile.write(buf)
                    remaining -= len(buf)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_OPTIONS(self) -> None:
        if not self._allowed():
            self.send_error(403, "Forbidden")
            return
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Range")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self) -> None:
        self._serve(head_only=True)

    def do_GET(self) -> None:
        self._serve(head_only=False)


def main() -> None:
    media_srv = ThreadingHTTPServer((HOST, MEDIA_PORT), MediaHandler)
    threading.Thread(target=media_srv.serve_forever, daemon=True).start()
    sys.stderr.write(f"[ratatoskr-media] listening on http://{HOST}:{MEDIA_PORT}/media/ (cache={MEDIA_CACHE_DIR})\n")
    srv = ThreadingHTTPServer((HOST, PORT), McpHandler)
    sys.stderr.write(f"[ratatoskr-mcp] listening on http://{HOST}:{PORT}/mcp (workspace={WORKSPACE})\n")
    sys.stderr.flush()
    srv.serve_forever()


if __name__ == "__main__":
    main()
