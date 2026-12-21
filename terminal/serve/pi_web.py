"""serve/pi_web.py - stdlib-only web_search, fetch_content, and get_search_content modeled on pi-web-access.

Reads optional credentials from environment variables or `~/.pi/agent/web-search.json` (matching pi-web-access):
  - BRAVE_API_KEY / braveApiKey
  - TAVILY_API_KEY / tavilyApiKey
  - SERPER_API_KEY / serperApiKey
  - EXA_API_KEY / exaApiKey
  - SEARXNG_BASE_URL (or SEARXNG_URL) / searxngBaseUrl
  - Falls back to DuckDuckGo HTML search with zero configuration.
"""
from __future__ import annotations

import collections
from concurrent.futures import ThreadPoolExecutor
import gzip
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zlib

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
DDG_USER_AGENT = "Mozilla/5.0 (compatible; pi-web-access/1.0; +https://github.com/nicobailon/pi-web-access)"
DDG_SEARCH_URL = "https://html.duckduckgo.com/html/"
SEARCH_TIMEOUT_S = 25
FETCH_TIMEOUT_S = 25
MAX_FETCH_BYTES = 4 * 1024 * 1024
MAX_STORED_RESPONSES = 40

PROVIDERS = ("auto", "brave", "tavily", "serper", "exa", "searxng", "duckduckgo")

WEB_TOOLS = [
    {
        "name": "web_search",
        "description": (
            "Search the web for sources or answers. Full results are stored for retrieval with get_search_content "
            "by responseId. Prefer 2-4 varied queries. Uses configured API keys (Brave, Tavily, Serper, Exa, SearXNG) "
            "or falls back to DuckDuckGo automatically."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Single search query."},
                "queries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Multiple queries to run concurrently; vary the angle.",
                },
                "numResults": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "description": "Results per query (default: 5, max: 20).",
                },
                "includeContent": {
                    "type": "boolean",
                    "description": "Also fetch readable page content for the top results (default: false).",
                },
                "recencyFilter": {
                    "type": "string",
                    "enum": ["day", "week", "month", "year"],
                    "description": "Optional recency filter.",
                },
                "domainFilter": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Domains to include, or prefix with '-' to exclude (e.g. ['docs.python.org', '-pinterest.com']).",
                },
                "provider": {
                    "type": "string",
                    "enum": list(PROVIDERS),
                    "description": "Search provider (default: auto).",
                },
            },
        },
    },
    {
        "name": "fetch_content",
        "description": (
            "Fetch one or more web pages and extract readable text/markdown (or raw body). "
            "Full content is stored for paging/searching with get_search_content by responseId."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Single URL to fetch."},
                "urls": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Multiple URLs to fetch concurrently.",
                },
                "mode": {
                    "type": "string",
                    "enum": ["readable", "raw"],
                    "description": "readable (default): extract readable text/markdown; raw: return exact textual body.",
                },
            },
        },
    },
    {
        "name": "get_search_content",
        "description": (
            "Page through or search stored content from a previous web_search or fetch_content call by responseId."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "responseId": {"type": "string", "description": "The responseId returned by web_search or fetch_content."},
                "query": {"type": "string", "description": "Select a specific query from a web_search response."},
                "queryIndex": {"type": "integer", "minimum": 0, "description": "0-based query index from web_search."},
                "url": {"type": "string", "description": "Select a specific fetched URL."},
                "urlIndex": {"type": "integer", "minimum": 0, "description": "0-based URL index."},
                "offset": {"type": "integer", "minimum": 0, "description": "Character offset to start reading from (default: 0)."},
                "limit": {"type": "integer", "minimum": 1, "description": "Maximum characters to return."},
                "findText": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "Find matching passages instead of paging from offset.",
                },
                "findMode": {
                    "type": "string",
                    "enum": ["exact", "case-insensitive"],
                    "description": "Matching mode for findText (default: case-insensitive).",
                },
            },
            "required": ["responseId"],
        },
    },
]


class WebError(RuntimeError):
    pass


# ------------------------------------------------------------------ config
def _load_web_config() -> dict:
    candidates = [
        Path.home() / ".pi" / "agent" / "web-search.json",
    ]
    for p in candidates:
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8-sig"))
                if isinstance(data, dict):
                    return data
            except (OSError, ValueError):
                pass
    return {}


def _cfg_str(cfg: dict, env_names: tuple[str, ...], cfg_key: str) -> str | None:
    for env in env_names:
        v = os.environ.get(env)
        if v and v.strip():
            return v.strip()
    v = cfg.get(cfg_key)
    if isinstance(v, str) and v.strip():
        return v.strip()
    return None


# ------------------------------------------------------------------ domain filtering
def _normalize_domain(raw: str) -> tuple[bool, str] | None:
    s = str(raw or "").strip().lower()
    if not s:
        return None
    blocked = s.startswith("-")
    if blocked:
        s = s[1:].strip()
    s = re.sub(r"^https?://", "", s)
    s = s.split("/", 1)[0].split(":", 1)[0].strip(".")
    if s.startswith("www."):
        s = s[4:]
    return (blocked, s) if s else None


def _parse_domain_filters(domain_filter: list[str] | None) -> tuple[list[str], list[str]]:
    allowed: list[str] = []
    blocked: list[str] = []
    for raw in domain_filter or []:
        parsed = _normalize_domain(raw)
        if not parsed:
            continue
        is_blocked, domain = parsed
        target = blocked if is_blocked else allowed
        if domain not in target:
            target.append(domain)
    return allowed, blocked


def _host_matches(hostname: str, domain: str) -> bool:
    return hostname == domain or hostname.endswith("." + domain)


def _url_matches_filters(url: str, allowed: list[str], blocked: list[str]) -> bool:
    if not allowed and not blocked:
        return True
    try:
        host = (urllib.parse.urlparse(url).hostname or "").lower()
    except ValueError:
        return False
    if allowed and not any(_host_matches(host, d) for d in allowed):
        return False
    return not any(_host_matches(host, d) for d in blocked)


# ------------------------------------------------------------------ HTTP helper
def _http_request(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    timeout: float = SEARCH_TIMEOUT_S,
    max_bytes: int = MAX_FETCH_BYTES,
) -> tuple[int, dict[str, str], bytes, str]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise WebError(f"unsupported URL scheme: {parsed.scheme!r}")
    req_headers = {
        "User-Agent": USER_AGENT,
        "Accept-Encoding": "gzip, deflate",
    }
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=body, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            final_url = resp.geturl()
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            raw = resp.read(max_bytes + 1)
    except urllib.error.HTTPError as e:
        err_body = ""
        try:
            err_body = e.read(500).decode("utf-8", errors="replace")
        except Exception:
            pass
        raise WebError(f"HTTP {e.code} for {url}: {err_body[:250]}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise WebError(f"request failed for {url}: {e}") from None

    if len(raw) > max_bytes:
        raw = raw[:max_bytes]

    enc = resp_headers.get("content-encoding", "").lower()
    if "gzip" in enc:
        try:
            raw = gzip.decompress(raw)
        except OSError:
            pass
    elif "deflate" in enc:
        try:
            raw = zlib.decompress(raw)
        except zlib.error:
            try:
                raw = zlib.decompress(raw, -zlib.MAX_WBITS)
            except zlib.error:
                pass
    return status, resp_headers, raw, final_url


def _decode_bytes(raw: bytes, content_type: str = "") -> str:
    m = re.search(r"charset=([^\s;]+)", content_type, re.I)
    if m:
        charset = m.group(1).strip("\"'")
        try:
            return raw.decode(charset, errors="replace")
        except LookupError:
            pass
    return raw.decode("utf-8", errors="replace")


# ------------------------------------------------------------------ HTML -> readable text & DDG parser
class _ReadableHTMLParser(HTMLParser):
    SKIP_TAGS = {"script", "style", "noscript", "svg", "iframe", "template", "head"}
    BLOCK_TAGS = {
        "p", "div", "section", "article", "main", "header", "footer", "nav", "aside",
        "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "blockquote", "pre", "br", "hr",
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self._in_pre = False
        self.title_parts: list[str] = []
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "title" and self._skip_depth <= 1:
            self._in_title = True
        if t in self.SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t in ("h1", "h2", "h3", "h4", "h5", "h6"):
            level = int(t[1])
            self.parts.append("\n\n" + "#" * level + " ")
        elif t == "li":
            self.parts.append("\n- ")
        elif t == "pre":
            self._in_pre = True
            self.parts.append("\n```\n")
        elif t == "br":
            self.parts.append("\n")
        elif t == "hr":
            self.parts.append("\n---\n")
        elif t in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = False
        if t in self.SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if t == "pre":
            self._in_pre = False
            self.parts.append("\n```\n")
        elif t in ("p", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "tr"):
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        if self._skip_depth > 0:
            return
        if self._in_pre:
            self.parts.append(data)
        else:
            collapsed = re.sub(r"[ \t\r\n]+", " ", data)
            if collapsed:
                self.parts.append(collapsed)

    def get_title(self) -> str:
        return re.sub(r"\s+", " ", "".join(self.title_parts)).strip()

    def get_text(self) -> str:
        text = "".join(self.parts)
        lines = [ln.rstrip() for ln in text.splitlines()]
        cleaned: list[str] = []
        blank_run = 0
        for ln in lines:
            if not ln.strip():
                blank_run += 1
                if blank_run <= 1 and cleaned:
                    cleaned.append("")
            else:
                blank_run = 0
                cleaned.append(ln.lstrip() if not ln.startswith("```") else ln)
        return "\n".join(cleaned).strip()


class _DuckDuckGoParser(HTMLParser):
    """Parse DuckDuckGo HTML search results (matching pi-web-access/duckduckgo.ts)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.bot_check = False
        self.no_results = False
        self.results: list[dict] = []
        self._in_ad = False
        self._ad_depth = 0
        self._in_title = False
        self._in_snippet = False
        self._cur_title: list[str] = []
        self._cur_href: str = ""
        self._cur_snippet: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = set((attr_map.get("class") or "").split())
        el_id = attr_map.get("id") or ""
        if "anomaly-modal__box" in cls or el_id == "challenge-form":
            self.bot_check = True
        if "no-results__message" in cls:
            self.no_results = True
        if "result--ad" in cls:
            self._in_ad = True
            self._ad_depth = 1
            return
        if self._in_ad:
            self._ad_depth += 1
            return
        if tag == "a" and "result__a" in cls:
            self._flush_current()
            self._in_title = True
            self._cur_href = (attr_map.get("href") or "").strip()
            self._cur_title = []
            self._cur_snippet = []
        elif "result__snippet" in cls:
            self._in_snippet = True

    def handle_endtag(self, tag: str) -> None:
        if self._in_ad:
            self._ad_depth -= 1
            if self._ad_depth <= 0:
                self._in_ad = False
            return
        if self._in_title and tag == "a":
            self._in_title = False
        if self._in_snippet and tag in ("a", "div", "span", "td"):
            self._in_snippet = False

    def handle_data(self, data: str) -> None:
        if self._in_ad:
            return
        if self._in_title:
            self._cur_title.append(data)
        elif self._in_snippet:
            self._cur_snippet.append(data)

    def _flush_current(self) -> None:
        title = re.sub(r"\s+", " ", "".join(self._cur_title)).strip()
        href = self._cur_href
        snippet = re.sub(r"\s+", " ", "".join(self._cur_snippet)).strip()
        if title and href:
            self.results.append({"title": title, "href": href, "snippet": snippet})
        self._cur_title = []
        self._cur_href = ""
        self._cur_snippet = []

    def finish(self) -> list[dict]:
        self._flush_current()
        return self.results


def _decode_ddg_url(href: str) -> str | None:
    try:
        full = urllib.parse.urljoin(DDG_SEARCH_URL, href)
        parsed = urllib.parse.urlparse(full)
        qs = urllib.parse.parse_qs(parsed.query)
        dest = qs.get("uddg", [full])[0]
        dest_p = urllib.parse.urlparse(dest)
        return dest if dest_p.scheme in ("http", "https") else None
    except ValueError:
        return None


# ------------------------------------------------------------------ search providers
def _search_duckduckgo(query: str, num_results: int, domain_filter: list[str] | None, recency: str | None) -> list[dict]:
    allowed, blocked = _parse_domain_filters(domain_filter)
    q = query
    if len(allowed) == 1:
        q = f"{q} site:{allowed[0]}"
    params = {"q": q}
    if recency in ("day", "week", "month", "year"):
        params["df"] = {"day": "d", "week": "w", "month": "m", "year": "y"}[recency]
    url = DDG_SEARCH_URL + "?" + urllib.parse.urlencode(params)
    status, headers, raw, _ = _http_request(
        url,
        headers={"Accept": "text/html", "User-Agent": DDG_USER_AGENT},
        timeout=SEARCH_TIMEOUT_S,
    )
    html = _decode_bytes(raw, headers.get("content-type", ""))
    parser = _DuckDuckGoParser()
    parser.feed(html)
    if status == 202 or parser.bot_check:
        raise WebError("DuckDuckGo returned a bot-check/rate-limit challenge. Configure BRAVE_API_KEY, TAVILY_API_KEY, SERPER_API_KEY, EXA_API_KEY, or SEARXNG_BASE_URL for reliable search.")

    out: list[dict] = []
    for item in parser.finish():
        dest = _decode_ddg_url(item["href"])
        if not dest or not _url_matches_filters(dest, allowed, blocked):
            continue
        out.append({"title": item["title"], "url": dest, "snippet": item["snippet"]})
        if len(out) >= num_results:
            break
    return out


def _search_brave(cfg: dict, query: str, num_results: int, domain_filter: list[str] | None, recency: str | None) -> list[dict]:
    api_key = _cfg_str(cfg, ("BRAVE_API_KEY",), "braveApiKey")
    if not api_key:
        raise WebError("BRAVE_API_KEY is not configured")
    base = (_cfg_str(cfg, ("BRAVE_BASE_URL",), "braveBaseUrl") or "https://api.search.brave.com/res/v1").rstrip("/")
    allowed, blocked = _parse_domain_filters(domain_filter)
    parts = [query]
    if len(allowed) == 1:
        parts.append(f"site:{allowed[0]}")
    elif len(allowed) > 1:
        parts.append(" OR ".join(f"site:{d}" for d in allowed))
    for d in blocked:
        parts.append(f"NOT site:{d}")
    params = {"q": " ".join(parts), "count": str(min(20, num_results))}
    if recency in ("day", "week", "month", "year"):
        params["freshness"] = {"day": "pd", "week": "pw", "month": "pm", "year": "py"}[recency]
    url = f"{base}/web/search?{urllib.parse.urlencode(params)}"
    _, headers, raw, _ = _http_request(
        url,
        headers={"Accept": "application/json", "X-Subscription-Token": api_key},
    )
    data = json.loads(_decode_bytes(raw, headers.get("content-type", "")))
    out: list[dict] = []
    for item in (data.get("web") or {}).get("results") or []:
        u = item.get("url") or ""
        if not u or not _url_matches_filters(u, allowed, blocked):
            continue
        out.append({
            "title": str(item.get("title") or u),
            "url": u,
            "snippet": str(item.get("description") or ""),
        })
        if len(out) >= num_results:
            break
    return out


def _search_tavily(cfg: dict, query: str, num_results: int, domain_filter: list[str] | None, recency: str | None) -> list[dict]:
    api_key = _cfg_str(cfg, ("TAVILY_API_KEY",), "tavilyApiKey")
    if not api_key:
        raise WebError("TAVILY_API_KEY is not configured")
    allowed, blocked = _parse_domain_filters(domain_filter)
    payload: dict = {
        "api_key": api_key,
        "query": query,
        "max_results": min(20, num_results),
        "include_answer": False,
    }
    if allowed:
        payload["include_domains"] = allowed
    if blocked:
        payload["exclude_domains"] = blocked
    if recency in ("day", "week", "month", "year"):
        payload["time_range"] = recency
    _, headers, raw, _ = _http_request(
        "https://api.tavily.com/search",
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        body=json.dumps(payload).encode("utf-8"),
    )
    data = json.loads(_decode_bytes(raw, headers.get("content-type", "")))
    out: list[dict] = []
    for item in data.get("results") or []:
        u = item.get("url") or ""
        if not u:
            continue
        out.append({
            "title": str(item.get("title") or u),
            "url": u,
            "snippet": str(item.get("content") or ""),
        })
        if len(out) >= num_results:
            break
    return out


def _search_serper(cfg: dict, query: str, num_results: int, domain_filter: list[str] | None, recency: str | None) -> list[dict]:
    api_key = _cfg_str(cfg, ("SERPER_API_KEY",), "serperApiKey")
    if not api_key:
        raise WebError("SERPER_API_KEY is not configured")
    allowed, blocked = _parse_domain_filters(domain_filter)
    parts = [query]
    if len(allowed) == 1:
        parts.append(f"site:{allowed[0]}")
    for d in blocked:
        parts.append(f"-site:{d}")
    payload: dict = {"q": " ".join(parts), "num": min(20, num_results)}
    if recency in ("day", "week", "month", "year"):
        payload["tbs"] = {"day": "qdr:d", "week": "qdr:w", "month": "qdr:m", "year": "qdr:y"}[recency]
    _, headers, raw, _ = _http_request(
        "https://google.serper.dev/search",
        method="POST",
        headers={"Content-Type": "application/json", "X-API-KEY": api_key},
        body=json.dumps(payload).encode("utf-8"),
    )
    data = json.loads(_decode_bytes(raw, headers.get("content-type", "")))
    out: list[dict] = []
    for item in data.get("organic") or []:
        u = item.get("link") or ""
        if not u or not _url_matches_filters(u, allowed, blocked):
            continue
        out.append({
            "title": str(item.get("title") or u),
            "url": u,
            "snippet": str(item.get("snippet") or ""),
        })
        if len(out) >= num_results:
            break
    return out


def _search_exa(cfg: dict, query: str, num_results: int, domain_filter: list[str] | None, recency: str | None) -> list[dict]:
    api_key = _cfg_str(cfg, ("EXA_API_KEY",), "exaApiKey")
    if not api_key:
        raise WebError("EXA_API_KEY is not configured")
    allowed, blocked = _parse_domain_filters(domain_filter)
    payload: dict = {"query": query, "numResults": min(20, num_results), "contents": {"highlights": True}}
    if allowed:
        payload["includeDomains"] = allowed
    if blocked:
        payload["excludeDomains"] = blocked
    _, headers, raw, _ = _http_request(
        "https://api.exa.ai/search",
        method="POST",
        headers={"Content-Type": "application/json", "x-api-key": api_key},
        body=json.dumps(payload).encode("utf-8"),
    )
    data = json.loads(_decode_bytes(raw, headers.get("content-type", "")))
    out: list[dict] = []
    for item in data.get("results") or []:
        u = item.get("url") or ""
        if not u:
            continue
        highlights = item.get("highlights") or []
        snippet = " ... ".join(str(h).strip() for h in highlights if h) or str(item.get("text") or "")[:400]
        out.append({"title": str(item.get("title") or u), "url": u, "snippet": snippet})
        if len(out) >= num_results:
            break
    return out


def _search_searxng(cfg: dict, query: str, num_results: int, domain_filter: list[str] | None, recency: str | None) -> list[dict]:
    base = _cfg_str(cfg, ("SEARXNG_BASE_URL", "SEARXNG_URL"), "searxngBaseUrl")
    if not base:
        raise WebError("SEARXNG_BASE_URL is not configured")
    allowed, blocked = _parse_domain_filters(domain_filter)
    params = {"q": query, "format": "json"}
    if recency in ("day", "week", "month", "year"):
        params["time_range"] = recency
    url = f"{base.rstrip('/')}/search?{urllib.parse.urlencode(params)}"
    extra_headers = {"Accept": "application/json"}
    if isinstance(cfg.get("searxngHeaders"), dict):
        for k, v in cfg["searxngHeaders"].items():
            if isinstance(v, str):
                extra_headers[str(k)] = v
    _, headers, raw, _ = _http_request(url, headers=extra_headers)
    data = json.loads(_decode_bytes(raw, headers.get("content-type", "")))
    out: list[dict] = []
    for item in data.get("results") or []:
        u = item.get("url") or ""
        if not u or not _url_matches_filters(u, allowed, blocked):
            continue
        out.append({
            "title": str(item.get("title") or u),
            "url": u,
            "snippet": str(item.get("content") or ""),
        })
        if len(out) >= num_results:
            break
    return out


# ------------------------------------------------------------------ WebToolset
class WebToolset:
    def __init__(self, max_chars: int = 18000):
        self.max_chars = max(2000, int(max_chars))
        self._lock = threading.Lock()
        self._store: collections.OrderedDict[str, dict] = collections.OrderedDict()

    def _put_store(self, entry: dict) -> str:
        rid = uuid.uuid4().hex[:10]
        with self._lock:
            self._store[rid] = entry
            while len(self._store) > MAX_STORED_RESPONSES:
                self._store.popitem(last=False)
        return rid

    def _get_store(self, rid: str) -> dict | None:
        with self._lock:
            return self._store.get(rid)

    def _pick_provider(self, requested: str | None, cfg: dict) -> str:
        req = (requested or "auto").strip().lower()
        if req not in PROVIDERS:
            raise WebError(f"unknown provider {requested!r}; expected one of: {', '.join(PROVIDERS)}")
        if req != "auto":
            return req
        cfg_default = cfg.get("provider")
        if isinstance(cfg_default, str) and cfg_default.lower() in PROVIDERS and cfg_default.lower() != "auto":
            return cfg_default.lower()
        if _cfg_str(cfg, ("BRAVE_API_KEY",), "braveApiKey"):
            return "brave"
        if _cfg_str(cfg, ("TAVILY_API_KEY",), "tavilyApiKey"):
            return "tavily"
        if _cfg_str(cfg, ("SERPER_API_KEY",), "serperApiKey"):
            return "serper"
        if _cfg_str(cfg, ("EXA_API_KEY",), "exaApiKey"):
            return "exa"
        if _cfg_str(cfg, ("SEARXNG_BASE_URL", "SEARXNG_URL"), "searxngBaseUrl"):
            return "searxng"
        return "duckduckgo"

    def _run_search_one(
        self,
        provider: str,
        cfg: dict,
        query: str,
        num_results: int,
        domain_filter: list[str] | None,
        recency: str | None,
    ) -> tuple[str, list[dict]]:
        runners = {
            "brave": lambda: _search_brave(cfg, query, num_results, domain_filter, recency),
            "tavily": lambda: _search_tavily(cfg, query, num_results, domain_filter, recency),
            "serper": lambda: _search_serper(cfg, query, num_results, domain_filter, recency),
            "exa": lambda: _search_exa(cfg, query, num_results, domain_filter, recency),
            "searxng": lambda: _search_searxng(cfg, query, num_results, domain_filter, recency),
            "duckduckgo": lambda: _search_duckduckgo(query, num_results, domain_filter, recency),
        }
        return provider, runners[provider]()

    def _fetch_one(self, url: str, mode: str = "readable") -> dict:
        status, headers, raw, final_url = _http_request(
            url,
            headers={"Accept": "text/html,application/xhtml+xml,text/plain,application/json;q=0.9,*/*;q=0.5"},
            timeout=FETCH_TIMEOUT_S,
        )
        ctype = headers.get("content-type", "")
        if "pdf" in ctype.lower() or b"\x00" in raw[:4096]:
            return {
                "url": final_url,
                "status": status,
                "title": "",
                "content": f"[binary or non-text response: {ctype or 'unknown'}, {len(raw):,} bytes]",
            }
        text = _decode_bytes(raw, ctype)
        if mode == "raw" or ("html" not in ctype.lower() and not text.lstrip()[:64].lower().startswith(("<!doctype", "<html"))):
            return {"url": final_url, "status": status, "title": "", "content": text}

        parser = _ReadableHTMLParser()
        parser.feed(text)
        return {
            "url": final_url,
            "status": status,
            "title": parser.get_title(),
            "content": parser.get_text(),
        }

    # ------------------------------------------------------------------ tool: web_search
    def tool_web_search(self, args: dict) -> str:
        queries: list[str] = []
        if isinstance(args.get("query"), str) and args["query"].strip():
            queries.append(args["query"].strip())
        if isinstance(args.get("queries"), list):
            for q in args["queries"]:
                if isinstance(q, str) and q.strip() and q.strip() not in queries:
                    queries.append(q.strip())
        if not queries:
            raise WebError("provide either 'query' or 'queries'")

        num_results = max(1, min(int(args.get("numResults") or 5), 20))
        include_content = bool(args.get("includeContent", False))
        recency = args.get("recencyFilter")
        if recency is not None and recency not in ("day", "week", "month", "year"):
            raise WebError("recencyFilter must be one of: day, week, month, year")
        domain_filter = args.get("domainFilter")
        if domain_filter is not None and not isinstance(domain_filter, list):
            raise WebError("domainFilter must be an array of strings")

        cfg = _load_web_config()
        provider = self._pick_provider(args.get("provider"), cfg)

        def do_q(q: str) -> dict:
            try:
                used, results = self._run_search_one(provider, cfg, q, num_results, domain_filter, recency)
                return {"query": q, "provider": used, "results": results, "error": None}
            except Exception as e:
                if (args.get("provider") or "auto") == "auto" and provider != "duckduckgo":
                    try:
                        used, results = self._run_search_one("duckduckgo", cfg, q, num_results, domain_filter, recency)
                        return {"query": q, "provider": used, "results": results, "error": None}
                    except Exception:
                        pass
                return {"query": q, "provider": provider, "results": [], "error": str(e)}

        with ThreadPoolExecutor(max_workers=min(4, len(queries))) as pool:
            query_blocks = list(pool.map(do_q, queries))

        fetched_pages: list[dict] = []
        if include_content:
            urls_to_fetch: list[str] = []
            for blk in query_blocks:
                for r in blk["results"]:
                    if r["url"] not in urls_to_fetch:
                        urls_to_fetch.append(r["url"])
                    if len(urls_to_fetch) >= 5:
                        break
                if len(urls_to_fetch) >= 5:
                    break
            if urls_to_fetch:
                def safe_fetch(u: str) -> dict:
                    try:
                        return self._fetch_one(u, mode="readable")
                    except Exception as e:
                        return {"url": u, "status": 0, "title": "", "content": f"[fetch failed: {e}]"}
                with ThreadPoolExecutor(max_workers=min(4, len(urls_to_fetch))) as pool:
                    fetched_pages = list(pool.map(safe_fetch, urls_to_fetch))

        rid = self._put_store({"kind": "web_search", "queries": query_blocks, "pages": fetched_pages, "ts": time.time()})

        lines: list[str] = [f"responseId: {rid}"]
        all_failed = True
        for idx, blk in enumerate(query_blocks):
            lines.append(f"\n## Query [{idx}] ({blk['provider']}): {blk['query']}")
            if blk["error"]:
                lines.append(f"Error: {blk['error']}")
                continue
            all_failed = False
            if not blk["results"]:
                lines.append("No results found.")
                continue
            for r_i, r in enumerate(blk["results"], 1):
                lines.append(f"{r_i}. {r['title']}\n   URL: {r['url']}")
                if r.get("snippet"):
                    lines.append(f"   {r['snippet']}")

        if fetched_pages:
            lines.append("\n## Fetched Content Previews")
            for p_i, p in enumerate(fetched_pages):
                preview = p["content"][:1200]
                more = f" ... ({len(p['content']):,} chars total; use get_search_content with responseId={rid!r}, urlIndex={p_i})" if len(p["content"]) > 1200 else ""
                lines.append(f"\n### [{p_i}] {p['title'] or p['url']}\nURL: {p['url']}\n{preview}{more}")

        if all_failed:
            raise WebError("\n".join(lines))

        out = "\n".join(lines).strip()
        if len(out) > self.max_chars:
            out = out[: self.max_chars] + f"\n\n[... truncated. Use get_search_content with responseId={rid!r} to inspect full results.]"
        return out

    # ------------------------------------------------------------------ tool: fetch_content
    def tool_fetch_content(self, args: dict) -> str:
        urls: list[str] = []
        if isinstance(args.get("url"), str) and args["url"].strip():
            urls.append(args["url"].strip())
        if isinstance(args.get("urls"), list):
            for u in args["urls"]:
                if isinstance(u, str) and u.strip() and u.strip() not in urls:
                    urls.append(u.strip())
        if not urls:
            raise WebError("provide either 'url' or 'urls'")
        mode = str(args.get("mode") or "readable").strip().lower()
        if mode not in ("readable", "raw"):
            raise WebError("mode must be 'readable' or 'raw'")

        def safe_fetch(u: str) -> dict:
            try:
                return {**self._fetch_one(u, mode=mode), "error": None}
            except Exception as e:
                return {"url": u, "status": 0, "title": "", "content": "", "error": str(e)}

        with ThreadPoolExecutor(max_workers=min(4, len(urls))) as pool:
            pages = list(pool.map(safe_fetch, urls))

        rid = self._put_store({"kind": "fetch_content", "pages": pages, "ts": time.time()})

        if all(p["error"] for p in pages):
            errs = "\n".join(f"- {p['url']}: {p['error']}" for p in pages)
            raise WebError(f"Failed to fetch content:\n{errs}")

        per_page_budget = max(1500, (self.max_chars - 500) // len(pages))
        lines = [f"responseId: {rid}"]
        for idx, p in enumerate(pages):
            header = f"\n## [{idx}] {p['title'] or p['url']}\nURL: {p['url']}"
            if p["error"]:
                lines.append(f"{header}\nError: {p['error']}")
                continue
            content = p["content"]
            if len(content) > per_page_budget:
                snippet = content[:per_page_budget]
                lines.append(
                    f"{header}\n{snippet}\n\n"
                    f"[Showing first {per_page_budget:,} of {len(content):,} chars. "
                    f"Use get_search_content with responseId={rid!r}, urlIndex={idx}, offset={per_page_budget} to continue.]"
                )
            else:
                lines.append(f"{header}\n{content or '(empty page)'}")
        return "\n".join(lines).strip()

    # ------------------------------------------------------------------ tool: get_search_content
    def tool_get_search_content(self, args: dict) -> str:
        rid = str(args.get("responseId") or "").strip()
        if not rid:
            raise WebError("responseId is required")
        entry = self._get_store(rid)
        if entry is None:
            raise WebError(f"no stored response found for responseId={rid!r} (it may have expired)")

        text = ""
        label = rid
        pages = entry.get("pages") or []
        queries = entry.get("queries") or []

        if args.get("url") is not None or args.get("urlIndex") is not None or (entry["kind"] == "fetch_content" and not queries):
            if not pages:
                raise WebError(f"responseId={rid!r} has no fetched page content")
            selected = None
            if args.get("urlIndex") is not None:
                idx = int(args["urlIndex"])
                if 0 <= idx < len(pages):
                    selected = pages[idx]
                else:
                    raise WebError(f"urlIndex {idx} out of range (0..{len(pages) - 1})")
            elif args.get("url"):
                want = str(args["url"]).strip()
                selected = next((p for p in pages if p["url"] == want or want in p["url"]), None)
                if selected is None:
                    raise WebError(f"url {want!r} not found in responseId={rid!r}")
            else:
                selected = pages[0]
            label = selected["url"]
            text = selected["content"] or f"Error: {selected.get('error') or 'empty'}"
        else:
            selected_q = None
            if args.get("queryIndex") is not None:
                idx = int(args["queryIndex"])
                if 0 <= idx < len(queries):
                    selected_q = queries[idx]
                else:
                    raise WebError(f"queryIndex {idx} out of range (0..{len(queries) - 1})")
            elif args.get("query"):
                want = str(args["query"]).strip().lower()
                selected_q = next((q for q in queries if q["query"].lower() == want or want in q["query"].lower()), None)
                if selected_q is None:
                    raise WebError(f"query {args['query']!r} not found in responseId={rid!r}")
            else:
                selected_q = queries[0] if queries else None
            if selected_q is None:
                raise WebError(f"responseId={rid!r} has no query results")
            label = f"query: {selected_q['query']}"
            text = "\n\n".join(
                f"{i}. {r['title']}\nURL: {r['url']}\n{r.get('snippet', '')}"
                for i, r in enumerate(selected_q["results"], 1)
            ) or "No results."

        find_text = args.get("findText")
        if find_text is not None:
            needles = [find_text] if isinstance(find_text, str) else [str(x) for x in find_text if str(x)]
            if not needles:
                raise WebError("findText must be non-empty")
            mode = str(args.get("findMode") or "case-insensitive").lower()
            flags = 0 if mode == "exact" else re.IGNORECASE
            passages: list[str] = []
            for needle in needles:
                rx = re.compile(re.escape(needle), flags)
                hits = list(rx.finditer(text))[:8]
                if not hits:
                    passages.append(f"No matches for {needle!r} in {label}.")
                    continue
                for m in hits:
                    lo = max(0, m.start() - 250)
                    hi = min(len(text), m.end() + 350)
                    passages.append(f"[offset {m.start()}] ...{text[lo:hi]}...")
            out = "\n\n---\n\n".join(passages)
            return out[: self.max_chars]

        offset = max(0, int(args.get("offset") or 0))
        limit = max(1, min(int(args.get("limit") or self.max_chars), self.max_chars))
        total = len(text)
        if offset >= total and total > 0:
            raise WebError(f"offset {offset} is beyond content length ({total} chars)")
        chunk = text[offset : offset + limit]
        end = offset + len(chunk)
        header = f"[{label} | chars {offset}-{end} of {total}]"
        if end < total:
            footer = f"\n\n[Use offset={end} to continue.]"
        else:
            footer = ""
        return f"{header}\n{chunk}{footer}"
