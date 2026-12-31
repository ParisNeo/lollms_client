
"""Web Search & Fetch Toolset for LCP.

Provides web search (multiple pluggable engines) and URL content fetching
capabilities conforming to the LCP authoring guide (Seam A, workspace-anchored,
never-raising init).

Engine selection
----------------
`tool_web_search` can target a specific engine or `"auto"`. Supported engines:

* ``duckduckgo`` — keyless HTML endpoint (default fallback).
* ``searxng``    — self-hosted meta-search; needs a ``base_url``.
* ``brave``      — Brave Search API (needs an API key).
* ``serper``     — Google results via serper.dev (needs an API key).
* ``tavily``     — Tavily Search API (needs an API key).

Credentials are NEVER passed as tool parameters. They are read from the
lollms_client secrets subsystem under canonical refs:

    websearch:<engine>:api_key        (brave / serper / tavily)
    websearch:searxng:base_url        (searxng instance URL)

Configure them with the secret binding (vault_file / env_file / os_keyring),
e.g. ``set_secret(SecretRef("websearch:brave:api_key"), "<key>")``.

Requirements: standard library only (urllib, html.parser, json).
"""

from pathlib import Path
import json
import time
import urllib.request
import urllib.parse
import urllib.error
import html.parser
import re

__lcp_tool_binding__ = True  # Explicit marker for binding detection
TOOL_LIBRARY_LOAD_FLAG = "enable_websearch"

_WORKSPACE = Path(".")

_BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

# Class presence checked via lookahead so attribute order (class↔href) never matters.
_RESULT_TITLE_HREF = re.compile(
    r'<a(?=[^>]*\bclass="result__a")[^>]*\bhref="([^"]+)"[^>]*>(.*?)</a>',
    re.DOTALL | re.IGNORECASE,
)
_RESULT_SNIPPET = re.compile(
    r'<a(?=[^>]*\bclass="result__snippet")[^>]*>(.*?)</a>',
    re.DOTALL | re.IGNORECASE,
)
_LITE_LINK = re.compile(
    r'<a(?=[^>]*\bclass=["\']result-link["\'])[^>]*\bhref="([^"]+)"[^>]*>(.*?)</a>',
    re.DOTALL | re.IGNORECASE,
)
_LITE_SNIPPET = re.compile(
    r'<td(?=[^>]*\bclass=["\']result-snippet["\'])[^>]*>(.*?)</td>',
    re.DOTALL | re.IGNORECASE,
)

# ── Engine registry ──────────────────────────────────────────────────────────
# Each entry declares how to authenticate/serialize a request and how to turn
# the provider's JSON payload into the canonical [{title, url, snippet}] list.
# `needs_key` / `needs_base_url` drive the config validation + availability
# reporting without any per-engine branching in `tool_web_search`.
_SEARCH_ENGINES = {
    "duckduckgo": {
        "needs_key": False,
        "needs_base_url": False,
        "label": "DuckDuckGo (keyless HTML endpoint)",
    },
    "searxng": {
        "needs_key": False,
        "needs_base_url": True,
        "label": "SearXNG (self-hosted meta-search)",
    },
    "brave": {
        "needs_key": True,
        "needs_base_url": False,
        "label": "Brave Search API",
    },
    "serper": {
        "needs_key": True,
        "needs_base_url": False,
        "label": "Serper.dev (Google results)",
    },
    "tavily": {
        "needs_key": True,
        "needs_base_url": False,
        "label": "Tavily Search API",
    },
}

_DEFAULT_ENGINE = "duckduckgo"


def init_tools_library(config=None):
    """Never raises: dependency checks or configuration loading soft-fail."""
    try:
        # Configuration is resolved lazily at call time from the secrets
        # subsystem, so nothing to load here.
        pass
    except Exception:
        pass  # Soft-fail per LCP contract


def _resolve_workspace_path(relative_path: str) -> Path:
    """Resolve a workspace-relative reference; reject absolute paths and '..'."""
    cleaned = Path(str(relative_path).strip())
    if cleaned.is_absolute() or ".." in cleaned.parts:
        raise ValueError(
            "Absolute paths and '..' are forbidden. Use a workspace-relative path."
        )
    return (_WORKSPACE / cleaned).resolve()


class _HTMLTextExtractor(html.parser.HTMLParser):
    """Simple HTML parser to strip tags and extract plain text."""
    def __init__(self):
        super().__init__()
        self.text = []

    def handle_data(self, data):
        text = data.strip()
        if text:
            self.text.append(text)

    def get_text(self):
        return " ".join(self.text)


def _clean_fragment(fragment: str) -> str:
    """Strip tags from an HTML fragment using a FRESH parser instance."""
    parser = _HTMLTextExtractor()
    parser.feed(fragment)
    parser.close()
    return html.parser.unescape(parser.get_text()).strip()


def _unwrap_ddg_link(href: str) -> str:
    """Unwrap DuckDuckGo redirect links to the real target URL."""
    href = html.parser.unescape(href)
    if "uddg=" in href:
        try:
            parsed = urllib.parse.urlparse(href)
            query = urllib.parse.parse_qs(parsed.query)
            if query.get("uddg"):
                return urllib.parse.unquote(query["uddg"][0])
        except Exception:
            pass
    if href.startswith("//"):
        return "https:" + href
    return href


def _http_fetch(url: str, data=None, headers=None, timeout: int = 12) -> str:
    """Fetch a URL with browser-like headers. Raises on HTTP/transport errors."""
    merged = dict(_BROWSER_HEADERS)
    if headers:
        merged.update(headers)
    req = urllib.request.Request(url, data=data, headers=merged)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="ignore")


def _ddg_fetch(url: str, data=None) -> str:
    """Fetch a DuckDuckGo endpoint with browser-like headers."""
    return _http_fetch(url, data=data)


def _extract_html_results(page: str, max_results: int):
    """Extract results from html.duckduckgo.com output, pairing each title
    anchor with the first snippet occurring after it."""
    results = []
    seen_urls = set()
    snippets = list(_RESULT_SNIPPET.finditer(page))
    for match in _RESULT_TITLE_HREF.finditer(page):
        url = _unwrap_ddg_link(match.group(1))
        if url in seen_urls:
            continue
        snippet = ""
        for snip_match in snippets:
            if snip_match.start() > match.start():
                snippet = _clean_fragment(snip_match.group(1))
                break
        results.append({
            "title": _clean_fragment(match.group(2)),
            "url": url,
            "snippet": snippet,
        })
        seen_urls.add(url)
        if len(results) >= max_results:
            break
    return results


def _extract_lite_results(page: str, max_results: int):
    """Extract results from lite.duckduckgo.com output, pairing each link
    with the first snippet occurring after it."""
    results = []
    seen_urls = set()
    snippets = list(_LITE_SNIPPET.finditer(page))
    for match in _LITE_LINK.finditer(page):
        url = _unwrap_ddg_link(match.group(1))
        if url in seen_urls:
            continue
        snippet = ""
        for snip_match in snippets:
            if snip_match.start() > match.start():
                snippet = _clean_fragment(snip_match.group(1))
                break
        results.append({
            "title": _clean_fragment(match.group(2)),
            "url": url,
            "snippet": snippet,
        })
        seen_urls.add(url)
        if len(results) >= max_results:
            break
    return results


# ── Secrets resolution ───────────────────────────────────────────────────────


def _get_secrets_binding(lollms_client_instance):
    """Return the secret binding from the client, or None. Never raises."""
    if lollms_client_instance is None:
        return None
    try:
        # Decorrelated accessor: ensure + fetch the mounted SECRET binding.
        if hasattr(lollms_client_instance, "get_modality_binding"):
            binding = lollms_client_instance.get_modality_binding("secrets")
            if binding is not None:
                return binding
        if hasattr(lollms_client_instance, "ensure_secrets"):
            try:
                lollms_client_instance.ensure_secrets()
            except Exception:
                pass
        return getattr(lollms_client_instance, "secrets", None)
    except Exception:
        return None


def _resolve_engine_secret(lollms_client_instance, engine: str, field: str):
    """Resolve a per-engine secret from the secrets subsystem.

    Canonical key: ``websearch:<engine>:<field>`` (e.g.
    ``websearch:brave:api_key``). Returns the value or None. NEVER logs or
    returns the value inside an error message.
    """
    binding = _get_secrets_binding(lollms_client_instance)
    if binding is None or not hasattr(binding, "get_secret"):
        return None
    try:
        from lollms_client.secret_bindings import SecretRef
        ref = SecretRef(key=f"websearch:{engine}:{field}", scope="global")
        value = binding.get_secret(ref)
        if value is not None:
            value = str(value).strip()
        return value or None
    except Exception:
        return None


def _engine_configured(lollms_client_instance, engine: str) -> bool:
    """True when the engine's mandatory configuration is available."""
    spec = _SEARCH_ENGINES.get(engine)
    if not spec:
        return False
    if spec.get("needs_base_url") and not _resolve_engine_secret(
        lollms_client_instance, engine, "base_url"
    ):
        return False
    if spec.get("needs_key") and not _resolve_engine_secret(
        lollms_client_instance, engine, "api_key"
    ):
        return False
    return True


def _available_engines(lollms_client_instance) -> list:
    """Ordered list of engines that are currently usable (config present)."""
    available = []
    for name in _SEARCH_ENGINES:
        if _engine_configured(lollms_client_instance, name):
            available.append(name)
    if _DEFAULT_ENGINE not in available:
        # DuckDuckGo is always usable (keyless) — keep it in the list.
        available.append(_DEFAULT_ENGINE)
    return available


# ── Engine implementations ───────────────────────────────────────────────────
# Each returns a list of {title, url, snippet} dicts. Raising is fine: the
# caller wraps the dispatch and reports the failure diagnostics.


def _search_duckduckgo(query: str, max_results: int, lollms_client_instance) -> list:
    """Keyless DuckDuckGo HTML search with the classic 3-attempt chain."""
    encoded_query = urllib.parse.quote_plus(query)
    post_data = urllib.parse.urlencode({"q": query}).encode("utf-8")
    results = []
    diagnostics = []
    attempts = [
        ("GET-html", lambda: _ddg_fetch(f"https://html.duckduckgo.com/html/?q={encoded_query}"), _extract_html_results),
        ("POST-html", lambda: _ddg_fetch("https://html.duckduckgo.com/html/", data=post_data), _extract_html_results),
        ("GET-lite", lambda: _ddg_fetch(f"https://lite.duckduckgo.com/lite/?q={encoded_query}"), _extract_lite_results),
    ]
    for name, fetch, extractor in attempts:
        try:
            page = fetch()
            results = extractor(page, max_results)
            if results:
                break
            diagnostics.append(f"{name}: 0 results parsed")
        except Exception as ex:
            diagnostics.append(f"{name}: {ex}")
    if not results:
        raise RuntimeError(
            "DuckDuckGo returned no parseable results (possible bot-block or "
            "markup change). Attempts: " + "; ".join(diagnostics)
        )
    return results


def _search_searxng(query: str, max_results: int, lollms_client_instance) -> list:
    """SearXNG JSON search against a configured base_url."""
    base_url = _resolve_engine_secret(lollms_client_instance, "searxng", "base_url")
    if not base_url:
        raise RuntimeError(
            "engine 'searxng' requires a base_url; set secret "
            "'websearch:searxng:base_url' (e.g. https://searx.example.org)."
        )
    endpoint = base_url.rstrip("/") + "/search"
    params = urllib.parse.urlencode({
        "q": query,
        "format": "json",
        "language": "en",
    })
    raw = _http_fetch(
        f"{endpoint}?{params}",
        headers={"Accept": "application/json"},
    )
    data = json.loads(raw)
    results = []
    for item in (data.get("results") or [])[:max_results]:
        results.append({
            "title": str(item.get("title") or "").strip(),
            "url": str(item.get("url") or "").strip(),
            "snippet": str(item.get("content") or item.get("snippet") or "").strip(),
        })
    return results


def _search_brave(query: str, max_results: int, lollms_client_instance) -> list:
    """Brave Search API (X-Subscription-Token header)."""
    api_key = _resolve_engine_secret(lollms_client_instance, "brave", "api_key")
    if not api_key:
        raise RuntimeError(
            "engine 'brave' requires an API key; set secret "
            "'websearch:brave:api_key'."
        )
    params = urllib.parse.urlencode({"q": query, "count": max_results})
    raw = _http_fetch(
        f"https://api.search.brave.com/res/v1/web/search?{params}",
        headers={
            "X-Subscription-Token": api_key,
            "Accept": "application/json",
        },
    )
    data = json.loads(raw)
    results = []
    web = ((data.get("web") or {}).get("results")) or []
    for item in web[:max_results]:
        results.append({
            "title": str(item.get("title") or "").strip(),
            "url": str(item.get("url") or "").strip(),
            "snippet": str(item.get("description") or "").strip(),
        })
    return results


def _search_serper(query: str, max_results: int, lollms_client_instance) -> list:
    """Google results via serper.dev (X-API-KEY header, POST JSON)."""
    api_key = _resolve_engine_secret(lollms_client_instance, "serper", "api_key")
    if not api_key:
        raise RuntimeError(
            "engine 'serper' requires an API key; set secret "
            "'websearch:serper:api_key'."
        )
    body = json.dumps({"q": query, "num": max_results}).encode("utf-8")
    raw = _http_fetch(
        "https://google.serper.dev/search",
        data=body,
        headers={
            "X-API-KEY": api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    data = json.loads(raw)
    results = []
    for item in (data.get("organic") or [])[:max_results]:
        results.append({
            "title": str(item.get("title") or "").strip(),
            "url": str(item.get("link") or "").strip(),
            "snippet": str(item.get("snippet") or "").strip(),
        })
    return results


def _search_tavily(query: str, max_results: int, lollms_client_instance) -> list:
    """Tavily Search API (api_key in the JSON body, POST)."""
    api_key = _resolve_engine_secret(lollms_client_instance, "tavily", "api_key")
    if not api_key:
        raise RuntimeError(
            "engine 'tavily' requires an API key; set secret "
            "'websearch:tavily:api_key'."
        )
    body = json.dumps({
        "api_key": api_key,
        "query": query,
        "max_results": max_results,
    }).encode("utf-8")
    raw = _http_fetch(
        "https://api.tavily.com/search",
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        timeout=20,
    )
    data = json.loads(raw)
    results = []
    for item in (data.get("results") or [])[:max_results]:
        results.append({
            "title": str(item.get("title") or "").strip(),
            "url": str(item.get("url") or "").strip(),
            "snippet": str(item.get("content") or "").strip(),
        })
    return results


_ENGINE_DISPATCH = {
    "duckduckgo": _search_duckduckgo,
    "searxng": _search_searxng,
    "brave": _search_brave,
    "serper": _search_serper,
    "tavily": _search_tavily,
}


def _run_engine(engine: str, query: str, max_results: int, client) -> list:
    """Dispatch a search to one engine, raising on any failure."""
    fn = _ENGINE_DISPATCH.get(engine)
    if fn is None:
        raise RuntimeError(f"unknown search engine '{engine}'.")
    return fn(query, max_results, client)


def _resolve_requested_engine(engine: str, client) -> str:
    """Normalize the requested engine ('auto' → first configured)."""
    requested = (engine or "auto").strip().lower()
    if requested in ("", "auto"):
        # Prefer a configured keyed/self-hosted engine when available, else
        # fall back to the keyless default.
        for name, spec in _SEARCH_ENGINES.items():
            if name == _DEFAULT_ENGINE:
                continue
            if _engine_configured(client, name):
                return name
        return _DEFAULT_ENGINE
    if requested not in _SEARCH_ENGINES:
        raise ValueError(
            f"unknown engine '{engine}'. Supported: {', '.join(_SEARCH_ENGINES)}."
        )
    return requested


def tool_web_search(
    query: str,
    max_results: int = 5,
    save_to_file: str = "",
    engine: str = "auto",
    lollms_client_instance=None,
):
    """Perform a web search using a pluggable engine and return relevant
    search snippets and sources.

    Args:
        query (str): The search query string.
        max_results (int, optional): Maximum number of results to return (default 5).
        save_to_file (str, optional): Workspace-relative filename to save results as JSON.
        engine (str, optional): Search engine to use: 'auto' (pick the first
            configured engine, else DuckDuckGo), 'duckduckgo', 'searxng',
            'brave', 'serper' or 'tavily'.

    Notes:
        Credentials are read from the client secrets subsystem
        (``websearch:<engine>:api_key`` / ``websearch:searxng:base_url``), never
        from parameters.
    """
    try:
        query = query.strip()
        if not query:
            return {"success": False, "error": "Search query cannot be empty."}

        try:
            max_results = max(1, int(max_results))
        except (TypeError, ValueError):
            max_results = 5

        try:
            selected_engine = _resolve_requested_engine(engine, lollms_client_instance)
        except ValueError as ex:
            return {
                "success": False,
                "error": str(ex),
                "available_engines": _available_engines(lollms_client_instance),
            }

        # Fail fast with an actionable message when the engine lacks config.
        if not _engine_configured(lollms_client_instance, selected_engine):
            spec = _SEARCH_ENGINES.get(selected_engine, {})
            missing = "api_key" if spec.get("needs_key") else "base_url"
            return {
                "success": False,
                "error": (
                    f"engine '{selected_engine}' is not configured: missing secret "
                    f"'websearch:{selected_engine}:{missing}'. Configure it via the "
                    f"secrets subsystem, or choose another engine."
                ),
                "engine": selected_engine,
                "available_engines": _available_engines(lollms_client_instance),
            }

        results = _run_engine(selected_engine, query, max_results, lollms_client_instance)
        if not results:
            return {
                "success": False,
                "error": (
                    f"Web search on '{selected_engine}' returned no results for "
                    f"query '{query}'."
                ),
                "engine": selected_engine,
                "results": [],
                "available_engines": _available_engines(lollms_client_instance),
            }

        for i, r in enumerate(results, start=1):
            r["index"] = i

        date_stamp = time.strftime("%Y-%m-%d")
        output_text = (
            f"Found {len(results)} results for query: '{query}' via {selected_engine} "
            f"(searched on {date_stamp})\n\n"
        )
        for r in results:
            output_text += f"[{r['index']}] {r['title']}\nURL: {r['url']}\nSnippet: {r['snippet']}\n\n"

        context_files = []
        if save_to_file:
            out_path = _resolve_workspace_path(save_to_file)
            out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
            context_files.append(out_path.name)
            output_text += f"Saved search results to workspace file: {out_path.name}"

        return {
            "success": True,
            "output": output_text.strip(),
            "results": results,
            "engine": selected_engine,
            "available_engines": _available_engines(lollms_client_instance),
            "context_files": context_files,
        }

    except Exception as ex:
        return {
            "success": False,
            "error": f"Web search failed: {str(ex)}",
            "available_engines": _available_engines(lollms_client_instance),
        }


def tool_web_fetch(url: str, save_to_file: str = ""):
    """Retrieve and read text content from a specific web URL (webfetch).

    Args:
        url (str): The full http/https URL to fetch.
        save_to_file (str, optional): Workspace-relative filename to save fetched page content.
    """
    try:
        url = url.strip()
        if not url.startswith(("http://", "https://")):
            return {"success": False, "error": "Invalid URL. Must start with http:// or https://."}

        req = urllib.request.Request(url, headers=_BROWSER_HEADERS)

        with urllib.request.urlopen(req, timeout=15) as response:
            html_content = response.read().decode("utf-8", errors="ignore")

        # Strip HTML tags to get clean readable text for the LLM
        parser = _HTMLTextExtractor()
        parser.feed(html_content)
        page_text = parser.get_text()

        # Truncate if extremely long to respect context windows (~15,000 chars max)
        if len(page_text) > 15000:
            page_text = page_text[:15000] + "\n[Content truncated due to length...]"

        context_files = []
        if save_to_file:
            out_path = _resolve_workspace_path(save_to_file)
            out_path.write_text(page_text, encoding="utf-8")
            context_files.append(out_path.name)

        return {
            "success": True,
            "output": f"Successfully fetched content from {url}:\n\n{page_text}",
            "file_name": save_to_file if save_to_file else None,
            "context_files": context_files
        }

    except Exception as ex:
        return {
            "success": False,
            "error": f"Web fetch failed for {url}: {str(ex)}"
        }
