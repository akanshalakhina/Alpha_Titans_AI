"""
Search provider abstraction - the deterministic half of research.

WHY THIS EXISTS
---------------
A language model does not know what is trending today, and asking it to
pretend is how you get confident, plausible, invented statistics. So the
division here is strict:

    this module          fetches real results from a real provider
    ResearchAgent/LLM    synthesises ONLY what this module returned

If this module returns nothing, the agent reports insufficient signal. It does
not fill the gap from the model's memory.

NO NEW DEPENDENCIES
-------------------
Every provider is plain HTTPS and JSON, reached with urllib - the same way
server/vision.py and llm_tools.py already talk to model APIs. The `tavily`
package happens to be installed in this environment but is NOT in
requirements.txt, so building on it would add an undeclared dependency for no
benefit: its REST endpoint is three lines of urllib.

PROVIDERS
---------
    AT_SEARCH_PROVIDER = tavily | brave | youtube | none   (default: none)
    AT_SEARCH_API_KEY  = ...        no key => provider `none`
    AT_SEARCH_TIMEOUT  = 20         seconds
    AT_SEARCH_MAX      = 8          results per query

`none` is a first-class, supported state - not an error. It returns no
results, the agent degrades honestly, and the video pipeline is unaffected.

EVERY RESULT IS UNTRUSTED
-------------------------
Provider responses are third-party text. Titles, snippets and URLs are
length-capped, URLs are scheme-checked, and nothing from a result is ever
interpolated into a command, a path or a query.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Callable

PROVIDERS = ("tavily", "brave", "youtube", "claude", "none")

DEFAULT_TIMEOUT = 20.0
DEFAULT_MAX_RESULTS = 8
MAX_TITLE = 200
MAX_SNIPPET = 600
MAX_URL = 500
ALLOWED_SCHEMES = ("http", "https")


@dataclass
class SearchHit:
    """One result, already sanitised. Provenance is mandatory."""

    title: str
    url: str
    snippet: str = ""
    source: str = ""                 # which provider produced it
    published_at: str | None = None  # None when the provider gave no date
    retrieved_at: float = field(default_factory=time.time)
    score: float | None = None

    def as_dict(self) -> dict:
        return {"title": self.title, "url": self.url, "snippet": self.snippet,
                "source": self.source, "published_at": self.published_at,
                "retrieved_at": self.retrieved_at, "score": self.score}


@dataclass
class SearchOutcome:
    """What a query produced, including why it produced nothing."""

    query: str
    hits: list[SearchHit] = field(default_factory=list)
    provider: str = "none"
    error: str | None = None
    wall_s: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error is None


# ------------------------------------------------------------- config

def _env(key: str, default=None):
    v = os.environ.get(key)
    return v if v not in (None, "") else default


def claude_key() -> str | None:
    return _env("AT_FALLBACK_API_KEY") or _env("ANTHROPIC_API_KEY")


def api_key() -> str | None:
    if provider() == "claude":
        return claude_key()
    return _env("AT_SEARCH_API_KEY")


def provider() -> str:
    p = (_env("AT_SEARCH_PROVIDER", "") or "").lower()
    if p in PROVIDERS:
        return p
    # A key with no explicit provider means tavily, the only one whose free
    # tier needs nothing else. With no search key but a Claude key, Claude's
    # own web search ($10 per 1,000 searches plus tokens) does the looking.
    if _env("AT_SEARCH_API_KEY"):
        return "tavily"
    return "claude" if claude_key() else "none"


CLAUDE_SEARCH_MODEL = "claude-sonnet-5-6"   # finding pages, not judging video
CLAUDE_SEARCH_USES = 2                      # searches per query, at most


def timeout_s() -> float:
    try:
        return max(5.0, float(_env("AT_SEARCH_TIMEOUT", DEFAULT_TIMEOUT)))
    except (TypeError, ValueError):
        return DEFAULT_TIMEOUT


def max_results() -> int:
    try:
        return max(1, min(20, int(_env("AT_SEARCH_MAX", DEFAULT_MAX_RESULTS))))
    except (TypeError, ValueError):
        return DEFAULT_MAX_RESULTS


# --------------------------------------------------------- sanitising

def _clean_url(raw) -> str | None:
    """A URL we are willing to store. Never fetched, only recorded."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    u = raw.strip()[:MAX_URL]
    try:
        parsed = urllib.parse.urlparse(u)
    except ValueError:
        return None
    if parsed.scheme.lower() not in ALLOWED_SCHEMES or not parsed.netloc:
        return None
    return u


def _clean_text(raw, limit: int) -> str:
    if not isinstance(raw, (str, int, float)):
        return ""
    return " ".join(str(raw).split())[:limit]


def _hit(title, url, snippet, source, published=None, score=None
         ) -> SearchHit | None:
    u = _clean_url(url)
    t = _clean_text(title, MAX_TITLE)
    if not u or not t:
        return None                      # provenance is not optional
    pub = _clean_text(published, 40) or None
    try:
        sc = float(score) if score is not None else None
    except (TypeError, ValueError):
        sc = None
    return SearchHit(title=t, url=u, snippet=_clean_text(snippet, MAX_SNIPPET),
                     source=source, published_at=pub, score=sc)


# ------------------------------------------------------------- client

def archive_hits(database, query, limit):
    """Find archived channel examples without sending a query to a provider."""
    import re
    import sqlite3
    from contextlib import closing

    def terms(text):
        words = re.findall(r"[a-z]{3,}", (text or "").lower())
        ignore = {"alpha", "titans", "the", "and", "for", "trends", "popular",
                  "videos", "video", "from", "with", "how", "this", "builds"}
        return {"robot" if word.startswith("robot") else word.rstrip("s")
                for word in words if word not in ignore}

    keywords = terms(query)
    ranked = {}
    try:
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True,
                                     timeout=3)) as db:
            records = db.execute("SELECT video_id,title,published_at,fetched_at "
                                 "FROM raw_videos ORDER BY fetched_at DESC")
            for video_id, title, published, fetched in records:
                if not re.fullmatch(r"[a-zA-Z0-9_-]{11}", video_id or ""):
                    continue
                common = terms(title) & keywords
                if not common or video_id in ranked:
                    continue
                if "robot" in keywords and "robot" not in common:
                    continue
                hit = _hit(title, "https://www.youtube.com/watch?v=" + video_id,
                           "Archived YouTube example, not a current trend: " + title,
                           "youtube_archive", published,
                           len(common) + int(bool(terms(title) & {
                               "technic", "wedo", "mindstorm", "spike", "hub"})))
                if hit:
                    hit.retrieved_at = float(fetched)
                    ranked[video_id] = hit
    except (sqlite3.Error, ValueError, TypeError) as exc:
        return SearchOutcome(query=query, provider="youtube_archive",
                             error=f"Archive unavailable: {type(exc).__name__}")
    hits = sorted(ranked.values(), key=lambda h: (h.score, h.published_at or ""),
                  reverse=True)
    return SearchOutcome(query=query, provider="youtube_archive", hits=hits[:limit])


def for_subject(search, domain):
    """The archived channel titles, only when asked for by name.

    Opt-in (AT_SEARCH_PROVIDER=youtube_archive). On 13 Dec the archive held
    no WeDo or education titles, and its generic robot titles steered a
    Short's strategy toward "transforming mech robots". Without a live key
    the honest default stays: insufficient signal, nothing invented.
    """
    from pathlib import Path
    choice = (_env("AT_SEARCH_PROVIDER", "") or "").strip().lower()
    if search.available() or choice != "youtube_archive":
        return search
    if not any(term in domain.lower() for term in ("lego", "robot")):
        return search
    database = Path(__file__).resolve().parents[3] / "data" / "research" / "research.db"
    if not database.is_file():
        return search
    return ArchiveSearch(database)


class SearchClient:
    """One query in, sanitised results out.

    `transport` is injectable for tests, exactly as LLMClient does it, so the
    whole agent can be exercised with no key and no network.
    """

    def __init__(self, transport: Callable[[str, int], SearchOutcome] | None = None):
        self._transport = transport

    # ---------------------------------------------------- capability

    def available(self) -> bool:
        return self._transport is not None or (
            provider() != "none" and bool(api_key()))

    def describe(self) -> dict:
        if self._transport is not None:
            return {"enabled": True, "provider": "injected-transport",
                    "live": False, "why_disabled": None}
        if not self.available():
            return {"enabled": False, "provider": provider(), "live": False,
                    "why_disabled": (
                        "AT_SEARCH_API_KEY is not set, so no research provider "
                        "is reachable; the agent reports insufficient signal "
                        "rather than inventing trends")}
        return {"enabled": True, "provider": provider(), "live": True,
                "why_disabled": None}

    # -------------------------------------------------------- search

    def search(self, query: str, limit: int | None = None) -> SearchOutcome:
        limit = limit or max_results()
        started = time.time()

        if self._transport is not None:
            out = self._transport(query, limit)
            out.wall_s = round(time.time() - started, 3)
            return out

        if not self.available():
            return SearchOutcome(query=query, provider=provider(),
                                 error="no search provider configured",
                                 wall_s=0.0)

        p = provider()
        try:
            if p == "tavily":
                hits = self._tavily(query, limit)
            elif p == "brave":
                hits = self._brave(query, limit)
            elif p == "youtube":
                hits = self._youtube(query, limit)
            elif p == "claude":
                hits = self._claude(query, limit)
            else:                                    # pragma: no cover
                hits = []
            return SearchOutcome(query=query, hits=hits, provider=p,
                                 wall_s=round(time.time() - started, 3))
        except (urllib.error.URLError, urllib.error.HTTPError, OSError,
                json.JSONDecodeError, TimeoutError, KeyError, ValueError) as exc:
            return SearchOutcome(query=query, provider=p,
                                 error=f"{type(exc).__name__}: {exc}",
                                 wall_s=round(time.time() - started, 3))

    # ------------------------------------------------------ providers

    def _get_json(self, url: str, headers: dict, data: bytes | None = None
                  ) -> dict:
        from .spend_guard import check
        check(url, "web search")
        req = urllib.request.Request(url, data=data, headers=headers,
                                     method="POST" if data else "GET")
        with urllib.request.urlopen(req, timeout=timeout_s()) as r:
            return json.loads(r.read())

    def _tavily(self, query: str, limit: int) -> list[SearchHit]:
        # Two forms of the same credential, deliberately.
        #
        # Tavily's current API reference authenticates with
        # `Authorization: Bearer tvly-...` and shows no key in the body;
        # the body `api_key` field is the older documented form, which
        # this was written against and which some accounts still accept.
        # Nobody here has a key to test with, so sending only one form
        # would be a coin toss settled by a 401 at the worst moment -
        # the first real research run. Both cost nothing and agree.
        body = json.dumps({"api_key": api_key(), "query": query,
                           "max_results": limit,
                           "search_depth": "basic",
                           "include_answer": False}).encode()
        data = self._get_json("https://api.tavily.com/search",
                              {"Content-Type": "application/json",
                               "Authorization": f"Bearer {api_key()}"}, body)
        out = []
        for r in (data.get("results") or [])[:limit]:
            h = _hit(r.get("title"), r.get("url"), r.get("content"),
                     "tavily", r.get("published_date"), r.get("score"))
            if h:
                out.append(h)
        return out

    def _claude(self, query: str, limit: int) -> list[SearchHit]:
        """Claude's server-side web search. Only pages the search actually
        returned are kept: a URL Claude writes that no search result holds
        is dropped, so a snippet can never point at an invented page."""
        body = json.dumps({
            "model": _env("AT_SEARCH_CLAUDE_MODEL") or CLAUDE_SEARCH_MODEL,
            "max_tokens": 4000,
            "output_config": {"effort": "low"},
            "tools": [{"type": "web_search_20260318", "name": "web_search",
                       "max_uses": CLAUDE_SEARCH_USES}],
            "messages": [{"role": "user", "content": (
                f"Search the web for: {query}\n"
                f"Return ONLY a JSON array of up to {limit} of the most "
                "relevant results you found, newest first, each "
                '{"title": "...", "url": "...", "snippet": "<one or two '
                'factual sentences from the page>", "published": '
                '"<YYYY-MM-DD or null>"}. No prose.')}],
        }).encode()
        data = self._get_json(
            (_env("AT_FALLBACK_BASE_URL") or "https://api.anthropic.com").rstrip("/")
            + "/v1/messages",
            {"Content-Type": "application/json", "x-api-key": claude_key() or "",
             "anthropic-version": "2023-06-01",
             "User-Agent": "alpha-titans/1.0"}, body)
        if data.get("stop_reason") == "refusal":
            return []
        seen, text = {}, ""
        for block in data.get("content") or []:
            if block.get("type") == "web_search_tool_result" and \
                    isinstance(block.get("content"), list):
                for r in block["content"]:
                    if r.get("type") == "web_search_result" and r.get("url"):
                        seen[_clean_url(r["url"]) or r["url"]] = r
            elif block.get("type") == "text":
                text += block.get("text") or ""
        rows = []
        start, end = text.find("["), text.rfind("]")
        if start != -1 and end > start:
            try:
                rows = json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                rows = []
        out = []
        for r in rows if isinstance(rows, list) else []:
            if not isinstance(r, dict):
                continue
            url = _clean_url(r.get("url"))
            if not url or url not in seen:
                continue
            h = _hit(r.get("title") or seen[url].get("title"), url,
                     r.get("snippet"), "claude_web_search",
                     r.get("published") or seen[url].get("page_age"))
            if h:
                out.append(h)
            if len(out) >= limit:
                break
        return out

    def _brave(self, query: str, limit: int) -> list[SearchHit]:
        url = ("https://api.search.brave.com/res/v1/web/search?"
               + urllib.parse.urlencode({"q": query, "count": limit}))
        data = self._get_json(url, {"Accept": "application/json",
                                    "X-Subscription-Token": api_key()})
        out = []
        for r in ((data.get("web") or {}).get("results") or [])[:limit]:
            h = _hit(r.get("title"), r.get("url"), r.get("description"),
                     "brave", r.get("age"))
            if h:
                out.append(h)
        return out

    def _youtube(self, query: str, limit: int) -> list[SearchHit]:
        url = ("https://www.googleapis.com/youtube/v3/search?"
               + urllib.parse.urlencode({
                   "part": "snippet", "q": query, "type": "video",
                   "maxResults": limit, "order": "relevance",
                   "key": api_key()}))
        data = self._get_json(url, {"Accept": "application/json"})
        out = []
        for r in (data.get("items") or [])[:limit]:
            sn = r.get("snippet") or {}
            vid = (r.get("id") or {}).get("videoId")
            if not vid:
                continue
            h = _hit(sn.get("title"), f"https://www.youtube.com/watch?v={vid}",
                     sn.get("description"), "youtube", sn.get("publishedAt"))
            if h:
                out.append(h)
        return out


__all__ = ["SearchClient", "SearchHit", "SearchOutcome", "PROVIDERS",
           "provider", "api_key", "max_results"]


class ArchiveSearch(SearchClient):
    def __init__(self, database):
        self.database = database
        super().__init__(lambda query, limit: archive_hits(database, query, limit))

    def describe(self):
        return {"enabled": True, "provider": "youtube_archive", "live": False,
                "snapshot": self.database.stat().st_mtime_ns, "why_disabled": None}
