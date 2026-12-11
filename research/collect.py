"""Analyst 1, Channel Researcher: what YouTube publicly shows, stored raw.

THREE READS, NO KEY
-------------------
  about    the channel's About page: subscribers, total views, video count,
           country. Exact totals, as YouTube prints them.
  listing  yt-dlp --flat-playlist over the Videos and Shorts tabs: every
           video's id, title and view count (YouTube rounds these, e.g.
           718K), and the duration for long videos. Newest first, so the
           position in the list is the upload order.
  video    yt-dlp --dump-json on one video: exact views, likes, comments,
           upload date, tags, description, chapters, thumbnail. Slow (a few
           seconds each), so only for a chosen few per format: the newest
           and the most viewed.

Metric rows say which read they came from (`source`), because a rounded
listing figure and an exact one are not the same kind of number.

The full JSON of every video read is kept, gzipped, next to the database:
that is the raw record; the table rows are an index into it.

NEVER INVENTED
--------------
A number YouTube did not give us is stored as NULL. A tab a channel does
not have (Brick Builder has no Shorts) is an empty tab, not an error. A
blocked or failed read is recorded in raw_fetch_runs with its error, and
the checks say so.
"""

from __future__ import annotations

import gzip
import json
import re
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

from .checks import check

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")
TABS = (("videos", 0), ("shorts", 1))


# ---------------------------------------------------------------- fetching

class YtDlpFetcher:
    """The real reads. yt-dlp is run as a separate program, never imported,
    so the research package itself needs nothing beyond the standard
    library."""

    def __init__(self, timeout: int = 120):
        self.timeout = timeout

    def tool_version(self) -> str:
        try:
            return self._ytdlp(["--version"]).strip()
        except Exception:                                  # noqa: BLE001
            return "unavailable"

    def _ytdlp(self, args: list[str]) -> str:
        # "--" ends the options: a URL can never be read as a yt-dlp flag.
        cmd = [sys.executable, "-m", "yt_dlp", "--no-update",
               "--ignore-config", *args]
        out = subprocess.run(cmd, capture_output=True, text=True,
                             encoding="utf-8", errors="replace",
                             timeout=self.timeout)
        if out.returncode != 0:
            raise RuntimeError((out.stderr or "yt-dlp failed").strip()[-400:])
        return out.stdout

    def about(self, handle: str) -> str:
        req = urllib.request.Request(
            f"https://www.youtube.com/{handle}/about",
            headers={"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9",
                     "Cookie": "CONSENT=YES+1"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read().decode("utf-8", "ignore")

    def listing(self, handle: str, tab: str, limit: int) -> dict:
        try:
            return json.loads(self._ytdlp(
                ["--flat-playlist", "--dump-single-json", "--playlist-end",
                 str(limit), "--", f"https://www.youtube.com/{handle}/{tab}"]))
        except RuntimeError as e:
            if "does not have a" in str(e) and tab in str(e).lower():
                return {"entries": []}                # no such tab
            raise

    def video(self, video_id: str) -> dict:
        return json.loads(self._ytdlp(
            ["--dump-json", "--skip-download", "--",
             f"https://www.youtube.com/watch?v={video_id}"]))


# ----------------------------------------------------------------- parsing

def _first(pattern: str, html: str) -> str | None:
    m = re.search(pattern, html)
    return m.group(1) if m else None


def _int(text: str | None) -> int | None:
    if not text:
        return None
    digits = re.sub(r"[^\d]", "", text)
    return int(digits) if digits else None


def parse_about(html: str) -> dict:
    """The About page's own figures. Subscribers are only ever shown
    rounded ("2.34M"), so they are kept as text here; the exact-ish number
    comes from a video read."""
    return {
        "subscribers_text": _first(r'"subscriberCountText":"([^"]+)"', html),
        "total_views": _int(_first(r'"viewCountText":"([^"]+)"', html)),
        "video_count": _int(_first(r'"videoCountText":"([^"]+)"', html)),
        "country": _first(r'"country":"([^"]+)"', html),
        "description": _first(r'"description":"((?:[^"\\]|\\.)*)"', html),
    }


def _date(upload_date: str | None) -> str | None:
    if upload_date and re.fullmatch(r"\d{8}", upload_date):
        return f"{upload_date[:4]}-{upload_date[4:6]}-{upload_date[6:]}"
    return None


# ----------------------------------------------------------------- storing

def _start_run(fetcher, target: str) -> dict:
    """A fetch run's row is written once, when it ends (raw is append-only).
    Rows written during the run point at it; the database checks that
    link at commit."""
    return {"run_id": time.strftime("%Y%m%dT%H%M%S") + "-"
            + uuid.uuid4().hex[:6], "started": time.time(), "target": target,
            "version": getattr(fetcher, "tool_version", lambda: "unknown")()}


def _end_run(db, run: dict, ok: bool, error: str | None) -> None:
    db.execute("INSERT INTO raw_fetch_runs VALUES (?,?,?,?,?,?,?,?)",
               (run["run_id"], run["started"], time.time(), "yt-dlp",
                run["version"], run["target"], int(ok), error))
    db.commit()


def _save_json(raw_dir: Path | None, video_id: str, info: dict) -> str | None:
    if raw_dir is None:
        return None
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{video_id}.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(info, f)
    return str(path)


def store_video(db, run_id: str, info: dict, *, raw_dir: Path | None,
                tab: str | None = None) -> None:
    """One full video read: a raw_videos row, an exact metrics row, and the
    thumbnail's address (the image itself is fetched by analyst 6)."""
    now = time.time()
    vid = info["id"]
    is_short = 1 if (info.get("media_type") == "short" or tab == "shorts"
                     or "/shorts/" in (info.get("webpage_url") or "")) else 0
    db.execute(
        "INSERT INTO raw_videos (run_id, video_id, channel_id, title, "
        "description, tags_json, duration_s, is_short, published_at, "
        "chapters_json, info_json_path, fetched_at, tab, list_position) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,NULL)",
        (run_id, vid, info.get("channel_id"), info.get("title"),
         info.get("description"), json.dumps(info.get("tags") or []),
         info.get("duration"), is_short, _date(info.get("upload_date")),
         json.dumps(info.get("chapters")) if info.get("chapters") else None,
         _save_json(raw_dir, vid, info), now, tab))
    db.execute("INSERT INTO raw_video_metrics (run_id, video_id, views, "
               "likes, comments, fetched_at, source) VALUES "
               "(?,?,?,?,?,?,'video')",
               (run_id, vid, info.get("view_count"), info.get("like_count"),
                info.get("comment_count"), now))
    if info.get("thumbnail"):
        db.execute("INSERT INTO raw_thumbnails (run_id, video_id, url, "
                   "fetched_at) VALUES (?,?,?,?)",
                   (run_id, vid, info["thumbnail"], now))


def _pick_details(entries: list[dict], newest: int, top: int) -> list[str]:
    by_views = sorted((e for e in entries if e.get("view_count") is not None),
                      key=lambda e: -e["view_count"])
    picked: list[str] = []
    for e in entries[:newest] + by_views[:top]:
        if e["id"] not in picked:
            picked.append(e["id"])
    return picked


def collect_channel(db, fetcher, handle: str, *, list_limit: int = 300,
                    newest: int = 5, top: int = 10,
                    raw_dir: Path | None = None, emit=print) -> list[dict]:
    """Everything public about one channel, as one fetch run."""
    run = _start_run(fetcher, handle)
    run_id = run["run_id"]
    now = time.time()
    problems: list[str] = []
    channel_id = None
    counts = {"videos": 0, "shorts": 0, "details": 0}
    exact_subs = None
    try:
        tabs = {}
        for tab, _ in TABS:
            tabs[tab] = fetcher.listing(handle, tab, list_limit)
            channel_id = channel_id or tabs[tab].get("channel_id")
        if not channel_id:
            raise RuntimeError("no channel id in the listing")

        # Details first: a video read is where exact subscribers come from.
        details: list[dict] = []
        for tab, _ in TABS:
            for vid in _pick_details(tabs[tab].get("entries") or [],
                                     newest, top):
                try:
                    details.append((tab, fetcher.video(vid)))
                except Exception as e:                      # noqa: BLE001
                    problems.append(f"video {vid}: {str(e)[:120]}")
        for _, info in details:
            exact_subs = exact_subs or info.get("channel_follower_count")

        try:
            about = parse_about(fetcher.about(handle))
        except Exception as e:                              # noqa: BLE001
            about = {}
            problems.append(f"about page: {str(e)[:120]}")
        db.execute(
            "INSERT INTO raw_channels VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, channel_id, handle,
             (tabs["videos"].get("channel") or tabs["shorts"].get("channel")),
             about.get("country"), about.get("subscribers_text"), exact_subs,
             about.get("total_views"), about.get("video_count"),
             about.get("description"), now))

        for tab, short in TABS:
            for pos, e in enumerate(tabs[tab].get("entries") or []):
                if not e.get("id"):
                    continue
                db.execute(
                    "INSERT INTO raw_videos (run_id, video_id, channel_id, "
                    "title, duration_s, is_short, fetched_at, tab, "
                    "list_position) VALUES (?,?,?,?,?,?,?,?,?)",
                    (run_id, e["id"], channel_id, e.get("title"),
                     e.get("duration"), short, now, tab, pos))
                db.execute(
                    "INSERT INTO raw_video_metrics (run_id, video_id, views, "
                    "likes, comments, fetched_at, source) VALUES "
                    "(?,?,?,NULL,NULL,?,'listing')",
                    (run_id, e["id"], e.get("view_count"), now))
                counts[tab] += 1
        for tab, info in details:
            store_video(db, run_id, info, raw_dir=raw_dir, tab=tab)
            counts["details"] += 1
        _end_run(db, run, not problems, "; ".join(problems) or None)
    except Exception as e:                                  # noqa: BLE001
        db.rollback()
        _end_run(db, run, False, str(e)[:400])
        emit(f"   {handle}: FAILED - {str(e)[:200]}")
        return [check(f"{handle} fetched", False, str(e)[:200])]

    emit(f"   {handle}: {counts['videos']} videos, {counts['shorts']} "
         f"Shorts, {counts['details']} read in full"
         + (f", {len(problems)} problem(s)" if problems else ""))
    return [check(f"{handle} fetched", True,
                  f"{counts['videos']} videos, {counts['shorts']} Shorts, "
                  f"{counts['details']} in full"
                  + (f"; {len(problems)} problem(s): {problems[0]}"
                     if problems else ""))]


def collect_all(db, fetcher, handles, *, reference_videos=(), raw_dir=None,
                emit=print, **kw) -> list[dict]:
    """Analyst 1 over every configured channel. One channel failing does
    not stop the others; none succeeding fails the step."""
    out = []
    for h in handles:
        out += collect_channel(db, fetcher, h, raw_dir=raw_dir, emit=emit,
                               **kw)
    if reference_videos:
        run = _start_run(fetcher, "reference videos")
        errs = []
        for vid in reference_videos:
            try:
                store_video(db, run["run_id"], fetcher.video(vid),
                            raw_dir=raw_dir)
            except Exception as e:                          # noqa: BLE001
                errs.append(f"{vid}: {str(e)[:120]}")
        _end_run(db, run, not errs, "; ".join(errs) or None)
        out.append(check("reference videos", not errs,
                         f"{len(reference_videos) - len(errs)} of "
                         f"{len(reference_videos)} read"))
    ok = sum(1 for c in out if c["ok"] and c["name"].endswith("fetched"))
    return [check("channels_collected", ok > 0,
                  f"{ok} of {len(handles)} channel(s) collected"), *out]


__all__ = ["YtDlpFetcher", "collect_all", "collect_channel", "parse_about",
           "store_video"]
