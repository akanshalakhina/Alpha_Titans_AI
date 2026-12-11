"""The Growth Analyst's report: how the channel's videos are doing, and ideas.

The brief's analyst reads the channel's numbers and tells the team what is
working. The numbers already sit in the manager's BigQuery project
(`myukti.d_content_analytics.youtube_video_daily`, refreshed daily), so no
YouTube API key is needed. This runs ONE small aggregate query and writes
`channel_report.md` / `channel_report.json`.

WHAT IT CLAIMS, AND WHAT IT DOES NOT
-----------------------------------
Every number is computed from the table. The ideas are rules over those
numbers (which videos lead, which title words the leaders share, which
publish day did best, how long people watch), each with its sample size.
The channel has a handful of videos, so every idea is marked as a lead to
test, not a finding: one good video can carry a "best weekday" alone.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
from collections import Counter
from pathlib import Path

PROJECT = os.environ.get("AT_BQ_PROJECT", "myukti")
LOCATION = os.environ.get("AT_BQ_LOCATION", "asia-south1")
TABLE = os.environ.get("AT_BQ_TABLE",
                       "myukti.d_content_analytics.youtube_video_daily")
# the table also holds another channel's videos; keep ours by title
OURS = re.compile(os.environ.get("AT_BQ_TITLE_MATCH", r"lego|alpha\s*titans"), re.I)
MIN_VIEWS_FOR_RATE = 100  # a rate on fewer views is noise
MIN_SAMPLE = 30           # below this, every idea is a lead, not a finding
PLAYBOOK_SHORT_S = 27.0   # the research playbook's Short length

# BigQuery does not allow a window inside an aggregate, so the 7-day sum
# is taken over a pre-computed publish date instead.
SQL = """
WITH d AS (
  SELECT *, DATE(MIN(published_at) OVER (PARTITION BY video_id)) AS pub
  FROM `{table}`)
SELECT video_id, ANY_VALUE(title) AS title, MIN(pub) AS pub,
       SUM(views) AS views, SUM(likes) AS likes, SUM(comments) AS comments,
       SUM(shares) AS shares, SUM(watch_time_minutes) AS watch_minutes,
       SUM(subscribers_gained) AS subs,
       SAFE_DIVIDE(SUM(avg_view_duration_seconds * views), SUM(views)) AS avg_view_s,
       SUM(IF(metric_date < DATE_ADD(pub, INTERVAL 7 DAY), views, 0)) AS views_7d,
       MAX(metric_date) AS last_day
FROM d GROUP BY video_id
"""

STOP = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with",
        "is", "it", "this", "that", "my", "our", "your", "how", "at", "by",
        "shorts", "lego", "alpha", "titans", "from", "we", "i", "you", "be", "as"}


def fetch(http=None) -> list[dict]:
    from datalayers import bigquery as bq
    kw = {"http": http} if http else {}
    rows, _info = bq.query(SQL.format(table=TABLE), PROJECT, LOCATION,
                           bq.token(**kw), **kw)
    return rows


def _num(v) -> float:
    try:
        return float(v or 0)
    except (TypeError, ValueError):
        return 0.0


def _words(title: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z0-9']+", (title or "").lower())
            if w not in STOP and len(w) > 2}


def analyse(rows: list[dict], today: dt.date | None = None) -> dict:
    today = today or dt.date.today()
    vids = []
    others = sum(1 for r in rows if not OURS.search(r.get("title") or ""))
    rows = [r for r in rows if OURS.search(r.get("title") or "")]
    for r in rows:
        pub = dt.date.fromisoformat(str(r.get("pub"))[:10]) if r.get("pub") else None
        days = max(1, (today - pub).days) if pub else 1
        views = _num(r.get("views"))
        eng = _num(r.get("likes")) + _num(r.get("comments")) + _num(r.get("shares"))
        vids.append({
            "video_id": r.get("video_id"), "title": r.get("title") or "",
            "published": pub.isoformat() if pub else None,
            "weekday": pub.strftime("%A") if pub else None,
            "views": int(views), "views_7d": int(_num(r.get("views_7d"))),
            "views_per_day": round(views / days, 1),
            "engagement": round(eng / views, 4) if views else 0.0,
            "avg_view_s": round(_num(r.get("avg_view_s")), 1),
            "subs": int(_num(r.get("subs"))),
            "watch_minutes": round(_num(r.get("watch_minutes")), 1),
        })
    vids.sort(key=lambda v: v["views_7d"], reverse=True)
    n = len(vids)
    tot = {k: sum(v[k] for v in vids) for k in ("views", "subs", "watch_minutes")}
    ideas = []
    if n:
        half = max(1, n // 2)
        top, rest = vids[:half], vids[half:]
        tw = Counter(w for v in top for w in _words(v["title"]))
        rw = Counter(w for v in rest for w in _words(v["title"]))
        lead_words = [w for w, c in tw.most_common() if c >= 2 and c > rw.get(w, 0)][:5]
        if lead_words:
            ideas.append({
                "idea": "Use these words in titles; the better half of videos "
                        "share them more than the rest: " + ", ".join(lead_words),
                "roles": ["title", "content_strategy"],
                "evidence": f"title words of the top {len(top)} vs the other "
                            f"{len(rest)} by first-week views"})
        by_day: dict[str, list[int]] = {}
        for v in vids:
            if v["weekday"]:
                by_day.setdefault(v["weekday"], []).append(v["views_7d"])
        if 0 < len(by_day) < 3:
            ideas.append({
                "roles": ["distribution"],
                "idea": "Spread uploads over more weekdays; there is not "
                        "enough spread yet to say which day works",
                "evidence": f"every video went out on "
                            f"{' or '.join(sorted(by_day))}"})
        elif len(by_day) >= 3:
            best = max(by_day, key=lambda d: sum(by_day[d]) / len(by_day[d]))
            avg = sum(by_day[best]) / len(by_day[best])
            ideas.append({
                "idea": f"Try publishing on {best}", "roles": ["distribution"],
                "evidence": f"{len(by_day[best])} video(s) published on "
                            f"{best} averaged {avg:.0f} first-week views; "
                            f"{len(by_day)} weekdays compared"})
        watched = [v["avg_view_s"] for v in vids if v["views"]]
        if watched:
            mean_w = sum(watched) / len(watched)
            ideas.append({
                "idea": ("Viewers leave early: put the finished build or the "
                         "most satisfying moment in the first 2 seconds")
                        if mean_w < PLAYBOOK_SHORT_S / 2 else
                        "Viewers watch most of a Short: keep Shorts near "
                        f"{PLAYBOOK_SHORT_S:.0f}s",
                "roles": ["story", "content_strategy"],
                "evidence": f"average view {mean_w:.1f}s across {len(watched)} "
                            f"video(s); the research playbook's Shorts run "
                            f"about {PLAYBOOK_SHORT_S:.0f}s"})
        eng = sorted((v for v in vids if v["views"] >= MIN_VIEWS_FOR_RATE),
                     key=lambda v: v["engagement"], reverse=True)
        if eng and eng[0]["engagement"] > 0:
            ideas.append({
                "idea": f"Make more like \"{eng[0]['title']}\": it gets the "
                        "most likes/comments/shares per view",
                "roles": ["content_strategy", "story"],
                "evidence": f"{eng[0]['engagement'] * 100:.1f}% engagement on "
                            f"{eng[0]['views']} views"})
        if tot["subs"] == 0:
            ideas.append({
                "idea": "Add a spoken or on-screen subscribe ask at the end "
                        "(the branded end card now does this)",
                "roles": ["story"],
                "evidence": "no video has gained a subscriber yet"})
    caution = (f"Only {n} video(s): every idea is a lead to test, not a "
               f"finding (at least {MIN_SAMPLE} are needed for that)."
               if n < MIN_SAMPLE else "")
    return {"generated": today.isoformat(), "source": TABLE, "videos": vids,
            "count": n, "other_channel_videos_left_out": others, "totals": tot, "ideas": ideas, "caution": caution,
            "last_day": max((str(r.get("last_day")) for r in rows
                             if r.get("last_day")), default=None)}


def to_markdown(rep: dict) -> str:
    L = ["# Channel performance report", "",
         f"Source: `{rep['source']}` (data up to {rep['last_day']}), "
         f"generated {rep['generated']}.", ""]
    t = rep["totals"]
    L += [f"**{rep['count']} videos, {t['views']} views, "
          f"{t['watch_minutes']:.0f} watch minutes, {t['subs']} subscribers "
          "gained.**", ""]
    if rep.get("other_channel_videos_left_out"):
        L += [f"{rep['other_channel_videos_left_out']} video(s) in the table "
              "are not Alpha Titans (no LEGO / Alpha Titans in the title) and "
              "are left out.", ""]
    if rep["caution"]:
        L += [f"> {rep['caution']}", ""]
    L += ["## Growth ideas", ""]
    for i, d in enumerate(rep["ideas"], 1):
        L += [f"{i}. **{d['idea']}**  ", f"   _{d['evidence']}_"]
    L += ["", "## Videos, best first week first", "",
          "| Published | Title | 7-day views | Views/day | Avg view (s) | Engagement |",
          "|---|---|---|---|---|---|"]
    for v in rep["videos"]:
        title = v["title"].replace("|", "/")[:70]
        L.append(f"| {v['published']} | {title} | {v['views_7d']} | "
                 f"{v['views_per_day']} | {v['avg_view_s']} | "
                 f"{v['engagement'] * 100:.1f}% |")
    return "\n".join(L) + "\n"


def write_report(out_dir, rows: list[dict] | None = None,
                 insights=None) -> Path:
    """`insights`: None = the agents' default file, a path, or False = none."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rep = analyse(rows if rows is not None else fetch())
    (out / "channel_report.json").write_text(json.dumps(rep, indent=2),
                                             encoding="utf-8")
    (out / "channel_report.md").write_text(to_markdown(rep), encoding="utf-8")
    if insights is not False:              # the feedback loop into the agents
        from .playbook import INSIGHTS_PATH
        dest = Path(insights) if insights else INSIGHTS_PATH
        dest.write_text(json.dumps(
            {"count": rep["count"], "last_day": rep["last_day"],
             "generated": rep["generated"], "ideas": rep["ideas"]}, indent=2),
            encoding="utf-8")
    return out / "channel_report.md"
