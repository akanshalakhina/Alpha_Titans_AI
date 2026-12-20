"""The Distribution Manager: where each video goes, when, and who approves it.

The brief's last role takes the finished package and plans its release:
the right file and caption for each platform, a posting calendar, and an
approval step so nothing goes out that a person has not signed off. The
team publishes by hand for now (YouTube upload is not automated), so this
writes the PLAN, `posting_plan.md` / `posting_plan.json`, beside the
package, and `python -m agents.runner approve` ticks items off.

WHAT GOES WHERE
---------------
* the long video  -> YouTube (main channel video)
* each Short      -> YouTube Shorts and Instagram Reels (same vertical
                     file; Reels allow up to 90s, ours are ~25s)

The branded copy is posted when there is one; the plain render otherwise.
Captions come from the growth pack, so they carry only what the agents saw
in the footage. Instagram gets #Reels in place of #Shorts.

WHEN
----
The long video goes out first (day 1, evening), then one Short a day, so
the channel has something new daily and each Short can point back to the
long video. The times are a default, NOT a measurement: the channel data
we can read is daily, not hourly, so the best hour is unknown. The plan
says so.

APPROVAL
--------
Completed packages require an eligible cut and a human sign-off on the
exact export. A replacement cannot inherit the previous approval. A private
review copy is not eligible, even with --force. The manual escalation flow
is retained only for standalone legacy plans.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from .tools import brand_safe

PLAN_JSON = "posting_plan.json"
PLAN_MD = "posting_plan.md"
LONG_TIME = "18:00"
SHORT_TIME = "19:00"
TZ = "IST"
TIME_NOTE = ("posting times are a default, not measured: the channel data "
             "available is per day, not per hour")
IG_HASHTAGS_MAX = 5
# the brief's deliverables: YouTube master + Shorts, Instagram Reels, TikTok
# and Facebook. The same rendered file serves each (16:9 long, 9:16 short);
# what differs per platform is the caption style.
CAPTION_STYLE = {"youtube": "youtube", "youtube_shorts": "youtube",
                 "instagram_reels": "instagram", "tiktok": "tiktok",
                 "facebook": "facebook", "facebook_reels": "facebook"}


def _growth(item: dict) -> dict:
    p = item.get("growth")
    try:
        return json.loads(Path(p).read_text(encoding="utf-8")) if p else {}
    except Exception:                                       # noqa: BLE001
        return {}


def _caption(pack: dict, platform: str) -> str:
    desc = (pack.get("description") or "").strip()
    tags = list(pack.get("hashtags") or [])
    if platform in ("instagram", "tiktok", "facebook"):
        swap = {"instagram": "#Reels", "facebook": "#Reels", "tiktok": None}
        tags = [swap[platform] if t == "#Shorts" else t for t in tags]
        tags = [t for t in tags if t][:IG_HASHTAGS_MAX]
        # the description without its hashtag line: Instagram gets its own
        body = "\n".join(ln for ln in desc.splitlines()
                         if ln.strip() and not ln.strip().startswith("#"))
        return "\n\n".join(x for x in (body or pack.get("title") or "",
                                        " ".join(tags)) if x)
    return desc


def media_digest(path) -> str:
    """Identify the actual bytes, not a reusable filename or modification time."""
    import hashlib
    source = Path(path)
    if not source.is_file() or not source.stat().st_size:
        raise ValueError(f"Missing or empty output: {source.name}")
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_plan(record: dict, *, start: dt.date | None = None) -> dict:
    items = [i for i in record.get("items") or [] if i.get("video")]
    start = start or (dt.date.today() + dt.timedelta(days=1))
    longs = [i for i in items if i["kind"] == "long"]
    shorts = [i for i in items if i["kind"] == "short"]
    entries = []
    day = 0
    for it in longs:
        d = start + dt.timedelta(days=day)
        entries.append(_entry(it, "youtube", d, LONG_TIME))
        entries.append(_entry(it, "facebook", d, LONG_TIME))
        day += 1
    for it in shorts:
        d = start + dt.timedelta(days=day if longs else day)
        entries.append(_entry(it, "youtube_shorts", d, SHORT_TIME))
        entries.append(_entry(it, "instagram_reels", d, SHORT_TIME))
        entries.append(_entry(it, "tiktok", d, SHORT_TIME))
        entries.append(_entry(it, "facebook_reels", d, SHORT_TIME))
        day += 1
    series = _series(longs, shorts)
    if series:
        for e in entries:
            part = series["parts"].get(e["item"])
            if part and e["kind"] == "short":
                e["caption"] = (f"{series['name']}, part {part} of "
                                f"{len(shorts)}. Full build on the channel."
                                f"\n\n{e['caption']}")
    return brand_safe.scrub_obj(
        {"package_id": record.get("package_id"), "run_id": record.get("run_id"),
         "time_note": TIME_NOTE,
         "timezone": TZ, "entries": entries, "series": series,
         "next_series": _next_series()})


def _series(longs: list[dict], shorts: list[dict]) -> dict | None:
    """The day's Shorts are stages of ONE build, so they run as a mini
    series (part 1, 2, 3 in build order) that points at the long video."""
    if len(shorts) < 2:
        return None
    name = ""
    for it in longs + shorts:
        name = (_growth(it).get("title") or "").split(":")[0].strip()
        if name:
            break
    name = name or "Today's build"
    return {"name": name,
            "parts": {it["job_id"]: k for k, it in enumerate(shorts, 1)}}


def _next_series() -> list[str]:
    """Series ideas from what the channel's own numbers favour."""
    try:
        from .playbook import INSIGHTS_PATH
        d = json.loads(Path(INSIGHTS_PATH).read_text(encoding="utf-8"))
    except Exception:                                       # noqa: BLE001
        return []
    out = []
    for i in d.get("ideas") or []:
        t = i.get("idea") or ""
        if "share them more than the rest:" in t:
            words = [w.strip() for w in t.split(":")[-1].split(",") if w.strip()]
            if words:
                out.append(f"A series on {' '.join(words[:2])} builds "
                           f"(the channel's best first weeks share these "
                           f"words; {i.get('evidence', '')})")
        if t.startswith("Make more like"):
            out.append(t.replace("Make more like", "A series in the style of")
                       .split(":")[0])
    return out[:3]


# A creatively held cut is a private review copy. No approval reaches it:
# not an inherited one, not a new one, not one forced by hand.
HELD = "creative hold - not for posting"
REVIEW_ONLY = "review only - not for posting"


def is_held(it: dict) -> bool:
    if it.get("verdict") == "HOLD":
        return True
    reviews = it.get("creative_reviews") or []
    last = reviews[-1] if reviews else None
    return isinstance(last, dict) and last.get("decision") == "HOLD"


def _entry(it: dict, platform: str, day: dt.date, at: str) -> dict:
    pack = _growth(it)
    escalated = it.get("status") != "done" or it.get("verdict") not in (None, "PASS")
    if is_held(it):
        status, release = HELD, "REVIEW_ONLY"
    elif it.get("release_status") is not None and (
            it["release_status"] != "AWAITING_APPROVAL" or escalated):
        status, release = REVIEW_ONLY, "REVIEW_ONLY"
    elif escalated:
        status, release = "needs review", "NEEDS_REVIEW"
    else:
        status, release = "awaiting approval", "AWAITING_APPROVAL"
    return {
        "item": it["job_id"], "kind": it["kind"], "platform": platform,
        "date": day.isoformat(), "time": at,
        "file": it.get("branded") or it.get("video"),
        "file_sha256": it.get("branded_sha256" if it.get("branded") else "video_sha256"),
        # the YouTube thumbnail, or the cover image of a Short / Reel
        "thumbnail": it.get("thumbnail"),
        "title": pack.get("title") or "",
        "caption": _caption(pack, CAPTION_STYLE.get(platform, "youtube")),
        "tags": (pack.get("tags") or []) if platform == "youtube" else [],
        "critic": f"{it.get('verdict')} {it.get('score')}",
        "status": status, "release_status": release,
        "approved_by": None,
    }


def to_markdown(plan: dict) -> str:
    L = [f"# Posting plan: {plan['package_id']}", "",
         f"Times in {plan['timezone']}. Note: {plan['time_note']}.", "",
         "| Date | Time | Platform | Video | Critic | Status |",
         "|---|---|---|---|---|---|"]
    for e in plan["entries"]:
        L.append(f"| {e['date']} | {e['time']} | {e['platform']} | "
                 f"{e['item']} | {e['critic']} | {e['status']} |")
    L.append("")
    for e in plan["entries"]:
        L += [f"## {e['date']} {e['time']} - {e['platform']} - {e['item']}", "",
              f"- File: `{Path(e['file']).name if e['file'] else '-'}`"]
        if e["title"]:
            L.append(f"- Title: {e['title']}")
        if e["tags"]:
            L.append(f"- Tags: {', '.join(e['tags'])}")
        L += ["", "Caption:", "", "```", e["caption"] or "(none)", "```", ""]
    if plan.get("series"):
        L += [f"**Mini-series:** {plan['series']['name']}, "
              f"{len(plan['series']['parts'])} parts (the day's Shorts, in "
              "build order), each pointing to the long video.", ""]
    if plan.get("next_series"):
        L += ["**Series ideas for the next days:**", ""]
        L += [f"- {x}" for x in plan["next_series"]] + [""]
    L += ["To approve an item after watching it:", "",
          "```", f"python -m agents.runner approve --package {plan['package_id']} "
          "--item <item> --by <name>", "```", ""]
    return "\n".join(L)


def write_plan(record: dict, pkg_dir, *, start: dt.date | None = None) -> Path:
    pkg = Path(pkg_dir)
    old = {}
    if (pkg / PLAN_JSON).exists():           # keep approvals already given
        try:
            previous = json.loads((pkg / PLAN_JSON).read_text(encoding="utf-8"))
            if previous.get("package_id") == record.get("package_id"):
                for e in previous["entries"]:
                    old[(e["item"], e["platform"])] = e
        except Exception:                                   # noqa: BLE001
            old = {}
    plan = build_plan(record, start=start)
    digests = {}
    for e in plan["entries"]:
        path = e["file"]
        prev = old.get((e["item"], e["platform"]))
        # Seal legacy plans, and check on-disk bytes before carrying a human
        # decision forward. An old manifest alone cannot vouch for a file.
        if not e["file_sha256"] or (prev and prev.get("status") == "approved"):
            if path not in digests:
                try:
                    digests[path] = media_digest(path)
                except (OSError, ValueError):
                    digests[path] = None
            actual = digests[path]
            if not actual or e["file_sha256"] not in (None, actual):
                if e["status"] != HELD:
                    e["status"] = REVIEW_ONLY
                e["release_status"] = "REVIEW_ONLY"
                e["file_sha256"] = None
                continue
            e["file_sha256"] = actual
        if (prev and prev.get("status") == "approved" and prev.get("approved_by")
                and e["status"] == "awaiting approval" and e["file_sha256"]
                and prev.get("file_sha256") == e["file_sha256"]):
            e["status"], e["approved_by"] = "approved", prev["approved_by"]
            e["release_status"] = "APPROVED"
    from .package import _save_json
    _save_json(pkg / PLAN_JSON, plan)
    (pkg / PLAN_MD).write_text(to_markdown(plan), encoding="utf-8")
    return pkg / PLAN_MD


def approve(pkg_dir, item: str, by: str, *, force: bool = False) -> list[dict]:
    """Mark every platform entry of `item` approved. Returns them."""
    from .package import _exclusive
    pkg = Path(pkg_dir)
    with _exclusive(pkg / ".package.lock"):
        return _approve_current(pkg, item, by.strip(), force)


def _approve_current(pkg: Path, item: str, by: str, force: bool) -> list[dict]:
    from .package import PACKAGE_FILE
    if not by:
        raise ValueError("Approval requires a reviewer name")
    plan = json.loads((pkg / PLAN_JSON).read_text(encoding="utf-8"))
    manifest = pkg / PACKAGE_FILE
    hit = [e for e in plan["entries"] if e["item"] == item]
    if not hit:
        raise KeyError(f"no item {item!r} in the plan")
    if any(e["status"] == HELD for e in hit):
        # --force does not reach a creative hold: fix the cut and rebuild.
        raise PermissionError(
            f"{item} was held by creative review; it cannot be approved, "
            f"even with --force")
    if any(e["status"] == REVIEW_ONLY or e.get("release_status") == "REVIEW_ONLY"
           for e in hit):
        raise PermissionError("Review-only drafts cannot be approved for posting")
    if manifest.exists() or plan.get("run_id"):
        current = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
        if (not plan.get("run_id") or current.get("run_id") != plan["run_id"] or
                current.get("run_state") != "complete" or not current.get("finished") or
                not current.get("posting_plan") or
                current.get("package_id") != plan.get("package_id")):
            raise PermissionError("Posting plan does not belong to the current completed run")
        rows = [row for row in current.get("items", []) if row.get("job_id") == item]
        if (len(rows) != 1 or rows[0].get("release_status") != "AWAITING_APPROVAL" or
                rows[0].get("status") != "done" or rows[0].get("verdict") != "PASS" or
                is_held(rows[0])):
            raise PermissionError("The current package has no eligible export for this item")
        row = rows[0]
        key = "branded" if row.get("branded") else "video"
        if any(e["file"] != row.get(key) or e.get("file_sha256") != row.get(key + "_sha256")
               for e in hit):
            raise PermissionError("Posting plan does not match the reviewed export")
    checked = {}
    for e in hit:
        path = e["file"]
        if not path or not e.get("file_sha256"):
            raise PermissionError("Missing verified media. Rebuild the posting plan.")
        if path not in checked:
            checked[path] = media_digest(path)
        if checked[path] != e["file_sha256"]:
            raise PermissionError("The video changed. Review the replacement before approval.")
        if e["status"] == "needs review" and not force:
            raise PermissionError(
                f"{item} was escalated by the Critic; watch it, then use --force")
        e["status"], e["approved_by"] = "approved", by
        e["release_status"] = "APPROVED"
    from .package import _save_json
    _save_json(pkg / PLAN_JSON, plan)
    (pkg / PLAN_MD).write_text(to_markdown(plan), encoding="utf-8")
    return hit
