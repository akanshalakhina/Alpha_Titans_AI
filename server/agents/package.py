"""Formats - one shooting day becomes a content package, not one video.

    python -m agents.runner package --src <clips> --job-id <id> --shorts 3

WHAT A PACKAGE IS
-----------------
    <id>-long   one horizontal video from ALL the footage
    <id>-s1..sN N vertical Shorts, each from a DIFFERENT part of the day

and, for each of them, the delivered video, a branded copy (intro/end
card, see `branding.py`) and a growth pack (description, hashtags, tags,
see `growth.py`). `outputs/<id>/package.json` lists what was made.

WHY THE SHORTS ARE CUT FROM SLICES OF THE DAY
---------------------------------------------
Run the pipeline three times on the same footage and it picks the same best
moment three times: Clip Analysis, Vision and the Director are deterministic
about "the strongest 27 seconds". So the day's footage, laid end to end in
file-name order, is divided into N equal windows and each Short is made
from one window only. Three Shorts then show three different stages of the
build - early, middle, finished - which is also how a build channel posts.

The slices are cut with a stream copy (no re-encode, seconds per clip), so
a slice starts on the nearest keyframe at or before its mark. A window
shorter than `MIN_WINDOW_S` is not worth a Short; with too little footage
the package makes fewer Shorts and says so.

EVERYTHING ELSE IS THE EXISTING PIPELINE
----------------------------------------
Each item is an ordinary job: `make_job` + `run_job`, the same 19 agents,
the same Critic, the same checkpoints, its own job id. Items run one after
another, never at once, because the model provider rate-limits a second
concurrent production into silent fallbacks. One item failing does not
stop the others; the package records which failed and why.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

VIDEO_EXT = (".mov", ".mp4", ".m4v", ".avi", ".mkv")
MIN_WINDOW_S = 20.0
DEFAULT_SHORTS = 3
PACKAGE_FILE = "package.json"


@dataclass
class Piece:
    clip: str
    start: float
    end: float


@dataclass
class Item:
    kind: str                       # "long" | "short"
    job_id: str
    status: str = "pending"         # pending | done | failed | skipped
    verdict: str | None = None
    score: float | None = None
    video: str | None = None
    branded: str | None = None
    thumbnail: str | None = None
    growth: str | None = None
    report: str | None = None
    brief: str | None = None
    sheet: str | None = None
    window: list[float] | None = None
    pieces: list[dict] = field(default_factory=list)
    minutes: float | None = None
    error: str | None = None
    creative_reviews: list[dict] = field(default_factory=list)


# The brief asks for a 3-5 minute YouTube video. A long video is about 40%
# of the day's footage, between one and five minutes: 7.8 minutes of
# footage gives about 3 minutes. Less footage gives a shorter video rather
# than one padded with repeats. AT_LONG_TARGET overrides it.
LONG_MIN_S, LONG_MAX_S, LONG_SHARE = 60.0, 300.0, 0.4


def long_target(footage_s: float) -> float:
    env = os.environ.get("AT_LONG_TARGET")
    if env:
        return float(env)
    return round(min(LONG_MAX_S, max(LONG_MIN_S, footage_s * LONG_SHARE)))


# --------------------------------------------------------------- footage

def _duration(path: Path) -> float:
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "format=duration", "-of", "csv=p=0", str(path)],
                       capture_output=True, text=True, timeout=120)
    try:
        return float((p.stdout or "").strip())
    except ValueError:
        return 0.0


def footage(src) -> list[tuple[Path, float]]:
    """The day's clips in file-name order, with their lengths."""
    clips = sorted(p for p in Path(src).iterdir()
                   if p.is_file() and p.suffix.lower() in VIDEO_EXT)
    out = [(p, _duration(p)) for p in clips]
    return [(p, d) for p, d in out if d > 0]


def plan_windows(clips: list[tuple[Path, float]], n: int,
                 min_window: float = MIN_WINDOW_S) -> list[list[Piece]]:
    """Divide the day into up to `n` equal windows of at least `min_window`
    seconds and return, per window, the clip pieces it covers."""
    total = sum(d for _, d in clips)
    n = min(n, int(total // min_window)) if min_window > 0 else n
    if n <= 0:
        return []
    size = total / n
    windows: list[list[Piece]] = []
    for k in range(n):
        lo, hi = k * size, (k + 1) * size
        pieces, at = [], 0.0
        for path, d in clips:
            s, e = max(lo, at), min(hi, at + d)
            if e - s > 0.5:                 # ignore slivers at the seams
                pieces.append(Piece(str(path), round(s - at, 3),
                                    round(e - at, 3)))
            at += d
        windows.append(pieces)
    return windows


# A Short is cut from the BEST stretch of its part of the day, not all of
# it: within each window, the FOCUS_S seconds with the most going on (the
# measured motion, as the Footage Analyst reads it). Each Short still covers
# a different stage of the build because the windows do not overlap.
FOCUS_S = 75.0
MOTION_FPS = 2.0
# Most motion in build footage is hands, so the liveliest stretch alone is
# mostly hands. A share of each Short's footage is the steadiest stretch of
# the same window instead, where the model may sit on its own; the shot
# check still looks at it before anything is used. 0 restores the old cut.
SHORT_CALM_SHARE = 0.33
MIN_CALM_S = 10.0


def calm_share() -> float:
    try:
        value = float(os.environ.get("AT_SHORT_CALM_SHARE", SHORT_CALM_SHARE))
    except ValueError:
        return SHORT_CALM_SHARE
    return max(0.0, min(0.5, value))


def _pieces_from(samples, chosen_idx, pieces):
    """Contiguous runs of chosen sample indices, as clip pieces."""
    out = []
    for i in sorted({samples[j][0] for j in chosen_idx}):
        ts = [samples[j][1] for j in chosen_idx if samples[j][0] == i]
        out.append(Piece(pieces[i].clip, round(min(ts), 3),
                         round(max(ts) + 1 / MOTION_FPS, 3)))
    return out


def motion_series(path: Path, fps: float = MOTION_FPS) -> list[float]:
    """Frame-to-frame change (YDIF) sampled `fps` times a second. Empty when
    it cannot be measured; the window is then used whole."""
    p = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "info", "-i", str(path), "-an", "-vf",
         f"fps={fps},scale=160:-2,format=yuv420p,signalstats,"  # 8-bit scale
         "metadata=print:key=lavfi.signalstats.YDIF", "-f", "null", "-"],
        capture_output=True, text=True, errors="replace", timeout=1800)
    import re as _re
    return [float(v) for v in _re.findall(r"YDIF=([\d.]+)", p.stderr or "")]


def focus_windows(clips: list[tuple[Path, float]], windows: list[list[Piece]],
                  motion=motion_series, focus: float = FOCUS_S,
                  calm: float | None = None
                  ) -> tuple[list[list[Piece]], list[dict]]:
    """Narrow each window to its liveliest stretch plus its steadiest one,
    `focus` seconds in all. Returns the new windows and, per window, what
    was chosen and why."""
    share = calm_share() if calm is None else max(0.0, min(0.5, calm))
    series = {}
    out, notes = [], []
    for pieces in windows:
        span = sum(pc.end - pc.start for pc in pieces)
        if span <= focus * 1.1:
            out.append(pieces)
            notes.append({"kept": "whole window", "seconds": round(span, 1)})
            continue
        # one timeline over the window's pieces, sampled at MOTION_FPS
        samples = []                                   # (piece idx, t, ydif)
        for i, pc in enumerate(pieces):
            if pc.clip not in series:
                series[pc.clip] = motion(Path(pc.clip))
            ys = series[pc.clip]
            a, b = int(pc.start * MOTION_FPS), int(pc.end * MOTION_FPS)
            for k in range(a, min(b, len(ys))):
                samples.append((i, k / MOTION_FPS, ys[k]))
        width = int(focus * MOTION_FPS)
        if len(samples) <= width:
            out.append(pieces)
            notes.append({"kept": "whole window (no motion data)",
                          "seconds": round(span, 1)})
            continue
        calm_w = int(width * share)
        if calm_w < MIN_CALM_S * MOTION_FPS:
            calm_w = 0
        lively_w = width - calm_w
        run = sum(y for _, _, y in samples[:lively_w])
        best, best_at = run, 0
        for j in range(lively_w, len(samples)):
            run += samples[j][2] - samples[j - lively_w][2]
            if run > best:
                best, best_at = run, j - lively_w + 1
        chosen = list(range(best_at, best_at + lively_w))
        note = {"kept": f"the liveliest {lively_w / MOTION_FPS:.0f}s of "
                        f"{span:.0f}s",
                "mean_motion": round(best / lively_w, 1),
                "window_mean_motion": round(
                    sum(y for *_, y in samples) / len(samples), 1)}
        if calm_w:
            # the steadiest stretch outside the lively one: mean motion plus
            # a share of its peak, so a hand passing through does not count
            # as steady
            ys = [y for _, _, y in samples]
            lively_piece = max(
                {samples[k][0] for k in range(best_at, best_at + lively_w)},
                key=lambda p: sum(1 for k in range(best_at, best_at + lively_w)
                                  if samples[k][0] == p))
            calm_key, calm_at = None, None
            for j in range(0, len(samples) - calm_w + 1):
                if j + calm_w > best_at and j < best_at + lively_w:
                    continue
                piece = samples[j][0]
                if samples[j + calm_w - 1][0] != piece:
                    continue                      # one clip, not a seam
                part = ys[j:j + calm_w]
                value = sum(part) / calm_w + 0.25 * max(part)
                # Prefer ANOTHER clip than the busy stretch, and a later one:
                # the build is shown being made in one place and finished in
                # another, usually last (13 Dec: the finished plane was the
                # day's last clip and no Short had it). Then the steadiest.
                key = (piece == lively_piece, -piece, value)
                if calm_key is None or key < calm_key:
                    calm_key, calm_at = key, j
            if calm_at is not None:
                chosen += list(range(calm_at, calm_at + calm_w))
                note["kept"] += f" and its steadiest {calm_w / MOTION_FPS:.0f}s"
                note["calm_mean_motion"] = round(
                    sum(ys[calm_at:calm_at + calm_w]) / calm_w, 1)
        out.append(_pieces_from_runs(samples, sorted(chosen), pieces))
        notes.append(note)
    return out, notes


def _pieces_from_runs(samples, chosen, pieces):
    """Chosen sample indices (sorted) as clip pieces, one per contiguous run
    inside a clip, in timeline order."""
    out, run = [], []
    for j in chosen:
        if run and (j != run[-1] + 1 or samples[j][0] != samples[run[-1]][0]):
            out.extend(_pieces_from(samples, run, pieces))
            run = []
        run.append(j)
    if run:
        out.extend(_pieces_from(samples, run, pieces))
    return out


def cut_window(pieces: list[Piece], dest: Path) -> list[Path]:
    """Stream-copy each piece into `dest` (an uploads folder)."""
    dest.mkdir(parents=True, exist_ok=True)
    made = []
    for i, pc in enumerate(pieces, start=1):
        src = Path(pc.clip)
        out = dest / f"{i:02d}_{src.stem}{src.suffix.lower()}"
        if out.exists() and _duration(out) > 0:
            made.append(out)
            continue
        p = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss",
             f"{pc.start:.3f}", "-i", str(src), "-t",
             f"{pc.end - pc.start:.3f}", "-map", "0:v:0", "-map", "0:a?",
             "-c", "copy", "-avoid_negative_ts", "make_zero", str(out)],
            capture_output=True, text=True, timeout=900)
        if p.returncode != 0 or _duration(out) <= 0:
            raise RuntimeError(f"could not cut {src.name} "
                               f"{pc.start:.1f}-{pc.end:.1f}s: "
                               f"{(p.stderr or '').strip()[-200:]}")
        made.append(out)
    return made


# ------------------------------------------------------------- one item

def _delivered(job_id: str, build: Path) -> dict:
    """The video the app would serve for this job, and its verdict."""
    from .artifacts import CriticResult, RenderResult, Thumbnail
    from .compat import _graph_status, _project_output
    from .store import shared_store
    store = shared_store(outputs=build.parent)
    graph = _graph_status(job_id, build)

    def chosen(kind, model, key):
        # an escalation ships the BEST attempt, which need not be the last;
        # its render and verdict are the ones to report (as compat does)
        want = graph.get(key)
        if want:
            for a in store.all_revisions(job_id, kind, model):
                if a.artifact_id == want:
                    return a
        return store.get(job_id, kind, model)

    render = chosen("RenderResult", RenderResult, "render_id")
    critic = chosen("CriticResult", CriticResult, "critic_id")
    thumb = store.get(job_id, "Thumbnail", Thumbnail)
    rp = render.payload if render else None
    attempts = len(store.all_revisions(job_id, "RenderResult", RenderResult))
    meta = _project_output(build, rp, attempts,
                           thumb.payload if thumb else None) or {}
    video = None
    if meta.get("path"):
        p = Path(meta["path"])
        video = p if p.exists() else build / p.name
    if (video is None or not video.exists()) and rp is not None:
        video = Path(rp.video_path)
    tf = build / meta["thumbnail"] if meta.get("thumbnail") else None
    cp = critic.payload if critic else None
    visual_checked = (bool(cp) and not getattr(cp, "not_looked_at", None)
                      and any(c.dimension == "shots_show_subject" and c.measured
                              for c in getattr(cp, "creative", [])))
    return {"render_id": render.artifact_id if render else None,
            "critic_id": critic.artifact_id if critic else None,
            "render_attempt": getattr(rp, "attempt", None),
            "critic_attempt": getattr(cp, "attempt", None),
            "visual_checked": visual_checked,
            "video": str(video) if video and video.exists() else None,
            "thumbnail": str(tf) if tf and tf.exists() else None,
            "verdict": critic.payload.verdict if critic else None,
            "score": critic.payload.overall_score if critic else None}


def _matching_reviews(final, delivered):
    """Both approvals must concern the actual render, never a previous attempt."""
    reviews = final.get("creative_reviews") or []
    if not reviews or not isinstance(reviews[-1], dict):
        return False
    current = reviews[-1]
    if current.get("decision") != "PASS" or final.get("status") != "done":
        return False
    for key in ("edit_plan_id", "render_id", "critic_id"):
        if not final.get(key):
            return False
    if (final["edit_plan_id"] != current.get("plan_id")
            or final["render_id"] != delivered.get("render_id")
            or final["critic_id"] != delivered.get("critic_id")):
        return False
    attempt = current.get("attempt")
    if type(attempt) is not int or attempt < 1:
        return False
    if delivered.get("render_attempt") != attempt or delivered.get("critic_attempt") != attempt:
        return False
    if delivered.get("visual_checked") is not True:
        return False
    return any(isinstance(row, dict) and row.get("attempt") == attempt
               and row.get("verdict") == "PASS"
               and all(row.get(key) == final[key] for key in
                       ("edit_plan_id", "render_id", "critic_id"))
               for row in final.get("history") or [])


def _release_issue(item):
    """A finished render is not proof of creative approval."""
    from .creative_hook import REVIEW_MINIMUM
    from .critic import DEFAULT_PASS_THRESHOLD
    last = item.creative_reviews[-1] if item.creative_reviews else None
    if (not isinstance(last, dict) or last.get("decision") != "PASS"
            or type(last.get("score")) not in (int, float)
            or not REVIEW_MINIMUM <= last["score"] <= 100):
        return "Creative approval missing or below threshold"
    if (item.verdict != "PASS" or type(item.score) not in (int, float)
            or not DEFAULT_PASS_THRESHOLD <= item.score <= 100):
        return "Final critic approval missing or below threshold"
    return None


def _package_item(item: Item, build: Path, vertical: bool, domain: str,
                  log, final=None) -> None:
    """Fill in the delivered files, the branded copy and the growth pack."""
    got = _delivered(item.job_id, build)
    item.video, item.thumbnail = got["video"], got["thumbnail"]
    item.verdict, item.score = got["verdict"], got["score"]
    if not item.video:
        raise RuntimeError("the pipeline delivered no video")
    issue = _release_issue(item)
    if not issue and not _matching_reviews(final or {}, got):
        issue = "Missing or mismatched creative, render and visual review records"
    if issue:
        item.status = "skipped"
        item.error = issue
        log(f"[{item.job_id}] Review only: {issue}")
        return
    try:                                   # the upload sheet, if available
        from cloud.run_one import _youtube_sheet
        _youtube_sheet(item.job_id, build, item.thumbnail)
    except Exception:                      # noqa: BLE001 - a nicety
        pass
    from . import branding, creative_brief, footage_report, growth
    try:                                   # the Creative Director's brief
        item.brief = str(creative_brief.write_brief(item.job_id, build))
    except Exception as e:                 # noqa: BLE001
        log(f"  [{item.job_id}] creative brief skipped: {e}")
    try:                                   # the Footage Analyst's report
        item.report = str(footage_report.write_report(item.job_id, build))
    except Exception as e:                 # noqa: BLE001
        log(f"  [{item.job_id}] footage report skipped: {e}")
    if os.environ.get("AT_MUSIC_CHECK", "on").lower() not in ("off", "0", "no"):
        try:                               # the editor's music comparison
            from .music_check import check
            mc = check(build, item.job_id)
            log(f"  [{item.job_id}] music check: agent chose "
                f"{mc['agent_choice']}, best measured fit {mc['measured_pick']}"
                f" (variants in {build / 'music_check'})")
        except Exception as e:             # noqa: BLE001
            log(f"  [{item.job_id}] music check skipped: {e}")
    pack = growth.build_pack(item.job_id, build, vertical=vertical,
                             domain=domain)
    item.growth = str(growth.write_pack(build, pack))
    item.sheet = str(build / growth.SHEET_FILE)
    if branding.enabled():
        try:
            item.branded = str(branding.brand_video(item.video,
                                                    vertical=vertical))
        except Exception as e:             # noqa: BLE001
            log(f"  [{item.job_id}] branding skipped: {e}")


# The long video: at most this many revisions, so 2 attempts (env
# AT_LONG_MAX_REVISIONS). Each attempt is a full ~15 min render of a
# five-minute cut, and a third attempt rarely beat the second (15 Jul:
# 61.8 -> 70.5 -> 55.7). Shorts are quick to render and keep the default.
LONG_MAX_REVISIONS = 1


def long_max_revisions() -> int:
    try:
        return max(0, int(os.environ.get("AT_LONG_MAX_REVISIONS",
                                          LONG_MAX_REVISIONS)))
    except ValueError:
        return LONG_MAX_REVISIONS


def _run_item(item: Item, settings, llm, log, root, max_revisions) -> None:
    from .runner import job_paths, make_job, run_job, save_settings
    began = time.monotonic()
    if item.kind == "long":
        max_revisions = min(max_revisions, long_max_revisions())
    job = make_job(None, item.job_id, root, settings,
                   max_revisions=max_revisions)
    save_settings(job)
    log(f"[{item.job_id}] {item.kind}: running the agents")
    final = run_job(job, llm=llm, on_line=lambda ln: log("   " + ln))
    _src, build = job_paths(item.job_id, root)
    item.creative_reviews = list(final.get("creative_reviews") or [])
    if item.creative_reviews and not final.get("history"):
        if final["creative_reviews"][-1]["decision"] == "HOLD":
            item.status, item.verdict = "skipped", "HOLD"
            item.error = final.get("error") or "Creative review required"
            item.minutes = round((time.monotonic() - began) / 60, 1)
            log(f"[{item.job_id}] {item.error}")
            return
    _package_item(item, build, settings.orientation == "vertical",
                  settings.domain, log, final=final)
    held = final.get("creative_hold")
    if held:
        # A creatively rejected cut is only ever a private review copy: it
        # keeps the HOLD verdict whatever the critic scored the render.
        item.status, item.verdict = "skipped", "HOLD"
        item.error = ("Needs review (creative hold, not approved): " + held)
        log(f"[{item.job_id}] {item.error}")
    if item.status == "skipped":
        item.minutes = round((time.monotonic() - began) / 60, 1)
        return
    item.status = "done" if final.get("status") == "done" else "failed"
    if item.status == "failed":
        item.error = final.get("error") or f"status {final.get('status')}"
    item.minutes = round((time.monotonic() - began) / 60, 1)


# ---------------------------------------------------------------- package

def run_package(src, package_id: str, *, shorts: int = DEFAULT_SHORTS,
                long: bool = True, base_settings=None, llm=None, root=None,
                max_revisions: int = 2, log=print,
                only: set[str] | None = None) -> dict:
    """Make the whole package for one folder of footage. Returns the record
    also written to `outputs/<package_id>/package.json`.

    `only` re-runs just those items of the package already on disk, with the
    windows they were planned with: a technically failed Short is retried
    without re-rendering the long video, a delivered Short or a creatively
    held cut. Every other item keeps its recorded outcome unchanged."""
    from .artifacts import JobSettings
    from .runner import job_paths
    from .tools.llm_tools import LLMClient

    src = Path(src)
    base = base_settings or JobSettings()
    llm = llm or LLMClient()
    clips = footage(src)
    if not clips:
        raise RuntimeError(f"no video clips in {src}")
    total = sum(d for _, d in clips)
    if only:
        return _rerun_items(src, package_id, clips, total, base, llm, root,
                            max_revisions, log, set(only))
    windows = plan_windows(clips, shorts) if shorts > 0 else []
    focus_notes: list[dict] = []
    if windows and os.environ.get("AT_SHORT_FOCUS", "on").lower() not in (
            "off", "0", "no"):
        try:
            windows, focus_notes = focus_windows(clips, windows)
        except Exception as e:                 # noqa: BLE001
            log(f"package {package_id}: best-moment search skipped: {e}")
    _s, pkg_dir = job_paths(package_id, root)
    pkg_dir.mkdir(parents=True, exist_ok=True)

    items: list[Item] = []
    if long:
        items.append(Item("long", f"{package_id}-long"))
    size = total / len(windows) if windows else 0.0
    for k, pieces in enumerate(windows, start=1):
        items.append(Item("short", f"{package_id}-s{k}",
                          window=[round((k - 1) * size, 1),
                                  round(k * size, 1)],
                          pieces=[asdict(p) for p in pieces]))
    record = {"package_id": package_id, "source": str(src),
              "footage_s": round(total, 1), "clips": len(clips),
              "shorts_asked": shorts, "shorts_planned": len(windows),
              "short_focus": focus_notes,
              "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "items": [asdict(i) for i in items]}
    if shorts > len(windows):
        record["note"] = (f"{total:.0f}s of footage fits {len(windows)} "
                          f"Short(s) of at least {MIN_WINDOW_S:.0f}s each")
    out = pkg_dir / PACKAGE_FILE

    def save():
        record["items"] = [asdict(i) for i in items]
        out.write_text(json.dumps(record, indent=2), encoding="utf-8")

    save()
    log(f"package {package_id}: {len(clips)} clip(s), {total:.0f}s -> "
        f"{'1 long + ' if long else ''}{len(windows)} Short(s)")
    for item in items:
        _build_item(item, clips, total, base, llm, log, root, max_revisions)
        save()
    return _finish_package(record, items, save, pkg_dir, package_id, out, log)


def _build_item(item, clips, total, base, llm, log, root, max_revisions):
    from .runner import job_paths
    try:
        if item.kind == "long":
            st = base.model_copy(update={
                "orientation": "horizontal",
                "target_seconds": base.target_seconds or long_target(total)})
            src_dir, _b = job_paths(item.job_id, root)
            if not any(src_dir.glob("*")):
                src_dir.mkdir(parents=True, exist_ok=True)
                for p, _d in clips:       # link, never copy the day twice
                    t = src_dir / p.name
                    try:
                        t.hardlink_to(p)
                    except OSError:
                        shutil.copy2(p, t)
        else:
            st = base.model_copy(update={"orientation": "vertical",
                                         "target_seconds": None})
            src_dir, _b = job_paths(item.job_id, root)
            cut_window([Piece(**p) for p in item.pieces], src_dir)
        _run_item(item, st, llm, log, root, max_revisions)
    except Exception as e:                 # noqa: BLE001
        item.status, item.error = "failed", str(e)[:400]
        log(f"[{item.job_id}] FAILED: {item.error}")


def _rerun_items(src, package_id, clips, total, base, llm, root,
                 max_revisions, log, only):
    from .runner import job_paths
    _s, pkg_dir = job_paths(package_id, root)
    out = pkg_dir / PACKAGE_FILE
    record = json.loads(out.read_text(encoding="utf-8"))
    names = {f.name for f in fields(Item)}
    items = [Item(**{k: v for k, v in row.items() if k in names})
             for row in record.get("items") or []]
    unknown = only - {i.job_id for i in items}
    if unknown:
        raise ValueError(f"not in package {package_id}: {sorted(unknown)}")

    def save():
        record["items"] = [asdict(i) for i in items]
        out.write_text(json.dumps(record, indent=2), encoding="utf-8")

    record.setdefault("retries", []).append(
        {"items": sorted(only), "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    log(f"package {package_id}: retrying {sorted(only)} only")
    for item in items:
        if item.job_id not in only:
            continue
        keep = {"kind": item.kind, "job_id": item.job_id,
                "window": item.window, "pieces": item.pieces}
        item.__dict__.update(asdict(Item(**keep)))     # a clean slate
        _build_item(item, clips, total, base, llm, log, root, max_revisions)
        save()
    return _finish_package(record, items, save, pkg_dir, package_id, out, log)


def _finish_package(record, items, save, pkg_dir, package_id, out, log):
    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    record["done"] = sum(i.status == "done" for i in items)
    save()
    try:                                       # the Distribution Manager's plan
        from . import distribution
        record["posting_plan"] = str(distribution.write_plan(record, pkg_dir))
        save()
    except Exception as e:                     # noqa: BLE001
        log(f"package {package_id}: posting plan skipped: {e}")
    log(f"package {package_id}: {record['done']}/{len(items)} done -> {out}")
    return record
