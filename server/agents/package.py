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
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .tools.focus import (VERSION as FOCUS_VERSION, Scan, detail_weight,
                          scan_video as _scan_focus, select_pair)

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
    run_id: str | None = None
    release_status: str = "PENDING"
    video_sha256: str | None = None
    branded_sha256: str | None = None
    target_seconds: float | None = None
    rendered_seconds: float | None = None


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
        value = float((p.stdout or "").strip())
        return value if math.isfinite(value) and value > 0 else 0.0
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


# The budget covers assembly and a separate view of its possible result.
# Search only inside the non-overlapping time window assigned to this Short.
FOCUS_S = 75.0
MOTION_FPS = 2.0
# Set to zero to use the original motion-only picker.
SHORT_CALM_SHARE = 0.33
MIN_CALM_S = 10.0


def calm_share() -> float:
    try:
        value = float(os.environ.get("AT_SHORT_CALM_SHARE", SHORT_CALM_SHARE))
        if not math.isfinite(value):
            return SHORT_CALM_SHARE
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
    """Motion-only measurement for callers that don't need picture detail."""
    return _scan_focus(path, fps, detail=False).motion


def _active_start(samples, edges, width):
    """Single action fallback, or the original picker for motion-only jobs."""
    values = [delta for _, _, delta in samples]
    if edges:
        values = [min(delta, 32.0) * detail_weight(edge)
                  for delta, edge in zip(values, edges)]
    total = sum(values[:width])
    best, start = -1.0, 0
    for j in range(len(samples) - width + 1):
        if j:
            total += values[j + width - 1] - values[j - 1]
        same = samples[j][0] == samples[j + width - 1][0]
        score = total if same or not edges else 0.5 * total
        if score > best:
            best, start = score, j
    return start


def _motion_only_steady(samples, action, stop, width):
    """Compatibility for explicitly requested motion-only runs."""
    motion = [delta for _, _, delta in samples]
    counts = Counter(p for p, _, _ in samples[action:stop])
    busy_piece = counts.most_common(1)[0][0]
    best, choice = None, None
    for j in range(len(samples) - width + 1):
        end = j + width
        piece = samples[j][0]
        if (j < stop and end > action) or samples[end - 1][0] != piece:
            continue
        part = motion[j:end]
        key = (piece == busy_piece, -piece, sum(part) / width + 0.25 * max(part))
        if best is None or key < best:
            best, choice = key, j
    return choice


def _bounded_context(pieces, budget):
    """Unmeasured footage: sample start, middle and end, never a whole hour."""
    span = sum(pc.end - pc.start for pc in pieces)
    if span <= budget:
        return list(pieces)
    third = budget / 3
    out = []
    for lo in (0, (span - third) / 2, span - third):
        at = 0.0
        for pc in pieces:
            after = at + pc.end - pc.start
            start, end = max(at, lo), min(after, lo + third)
            if end - start >= 0.5:
                out.append(Piece(pc.clip, round(pc.start + start - at, 3),
                                 round(pc.start + end - at, 3)))
            at = after
    return out


def _read_focus(path, motion, detail):
    try:
        scan = (Scan(motion(path)) if motion is not None
                else _scan_focus(path, MOTION_FPS, detail=detail))
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return Scan(issue=f"scan_failed:{type(exc).__name__}")
    if not scan.motion or any(not math.isfinite(v) or v < 0 or v > 255 for v in scan.motion):
        return Scan(issue=scan.issue or "invalid_motion")
    return scan


def _select_intervals(samples, edges, views, pieces, width, reserved, end_pieces):
    """Choose one pair or one bounded interval. Record the actual evidence."""
    lively = width - reserved
    quiet = None
    audit = {}
    pair = None
    if reserved and edges:
        pair, audit = select_pair(samples, edges, views, lively, reserved,
                                  MOTION_FPS, end_pieces)
    if pair is not None:
        start, quiet = pair.action, pair.steady
        _, at, _ = samples[pair.core]
        audit.update(kind=pair.kind, core_start=at,
                     core_end=at + pair.core_size / MOTION_FPS,
                     steady_strength=round(pair.strength, 3),
                     color_overlap=(round(pair.color_overlap, 3)
                                    if pair.color_overlap is not None else None))
    elif reserved and not edges:
        start = _active_start(samples, edges, lively)
        quiet = _motion_only_steady(samples, start, start + lively, reserved)
    if quiet is None:
        lively = width
        start = _active_start(samples, edges, lively)
    chosen = list(range(start, start + lively))
    note = {"kept": f"{lively / MOTION_FPS:g}s of action candidates",
            "mean_motion": round(sum(samples[j][2] for j in chosen) / lively, 1),
            "window_mean_motion": round(sum(y for _, _, y in samples) / len(samples), 1),
            "selection": "motion+center_edges" if edges else "motion",
            "audit": audit}
    if quiet is not None:
        steady = range(quiet, quiet + reserved)
        chosen.extend(steady)
        note["kept"] += f" and {reserved / MOTION_FPS:g}s of steady candidates"
        note["calm_mean_motion"] = round(sum(samples[j][2] for j in steady) / reserved, 1)
        piece, at, _ = samples[quiet]
        note["steady_candidate"] = {"clip": pieces[piece].clip, "start": at,
                                    "end": at + reserved / MOTION_FPS,
                                    "after_action": quiet >= start + lively,
                                    "same_source": samples[start][0] == piece}
    elif reserved:
        note["kept"] += "; no separate steady candidate"
    return _pieces_from_runs(samples, sorted(chosen), pieces), note


def focus_windows(clips: list[tuple[Path, float]], windows: list[list[Piece]],
                  motion=None, focus: float = FOCUS_S, calm: float | None = None
                  ) -> tuple[list[list[Piece]], list[dict]]:
    """Find action and a possible later result, never approval or publication.

    Motion-only callbacks, AT_SHORT_FOCUS=motion and AT_SHORT_CALM_SHARE=0
    retain legacy behaviour. A failed measurement affects only its own window.
    """
    if not math.isfinite(focus) or focus < 1 / MOTION_FPS:
        raise ValueError("focus must cover at least one sample")
    share = calm_share() if calm is None else max(0.0, min(0.5, calm))
    width = int(focus * MOTION_FPS)
    reserved = int(width * share)
    if reserved < MIN_CALM_S * MOTION_FPS:
        reserved = 0
    mode = os.getenv("AT_SHORT_FOCUS", "on").strip().lower()
    detail = bool(reserved and motion is None and mode != "motion")
    durations = {str(path): duration for path, duration in clips}
    series = {}
    out, notes = [], []
    for pieces in windows:
        span = sum(pc.end - pc.start for pc in pieces)
        meta = {"version": FOCUS_VERSION, "window_seconds": round(span, 3)}
        if span <= focus * 1.1:
            out.append(pieces)
            notes.append({**meta, "kept": "whole window", "seconds": round(span, 1)})
            continue
        samples, edges, views = [], [], []
        issues = set()
        missing = False
        for i, pc in enumerate(pieces):
            if pc.clip not in series:
                series[pc.clip] = _read_focus(Path(pc.clip), motion, detail)
            scan = series[pc.clip]
            if scan.issue:
                issues.add(scan.issue)
            a, b = math.ceil(pc.start * MOTION_FPS), int(pc.end * MOTION_FPS)
            if not scan.motion or b > len(scan.motion) + 1:
                issues.add("incomplete_motion")
                missing = True
                break
            b = min(b, len(scan.motion))
            samples.extend((i, k / MOTION_FPS, scan.motion[k]) for k in range(a, b))
            edges.extend(scan.edges[a:b])
            views.extend(scan.views[a:b])
        if missing or len(samples) <= width:
            chosen = _bounded_context(pieces, focus)
            note = {"selection": "time_spread", "kept": "bounded context, scan unavailable"}
        else:
            if len(edges) != len(samples):
                edges = []
                if detail:
                    issues.add("detail_unavailable")
            if len(views) != len(samples):
                views = []
            ends = {i for i, pc in enumerate(pieces)
                    if abs(pc.end - durations.get(pc.clip, math.inf)) <= 0.001}
            chosen, note = _select_intervals(samples, edges, views, pieces,
                                             width, reserved, ends)
        out.append(chosen)
        notes.append({**meta, **note, "issues": sorted(issues)})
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


@contextmanager
def _exclusive(path: Path):
    """Process-scoped lock. A killed worker cannot leave a stale claim."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another worker owns {path.parent.name}") from exc
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _save_json(path: Path, record: dict) -> None:
    """A reader sees a complete previous or complete next checkpoint."""
    temp = tempfile.NamedTemporaryFile(dir=path.parent, prefix=".saving-",
                                       mode="w", encoding="utf-8", delete=False)
    try:
        with temp:
            json.dump(record, temp, indent=2, allow_nan=False)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def _copy_piece(pc: Piece, out: Path) -> None:
    src = Path(pc.clip)
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss",
         f"{pc.start:.3f}", "-i", str(src), "-t",
         f"{pc.end - pc.start:.3f}", "-map", "0:v:0", "-map", "0:a?",
         "-c", "copy", "-avoid_negative_ts", "make_zero", str(out)],
        capture_output=True, text=True, timeout=900)
    if result.returncode != 0 or _duration(out) <= 0:
        raise RuntimeError(f"could not cut {src.name} "
                           f"{pc.start:.1f}-{pc.end:.1f}s: "
                           f"{(result.stderr or '').strip()[-200:]}")


_CUT_STAMP = ".short-window.json"


def _slice_name(index: int, source: Path) -> str:
    return f"{index:02d}_{source.stem}{source.suffix.lower()}"


def _fingerprint(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def _slice_inputs(pieces: list[Piece]) -> list[dict]:
    return [{"clip": str(Path(pc.clip).resolve()), "start": pc.start, "end": pc.end,
             "source": _fingerprint(Path(pc.clip))} for pc in pieces]


def _read_generation(folder: Path) -> dict:
    """Only a manifest, never a numbered filename, establishes ownership."""
    if folder.is_symlink():
        raise ValueError("Short staging folder must not be a link")
    if not folder.exists() or not any(folder.iterdir()):
        return {}
    try:
        stamp = json.loads((folder / _CUT_STAMP).read_text(encoding="utf-8"))
        # Older stamped plans have input entries only. They can be safely
        # identified, but not reused without checking the new measurements.
        if isinstance(stamp, list):
            stamp = {"inputs": stamp}
        names = {_slice_name(i, Path(pc["clip"]))
                 for i, pc in enumerate(stamp["inputs"], 1)}
        if not names:
            raise ValueError("Empty cut plan")
    except (OSError, TypeError, ValueError, KeyError) as exc:
        raise ValueError(f"Unrecognized Short staging folder: {folder}; use a fresh job ID") from exc
    for entry in folder.iterdir():
        if (not entry.is_file() or entry.is_symlink() or
                (entry.name != _CUT_STAMP and entry.name not in names)):
            raise ValueError(f"Unmanaged file in Short staging folder: {entry}")
    return stamp


def cut_window(pieces: list[Piece], dest: Path) -> list[Path]:
    """Publish a complete, validated generation. Keep one prior generation."""
    if not pieces:
        raise ValueError("Cannot stage a Short without source intervals")
    previous = dest.with_name(f".{dest.name}.previous-cuts")
    for pc in pieces:
        if not (0 <= pc.start < pc.end and math.isfinite(pc.end)):
            raise ValueError("Invalid source interval")
        src = Path(pc.clip).resolve()
        if src.is_relative_to(dest.resolve()) or src.is_relative_to(previous.resolve()):
            raise ValueError("Short slices must be staged separately from their originals")
    with _exclusive(dest.with_name(f".{dest.name}.cut.lock")):
        # If interrupted between the two directory renames, restore the whole
        # old generation before considering a cache hit or a different plan.
        if previous.exists() and not dest.exists():
            _read_generation(previous)
            previous.rename(dest)
        current = _read_generation(dest)
        inputs = _slice_inputs(pieces)
        outputs = [dest / _slice_name(i, Path(pc.clip))
                   for i, pc in enumerate(pieces, 1)]
        if (current.get("inputs") == inputs and all(p.is_file() for p in outputs)
                and current.get("outputs") == {p.name: _fingerprint(p) for p in outputs}
                and all(_duration(p) > 0 for p in outputs)):
            return outputs

        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".cut-") as tmp:
            staged = Path(tmp) / "next"
            staged.mkdir()
            for pc, out in zip(pieces, outputs):
                _copy_piece(pc, staged / out.name)
            if inputs != _slice_inputs(pieces):
                raise RuntimeError("Source changed while staging the Short")
            _save_json(staged / _CUT_STAMP, {
                "inputs": inputs,
                "outputs": {p.name: _fingerprint(staged / p.name) for p in outputs},
            })
            if previous.exists():
                # Rotate only a recognized generated cache. Never clean up
                # operator files or the live generation on a failed decode.
                _read_generation(previous)
                previous.rename(Path(tmp) / "retired")
            if dest.exists():
                dest.rename(previous)
            try:
                staged.rename(dest)
            except OSError:
                if previous.exists() and not dest.exists():
                    previous.rename(dest)
                raise
    return outputs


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
            raise RuntimeError(f"Selected {kind} is missing; refusing an unrelated revision")
        return store.get(job_id, kind, model)

    render = chosen("RenderResult", RenderResult, "render_id")
    critic = chosen("CriticResult", CriticResult, "critic_id")
    thumb = store.get(job_id, "Thumbnail", Thumbnail)
    rp = render.payload if render else None
    attempts = len(store.all_revisions(job_id, "RenderResult", RenderResult))
    meta = _project_output(build, rp, attempts,
                           thumb.payload if thumb else None) or {}
    # The app's canonical filename is overwritten by each render. Only the
    # selected attempt's archive is the file that the critic actually saw.
    video = Path(rp.video_path) if rp is not None else None
    if video is not None and not video.is_file():
        raise RuntimeError("Selected render archive is missing; refusing a different cut")
    tf = build / meta["thumbnail"] if meta.get("thumbnail") else None
    cp = critic.payload if critic else None
    visual_checked = (bool(cp) and not getattr(cp, "not_looked_at", None)
                      and any(c.dimension == "shots_show_subject" and c.measured
                              for c in getattr(cp, "creative", [])))
    return {"render_id": render.artifact_id if render else None,
            "critic_id": critic.artifact_id if critic else None,
            "render_attempt": getattr(rp, "attempt", None),
            "rendered_seconds": getattr(getattr(rp, "technical", None), "duration", None),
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
    if final is not None and (not final.get("render_id") or
                              final["render_id"] != got.get("render_id")):
        raise RuntimeError("The current run did not select this render")
    item.video, item.thumbnail = got["video"], got["thumbnail"]
    item.verdict, item.score = got["verdict"], got["score"]
    if not item.video:
        raise RuntimeError("the pipeline delivered no video")
    item.rendered_seconds = got.get("rendered_seconds")
    issue = _release_issue(item)
    if item.kind == "long" and item.target_seconds is not None and item.target_seconds >= 60:
        from .tools.select_tools import duration_issue
        issue = duration_issue(item.target_seconds, item.rendered_seconds) or issue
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


# The long video: at most this many revisions (env AT_LONG_MAX_REVISIONS).
# Up to three, because a revision now repairs the rendered cut in place
# (good shots kept) instead of replanning it; the graph stops early when a
# revision does not lift the score (graph.PLATEAU_GAIN) and ships the best
# attempt, so a bad third try (15 Jul: 61.8 -> 70.5 -> 55.7) costs one
# render, not the result. Shorts keep the job default.
LONG_MAX_REVISIONS = 3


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
        # its own cap: a revision repairs in place and stops on a plateau
        max_revisions = long_max_revisions()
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

def plan_shorts(clips, shorts):
    """Shared by offline preview and the real package. Never invoke a model."""
    windows = plan_windows(clips, shorts) if shorts > 0 else []
    if not windows:
        return [], []
    mode = os.getenv("AT_SHORT_FOCUS", "on").strip().lower()
    if mode in ("off", "0", "no", "false"):
        return windows, [{"selection": "disabled", "kept": "whole window"}
                         for _ in windows]
    # Expected scan failures are bounded per window in focus_windows. A
    # programming error must not silently schedule hours of footage instead.
    return focus_windows(clips, windows)


def run_package(src, package_id: str, *, shorts: int = DEFAULT_SHORTS,
                long: bool = True, base_settings=None, llm=None, root=None,
                max_revisions: int = 2, log=print,
                only: set[str] | None = None, run_id: str | None = None) -> dict:
    """Make the whole package for one folder of footage. Returns the record
    also written to `outputs/<package_id>/package.json`.

    `only` re-runs just those items of the package already on disk, with the
    windows they were planned with: a technically failed Short is retried
    without re-rendering the long video, a delivered Short or a creatively
    held cut. Every other item keeps its recorded outcome unchanged."""
    from .runner import job_paths
    _, folder = job_paths(package_id, root)
    with _exclusive(folder / ".package.lock"):
        return _run_package(src, package_id, shorts, long, base_settings, llm,
                            root, max_revisions, log, only, run_id or uuid.uuid4().hex)


def _run_package(src, package_id, shorts, long, base_settings, llm, root,
                 max_revisions, log, only, run_id):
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
    if only is not None:
        if not only:
            raise ValueError("A retry must name a failed item")
        return _rerun_items(src, package_id, clips, total, base, llm, root,
                            max_revisions, log, set(only), run_id)
    windows, focus_notes = plan_shorts(clips, shorts)
    for n, note in enumerate(focus_notes, 1):
        issues = ", ".join(note.get("issues", []))
        summary = note.get("selection", "whole window")
        log(f"[{package_id}-s{n}] {FOCUS_VERSION}: {summary}"
            + (f" ({issues})" if issues else ""))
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
    for item in items:
        item.run_id = run_id
    record = {"package_id": package_id, "source": str(src),
              "run_id": run_id, "run_state": "running",
              "run_targets": sorted(item.job_id for item in items),
              "footage_s": round(total, 1), "clips": len(clips),
              "shorts_asked": shorts, "shorts_planned": len(windows),
              "short_focus": focus_notes, "selector_version": FOCUS_VERSION,
              "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "items": [asdict(i) for i in items]}
    if shorts > len(windows):
        record["note"] = (f"{total:.0f}s of footage fits {len(windows)} "
                          f"Short(s) of at least {MIN_WINDOW_S:.0f}s each")
    out = pkg_dir / PACKAGE_FILE

    def save():
        record["items"] = [asdict(i) for i in items]
        _save_json(out, record)

    save()
    log(f"package {package_id}: {len(clips)} clip(s), {total:.0f}s -> "
        f"{'1 long + ' if long else ''}{len(windows)} Short(s)")
    for item in items:
        _build_item(item, clips, total, base, llm, log, root, max_revisions)
        save()
    return _finish_package(record, items, save, pkg_dir, package_id, out, log)


def _seal_item(item: Item) -> None:
    """Bind the production record to the files the worker actually selected."""
    from .distribution import media_digest
    if item.status == "failed":
        raise RuntimeError(item.error or "Video pipeline failed")
    if not item.video:
        if item.status == "skipped" and item.verdict == "HOLD":
            item.release_status = "HELD"
            return
        raise RuntimeError("Missing video without a creative hold")
    ready = item.status == "done" and item.verdict == "PASS"
    item.release_status = "AWAITING_APPROVAL" if ready else "REVIEW_ONLY"
    if not ready:
        # A private draft must not ship a posting kit or branded export.
        item.branded = item.growth = item.sheet = None
    item.video_sha256 = media_digest(item.video)
    if item.branded:
        item.branded_sha256 = media_digest(item.branded)


def _build_item(item, clips, total, base, llm, log, root, max_revisions):
    from .runner import job_paths
    try:
        if item.kind == "long":
            st = base.model_copy(update={
                "orientation": "horizontal",
                "target_seconds": base.target_seconds or long_target(total)})
            item.target_seconds = st.target_seconds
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
        _seal_item(item)
    except Exception as e:                 # noqa: BLE001
        # A crash after locating a render is still a failed item, not a
        # delivered video. Keep any files on disk for diagnosis only.
        item.video = item.branded = item.video_sha256 = item.branded_sha256 = None
        item.growth = item.sheet = item.thumbnail = item.brief = item.report = None
        item.release_status, item.verdict = "FAILED", None
        item.status, item.error = "failed", str(e)[:400]
        log(f"[{item.job_id}] FAILED: {item.error}")


def _rerun_items(src, package_id, clips, total, base, llm, root,
                 max_revisions, log, only, run_id):
    from .runner import job_paths
    _s, pkg_dir = job_paths(package_id, root)
    out = pkg_dir / PACKAGE_FILE
    record = json.loads(out.read_text(encoding="utf-8"))
    if record.get("package_id") != package_id:
        raise ValueError("Retry package does not match the requested job")
    names = {f.name for f in fields(Item)}
    items = [Item(**{k: v for k, v in row.items() if k in names})
             for row in record.get("items") or []]
    unknown = only - {i.job_id for i in items}
    if unknown:
        raise ValueError(f"not in package {package_id}: {sorted(unknown)}")

    protected = [i.job_id for i in items if i.job_id in only and
                 (i.video or i.status == "done" or i.verdict == "HOLD")]
    if protected:
        raise ValueError(f"Cannot retry delivered or held cuts: {sorted(protected)}")

    def save():
        record["items"] = [asdict(i) for i in items]
        _save_json(out, record)

    for field_name in ("finished", "done", "posting_plan", "posting_plan_sha256"):
        record.pop(field_name, None)
    record.update(run_id=run_id, run_state="running", run_targets=sorted(only))
    record.setdefault("retries", []).append(
        {"run_id": run_id, "items": sorted(only), "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    save()
    log(f"package {package_id}: retrying {sorted(only)} only")
    for item in items:
        if item.job_id not in only:
            continue
        keep = {"kind": item.kind, "job_id": item.job_id, "run_id": run_id,
                "window": item.window, "pieces": item.pieces}
        item.__dict__.update(asdict(Item(**keep)))     # a clean slate
        _build_item(item, clips, total, base, llm, log, root, max_revisions)
        save()
    return _finish_package(record, items, save, pkg_dir, package_id, out, log)


def _finish_package(record, items, save, pkg_dir, package_id, out, log):
    record["done"] = sum(i.status == "done" for i in items)
    try:
        from . import distribution
        plan = distribution.write_plan(record, pkg_dir)
        record["posting_plan_sha256"] = distribution.media_digest(plan)
        record["posting_plan"] = str(plan)
    except Exception as e:                     # noqa: BLE001
        log(f"package {package_id}: posting plan skipped: {e}")
    # Publish completion once, after every requested item's final checkpoint.
    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    record["run_state"] = "complete"
    save()
    log(f"package {package_id}: {record['done']}/{len(items)} done -> {out}")
    return record


def _preview_main() -> None:
    """Print a source plan only. No job folders, renders, models or uploads."""
    import argparse
    parser = argparse.ArgumentParser(description="Preview the Short selector offline")
    parser.add_argument("--preview", type=Path, required=True, metavar="SOURCE_FOLDER")
    parser.add_argument("--shorts", type=int, default=DEFAULT_SHORTS)
    args = parser.parse_args()
    if not args.preview.is_dir() or args.shorts < 1:
        parser.error("Provide a readable footage folder and a positive Short count")
    clips = footage(args.preview)
    if not clips:
        parser.error("No readable source clips")
    windows, notes = plan_shorts(clips, args.shorts)
    items = [{"number": n, "pieces": [asdict(pc) for pc in pieces], "focus": note}
             for n, (pieces, note) in enumerate(zip(windows, notes), 1)]
    print(json.dumps({"preview_only": True, "selector": FOCUS_VERSION,
                      "source_seconds": round(sum(d for _, d in clips), 3),
                      "shorts_requested": args.shorts, "shorts_planned": len(windows),
                      "items": items}, allow_nan=False, indent=2))


if __name__ == "__main__":
    _preview_main()
