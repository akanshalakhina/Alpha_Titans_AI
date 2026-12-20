"""Offline evidence for selecting source intervals, never an approval signal.

Work on a low-rate scan. Each source is decoded once per package; only
small numerical features survive. The independent shot/creative checks
must still establish that these are the same build and a genuine result.
"""
from __future__ import annotations

import os
import re
import statistics
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

VERSION = "paired-focus-v2"
TILE = (24, 18)
TILE_BYTES = 3 * TILE[0] * TILE[1]
MOTION_RE = re.compile(rb"lavfi\.signalstats\.YDIF=([0-9.eE+-]+)")
BLACK_RE = re.compile(rb"lavfi\.blackframe\.pblack=(\d+)")


@dataclass(frozen=True)
class View:
    exposure: float = 1.0
    colors: tuple[float, ...] = ()
    framing: float = 1.0


@dataclass
class Scan:
    motion: list[float] = field(default_factory=list)
    edges: list[int] = field(default_factory=list)
    views: list[View] = field(default_factory=list)
    issue: str = ""


def describe_tile(pixels: bytes) -> View:
    """Estimate exposure and how much distinctive color runs off the frame.

    Colors describe a possible subject, not a person. For a neutral build,
    use only the measured detail and exposure, with no color/framing veto.
    """
    from PIL import Image

    image = Image.frombytes("RGB", TILE, pixels)
    levels = image.crop((2, 2, 22, 16)).convert("L").histogram()
    clipped = (sum(levels[:40]) + sum(levels[249:])) / sum(levels)
    exposure = max(0.0, min(1.0, (0.95 - clipped) / 0.45))
    bins = [0.0] * 12
    x_sum = y_sum = border = count = 0
    hsv = image.convert("HSV").tobytes()
    for i in range(0, len(hsv), 3):
        if hsv[i + 1] < 100 or hsv[i + 2] < 65:
            continue
        y, x = divmod(i // 3, TILE[0])
        x_sum += x
        y_sum += y
        count += 1
        if x < 2 or y < 2 or x >= TILE[0] - 2 or y >= TILE[1] - 2:
            border += 1
        # Share votes between neighbors so a shift in white balance doesn't
        # move an otherwise consistent subject into an unrelated color bin.
        index, fraction = divmod(hsv[i] * len(bins), 256)
        bins[index] += 1 - fraction / 256
        bins[(index + 1) % len(bins)] += fraction / 256
    if count < 0.025 * TILE[0] * TILE[1]:
        return View(exposure)
    offset = max(abs((x_sum / count + 0.5) / TILE[0] - 0.5),
                 abs((y_sum / count + 0.5) / TILE[1] - 0.5))
    framing = max(0.0, min(1.0, (0.65 - border / count) / 0.45,
                           (0.37 - offset) / 0.18))
    return View(exposure, tuple(v / count for v in bins), framing)


def scan_video(path: Path, fps: float, *, detail: bool) -> Scan:
    """Bound RAM even on long recordings. Temporary data is discarded on exit."""
    filters = (f"fps={fps}:start_time=0,scale=160:-2,format=yuv420p,signalstats,"
               "metadata=print:key=lavfi.signalstats.YDIF")
    output = ["-f", "null", "-"]
    if detail:
        from .pipeline_bridge import build_video
        filters += (",split[edge][color];[edge]" + build_video.CENTER_EDGE_FILTER +
                    ",metadata=print:key=lavfi.blackframe.pblack,nullsink;"
                    f"[color]scale={TILE[0]}:{TILE[1]}:flags=area,format=rgb24")
        output = ["-threads:v", "1", "-f", "rawvideo", "pipe:1"]
    cmd = [os.getenv("AT_FFMPEG") or "ffmpeg", "-nostdin", "-hide_banner",
           "-nostats", "-v", "info", "-i", str(path), "-map", "0:v:0", "-an",
           "-vf", filters, *output]
    with tempfile.TemporaryFile() as tiles, tempfile.TemporaryFile() as log:
        result = subprocess.run(cmd, stdout=tiles, stderr=log, timeout=1800)
        log.seek(0)
        if result.returncode:
            if detail and any(b"No such filter" in line for line in log):
                fallback = scan_video(path, fps, detail=False)
                fallback.issue = fallback.issue or "detail_filter_unavailable"
                return fallback
            return Scan(issue="decoder_failed")
        motion, edges = [], []
        for line in log:
            delta = MOTION_RE.search(line)
            if delta:
                motion.append(float(delta.group(1)))
            black = BLACK_RE.search(line)
            if black:
                edges.append(100 - int(black.group(1)))
        if not motion:
            return Scan(issue="missing_motion")
        if not detail:
            return Scan(motion)
        if len(edges) != len(motion) or any(not 0 <= e <= 100 for e in edges):
            return Scan(motion, issue="incomplete_edge_scan")
        if tiles.tell() != len(motion) * TILE_BYTES:
            return Scan(motion, edges, issue="incomplete_color_scan")
        tiles.seek(0)
        views = [describe_tile(tiles.read(TILE_BYTES)) for _ in motion]
    return Scan(motion, edges, views)


def detail_weight(edge_pct: int) -> float:
    """Ignore one stray edge; don't keep rewarding texture past 5%."""
    return min(1.0, max(0, edge_pct - 1) / 4.0)


def steady_evidence(motion, center_edges) -> list[float]:
    """Adapt to each recording. Unknown detail is not measured blankness."""
    if not center_edges or len(motion) != len(center_edges):
        return []
    scale = max(3.0, min(14.0, 0.55 * statistics.median(motion)))
    return [detail_weight(edge) / (1.0 + (delta / scale) ** 2)
            for delta, edge in zip(motion, center_edges)]


def _palette(views: list[View]) -> tuple[float, ...]:
    colors = [view.colors for view in views if view.colors and view.exposure >= 0.5]
    if not colors or len(colors) < len(views) / 4:
        return ()
    return tuple(sum(channel) / len(colors) for channel in zip(*colors))


def _overlap(left, right) -> float | None:
    if not left or not right:
        return None
    return sum(min(a, b) for a, b in zip(left, right))


# Keep this search bounded: six distinct motion intervals paired with
# steady views. No model calls, no repeated random seeks into the source.
MAX_ACTIONS = 6
CORE_SECONDS = 4.0
MIN_HOLD = 0.18


@dataclass(frozen=True)
class Pair:
    action: int
    steady: int
    core: int
    core_size: int
    strength: float
    color_overlap: float | None
    score: float
    kind: str


def _actions(cameras, energy, width):
    """Highest energy single-take windows, separated in time."""
    total = sum(energy[:width])
    candidates = []
    for j in range(len(energy) - width + 1):
        if j:
            total += energy[j + width - 1] - energy[j - 1]
        if cameras[j] == cameras[j + width - 1] and total / width > 0.02:
            candidates.append((total, j))
    selected = []
    for value, j in sorted(candidates, key=lambda p: (-p[0], p[1])):
        if selected and value < selected[0][0] * 0.55:
            break
        if all(abs(j - previous) >= width // 2 for _, previous in selected):
            selected.append((value, j))
            if len(selected) == MAX_ACTIONS:
                break
    return selected


def _holds(cameras, support, views, width, core):
    """Find a sustained clear core inside a longer interval of context.

    One atypical frame is tolerable, not a flash on an otherwise bare desk.
    The same core is shared across many trims; keep its best context once.
    """
    strength = []
    for j in range(len(support) - core + 1):
        values = sorted(support[j:j + core])
        if values[core // 8] <= 0:
            strength.append(0.0)
        else:
            strength.append(0.7 * sum(values) / core + 0.3 * values[core // 4])
    contexts = {}
    for start in range(len(support) - width + 1):
        end = start + width
        if cameras[start] != cameras[end - 1]:
            continue
        at = max(range(start, end - core + 1), key=strength.__getitem__)
        if strength[at] < MIN_HOLD:
            continue
        context = sum(support[start:end]) / width
        quality = 0.7 * strength[at] + 0.3 * context
        if at not in contexts or contexts[at][0] < quality:
            contexts[at] = quality, start
    for at, (quality, start) in contexts.items():
        yield start, at, quality, _palette(views[at:at + core]), core, "settled"


def _clear_endings(cameras, edges, views, width, fps, end_pieces):
    """A moving demonstration can be clearer than a stationary close-up.

    Only actual recording ends qualify, never an arbitrary Short boundary.
    Require sustained detail, a better framing than the preceding shot and
    a consistent palette. Do not assume that the last shot is a result.
    """
    if not views:
        return
    size = round(2.5 * fps)
    for first, end in _camera_ranges(cameras):
        if cameras[first] not in end_pieces or end - first < width:
            continue
        at = end - size
        recent = views[at:end]
        visibility = [v.exposure * v.framing * detail_weight(e)
                      for v, e in zip(recent, edges[at:end])]
        if min(visibility) < 0.65:
            continue
        previous = views[max(first, at - 2 * size):at]
        before = sum(v.exposure * v.framing for v in previous) / len(previous)
        clarity = sum(visibility) / size
        if clarity < before + 0.2:
            continue
        colors = _palette(recent)
        agreement = min(_overlap(colors, frame.colors) or 0.0 for frame in recent)
        if agreement >= 0.55:
            yield end - width, at, clarity * agreement, colors, size, "reframed_ending"


def select_pair(samples, edges: list[int], views: list[View], active: int,
                reserved: int, fps: float, end_pieces: set[int]) -> tuple[Pair | None, dict]:
    """Compare actual action/result pairs instead of fixing the action first.

    All indices refer to the original non-overlapping Short window. Never
    present an earlier setup as the answer. Color agreement only supports
    continuity; the downstream independent reviewer still verifies the edit.
    """
    cameras = [piece for piece, _, _ in samples]
    motion = [delta for _, _, delta in samples]
    energy, support = [], []
    for start, end in _camera_ranges(cameras):
        values = motion[start:end]
        steady = steady_evidence(values, edges[start:end])
        for i in range(start, end):
            light = views[i].exposure if views else 1.0
            detail = detail_weight(edges[i])
            energy.append(min(motion[i], 32.0) * detail * light)
            framing = views[i].framing if views else 1.0
            support.append(steady[i - start] * light * framing)

    actions = _actions(cameras, energy, active)
    core = min(reserved, max(1, round(CORE_SECONDS * fps)))
    holds = list(_holds(cameras, support, views, reserved, core))
    holds.extend(_clear_endings(cameras, edges, views, reserved, fps, end_pieces))
    audit = {"actions_considered": len(actions), "steady_cores": len(holds),
             "pairs_compared": 0, "color_conflicts": 0}
    best = None
    for energy_sum, start in actions:
        stop = start + active
        action_colors = _palette(views[start:stop])
        for quiet, at, strength, colors, size, kind in holds:
            if quiet < stop:
                continue
            audit["pairs_compared"] += 1
            match = _overlap(action_colors, colors)
            same = cameras[start] == cameras[quiet]
            if not same and match is not None and match < 0.15:
                audit["color_conflicts"] += 1
                continue
            # A matching later view may be a better result than the same
            # recording. Never give another camera a bonus just for being last.
            continuity = 1.0
            if same:
                gap = (quiet - stop) / fps
                continuity += 0.25 / (1 + gap / 90.0)
            if match is not None:
                continuity *= 0.75 + 0.5 * match
            score = 0.4 * energy_sum / actions[0][0] + 0.6 * strength * continuity
            if best is None or score > best.score:
                best = Pair(start, quiet, at, size, strength, match, score, kind)
    return best, audit


def _camera_ranges(cameras):
    begin = 0
    for j in range(1, len(cameras)):
        if cameras[j] != cameras[j - 1]:
            yield begin, j
            begin = j
    yield begin, len(cameras)
