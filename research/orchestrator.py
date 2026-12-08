"""The research orchestrator: eight analysts as steps of one workflow.

They are steps, not separate agents: each reads only the layer below it,
writes only its own tables, and returns its checks. After the last step of
a layer, that layer's checker runs; when it fails, nothing after it runs.

An analyst that is not built yet is listed and skipped, never faked. The
run log (analysis_runs) says which ran, which were skipped and why.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from typing import Callable

from . import checks as C

LAYERS = ("raw", "measured", "insight")


@dataclass(frozen=True)
class Analyst:
    number: int
    name: str
    layer: str                  # the last layer it writes to
    writes: tuple[str, ...]
    consumers: tuple[str, ...]  # production roles that read its findings


ANALYSTS = (
    Analyst(1, "Channel Researcher", "raw",
            ("raw_fetch_runs", "raw_channels", "raw_videos",
             "raw_video_metrics", "raw_thumbnails", "raw_transcripts"),
            ("Growth Strategist",)),
    Analyst(2, "Video Performance Analyst", "measured",
            ("measured_performance",),
            ("Creative Director", "Growth Strategist")),
    Analyst(3, "Hook Analyst", "insight", ("insight_hooks",),
            ("Creative Director", "Footage Analyst", "Video Editor")),
    Analyst(4, "Visual Storytelling Analyst", "insight",
            ("raw_media", "measured_visual", "insight_visual_patterns"),
            ("Footage Analyst", "Video Editor")),
    Analyst(5, "Audio Analyst", "insight",
            ("measured_audio", "insight_audio_patterns"),
            ("Audio Designer",)),
    Analyst(6, "Thumbnail and Title Analyst", "insight",
            ("measured_thumbnail", "insight_titles_thumbs"),
            ("Branding Designer", "Growth Strategist")),
    Analyst(7, "Comment and Audience Analyst", "insight",
            ("raw_comments", "insight_audience"),
            ("Creative Director", "Growth Strategist")),
    Analyst(8, "Viral Pattern Detector", "insight", ("insight_patterns",),
            ("Creative Director", "Video Editor", "Audio Designer",
             "Branding Designer", "Growth Strategist")),
)

# Step = (analyst number, callable(db) -> list of checks). Filled in as
# each analyst is built; until then the analyst is skipped.
StepFn = Callable[[object], list]


def run(db, steps: dict[int, StepFn] | None = None, *, emit=print,
        stop_after: str | None = None) -> dict:
    """Run every analyst that has a step, layer by layer, with checkers."""
    steps = steps or {}
    run_id = uuid.uuid4().hex[:10]
    log: list[dict] = []

    def record(layer, who, checks, started, skipped=False):
        ok = all(c["ok"] for c in checks)
        db.execute("INSERT INTO analysis_runs VALUES (?,?,?,?,?,?,?,?)",
                   (run_id, layer, who, started, time.time(),
                    None if skipped else int(ok), None, json.dumps(checks)))
        db.commit()
        log.append({"layer": layer, "who": who, "ok": ok,
                    "skipped": skipped, "checks": checks})
        tag = "skip" if skipped else ("ok" if ok else "STOP")
        emit(f"[{tag}] {layer:<8} {who}")
        for c in checks:
            emit(f"       {'pass' if c['ok'] else 'FAIL'}  {c['name']}: "
                 f"{c['detail']}")
        return ok

    for layer in LAYERS:
        for a in (a for a in ANALYSTS if a.layer == layer):
            started = time.time()
            fn = steps.get(a.number)
            if fn is None:
                record(layer, a.name, [C.check("built", True,
                                               "not built yet")],
                       started, skipped=True)
                continue
            if not record(layer, a.name, fn(db), started):
                return {"run_id": run_id, "ok": False, "log": log}
        if not record(layer, f"{layer} checker", C.LAYER_CHECKS[layer](db),
                      time.time()):
            return {"run_id": run_id, "ok": False, "log": log}
        if layer == stop_after:
            break
    return {"run_id": run_id, "ok": True, "log": log}


__all__ = ["ANALYSTS", "Analyst", "LAYERS", "run"]
