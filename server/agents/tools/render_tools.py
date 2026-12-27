"""
Render tools.

The existing render path is used UNMODIFIED:

    pipeline/build_video.py cut    -> parts/pNN.mp4   (fit_filter, drawtext)
    pipeline/build_video.py join   -> _joined.mp4     (xfade chain)
    server/extras.py master_stage  -> final mp4       (mux, loudnorm, thumb,
                                                       frame-count verify)

No filtergraph is built here and no LLM output ever reaches ffmpeg as a
string. The typed RenderSpec is PROJECTED into manifest.json immediately before
`cut` runs, because that is the interface the existing stages read. The
projection is one-way and disposable; the artifact remains the source of truth.

THE CACHE CORRECTNESS PROBLEM THIS FILE SOLVES
----------------------------------------------
`stage_cut` skips any segment whose `parts/pNN.mp4` passes `good_video()`. That
caching is what makes a revision cheap - but it is keyed on the FILE PATH, and
the path is just the segment index. After a revision that changes segment 1's
in/out points while keeping two segments, `parts/p01.mp4` still exists and
still probes fine, so the stale render would be silently reused and the
revision would appear to do nothing.

So a content key is written beside each part. Before `cut` runs, any part whose
key no longer matches its segment is deleted, which makes `good_video()` fail
for exactly the segments that genuinely changed and pass for the ones that did
not. `_joined.mp4` is dropped whenever anything changed, because `stage_join`
has its own skip-if-duration-matches guard and two different edits can share a
total duration.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..artifacts import (Animation, ClipAnalysisSet, EditPlan, Music,
                         RenderSpec,
                         SegmentRenderSpec, content_hash)
from .analysis_tools import read_manifest, run_pipeline_stage
from .pipeline_bridge import adapter_mod, build_video, extras_mod

# Bump when the cut stage changes what a plain part looks like.
RENDER_PARTS_VERSION = "parts-v2-center-edges"


# ------------------------------------------------------------- compiling

def compile_render_spec(job_id: str, build_dir: str, src_dir: str,
                        plan: EditPlan, quality: str = "high",
                        xfade_duration: float = 0.4,
                        framing: str = "fill",
                        title: str = "ALPHA_TITANS",
                        music: Music | None = None,
                        keep_audio: str = "none",
                        animation: "Animation | None" = None) -> RenderSpec:
    """EditPlan -> RenderSpec. Deterministic; never authored by a model.

    The transition list comes from the plan when the Transition agent chose
    one, and falls back to a plain `fade` per cut when it did not - which is
    what every plan made before that agent existed carries, so old jobs and
    resumed checkpoints behave exactly as they did.

    The names are safe by the time they arrive twice over: `Transition.kind`
    is a closed literal, and `EditPlan.xfade_list` re-filters against the
    renderer's vocabulary on the way in. Nothing else may set it.

    Length is not forced to match `n_cuts`. build_video indexes the list
    cyclically - `XFADES[(i - 1) % len(XFADES)]` - so a shorter sequence
    repeats and a longer one is simply not reached, both of which are
    harmless. Padding or truncating here would invent a choice nobody made.

    AUDIO
    -----
    The Music artifact supplies `mood` only. `Music.mood` is the same closed
    literal as `extras.MOODS`, asserted by a parity test, so the mood that
    reaches `generate_music` is always one the engine implements.

    No Music artifact means `music_source="none"` - the silent mux the agent
    renderer used unconditionally before this, so a resumed checkpoint or a
    job built before the Music agent existed renders exactly as it did.

    `keep_audio` is NOT derived from any artifact, because no artifact
    decides it: Music describes the score, not the footage's own audio. It
    defaults to "none" - score only - which is the classic UI's own default
    (`frontend/app.js`), so an agent build and a UI build treat the footage
    audio the same way.
    """
    def part_key(segment):
        if segment.index == 1 and question_card(plan):
            return content_hash(["question-card-v1", segment.cache_key(), plan.canvas,
                                 plan.hook_text, quality, framing])
        if not plan.visual_hook or segment.index != 1:
            if segment.detail_move:
                from . import look_tools as look
                return content_hash([segment.cache_key(), "frame-safe-v4", plan.canvas,
                                     framing, quality,
                                     look._on("AT_DETAIL_CAMERA"), look._on("AT_ZOOM"),
                                     look._on("AT_CINEMA_LIGHT"), look._on("AT_LOOK")])
            if plan.canvas[1] > plan.canvas[0] and segment.orientation == "horizontal":
                return content_hash(["portrait-envelope-v1", segment.cache_key(),
                                     plan.canvas, framing, quality, "looked at:" in segment.reason])
            # The quality preset, framing and renderer version change the
            # pixels too; without them a re-render in the same build folder
            # reused parts cut under the old settings.
            return content_hash([RENDER_PARTS_VERSION, segment.cache_key(), quality, framing])
        from ..creative_hook import VERSION
        return content_hash([VERSION, plan.canvas, framing, quality, plan.visual_hook.model_dump(),
                             [s.cache_key() for s in plan.segments]])

    n_cuts = max(len(plan.segments) - 1, 1)
    by_segment = _overlays_by_segment(plan, animation)
    return RenderSpec(
        job_id=job_id,
        build_dir=str(build_dir),
        src_dir=str(src_dir),
        canvas=plan.canvas,
        crf=int(adapter_mod.QUALITY.get(quality, 18)),
        preset="fast",
        fps=30,
        xfade_duration=float(xfade_duration),
        framing=framing if framing in ("fill", "fit") else "fill",
        xfade_list=list(plan.xfade_list) or ["fade"] * n_cuts,
        title=title,
        hook_text=plan.hook_text, visual_hook=plan.visual_hook,
        music_source="generate" if music is not None else "none",
        mood=music.mood if music is not None else None,
        keep_audio=keep_audio,
        segments=[
            SegmentRenderSpec(
                index=s.index, clip_id=s.clip_id, start=s.start, end=s.end,
                duration=s.duration, caption=s.caption,
                orientation=s.orientation, cache_key=part_key(s),
                subject_crop=None if framing == "fit" else s.subject_crop,
                beat_index=s.beat_index,
                detail_move=None if framing == "fit" else s.detail_move,
                reason=s.reason or "",
                overlays=by_segment.get(s.index, []),
            )
            for s in plan.segments
        ],
    )


# ------------------------------------------------------------ projection

def _overlays_by_segment(plan: EditPlan,
                         animation: "Animation | None") -> dict:
    """Resolve each beat's graphic onto the segments cut from that clip.

    The Animation agent names a BEAT. A beat can become more than one
    segment - a clip used twice is two moments of the same beat - so the
    placement applies to every segment cut from that beat's clip. The
    mapping is done here, from the plan, because the plan is the only
    thing that knows which segment came from where; asking the model for
    a segment index would be asking it to know the edit before the edit
    exists.
    """
    if animation is None:
        return {}
    wanted = [d for d in (animation.directions or []) if d.overlay]
    if not wanted:
        return {}
    # ONE graphic per shot.
    #
    # The Animation agent caps how many BEATS may carry one, but a beat
    # becomes every segment cut from its clip - so two capped directions
    # over a clip used twice produced four placements, two of them
    # stacked on the same shot. Observed as `overlays on [1, 1, 2, 2]`:
    # a chevron and a step badge sharing one frame, neither readable.
    #
    # And ONE shot per graphic. It used to go on every segment cut from the
    # beat's clip, so a video cut from a single clip carried the same
    # graphic on every shot, start to finish, at the same spot (observed:
    # corner brackets over all six shots of job 8915e4a5b6c1). A segment
    # does not record its beat, so graphics for one clip are dealt out in
    # story order: the first goes on that clip's first shot, the second on
    # its second, and a graphic with no shot left goes nowhere.
    out: dict[int, list] = {}
    taken: dict[str, int] = {}
    for d in sorted(wanted, key=lambda d: (d.beat_index, d.index)):
        if any(s.beat_index is not None for s in plan.segments):
            match = next((s for s in plan.segments if s.clip_id == d.clip_id
                          and s.beat_index == d.beat_index and s.index not in out), None)
            if match is not None:
                out[match.index] = [d.overlay]
            continue
        shots = [s.index for s in plan.segments if s.clip_id == d.clip_id]
        n = taken.get(d.clip_id, 0)
        while n < len(shots) and shots[n] in out:
            n += 1
        if n < len(shots):
            out[shots[n]] = [d.overlay]
        taken[d.clip_id] = n + 1
    return out


def question_card(spec):
    return bool(not spec.visual_hook and spec.segments and spec.hook_text.endswith("?")
                and spec.segments[0].caption == spec.hook_text
                and len(spec.hook_text) <= 34 and spec.segments[0].duration >= 1.5)


def project_manifest(spec: RenderSpec) -> dict:
    """Write the compatibility projection the existing stages read.

    Reads the manifest probe/measure already wrote (for `src`, `canvas`, the
    measured clip rows) and replaces only the `segments` block. Everything the
    existing pipeline expects is present; nothing it does not expect is added.
    """
    build_dir = Path(spec.build_dir)
    m = read_manifest(str(build_dir))
    if not m:
        raise RuntimeError("no manifest to project onto - probe has not run")

    m["canvas"] = list(spec.canvas)
    m["segments"] = [
        {
            "clip": s.clip_id,
            "start": round(s.start, 2),
            "end": round(s.end, 2),
            "duration": round(s.duration, 2),
            "score": 0.0,
            # `build_video.fit_filter` reads this ONE field to decide how to
            # place the clip: equal to the canvas means crop-to-fill, any
            # other value means blur-pad. So "fill" is expressed by telling
            # the stage the segment already matches the canvas - which is
            # exactly what it is being asked to treat it as. The true
            # orientation is untouched on `SegmentRenderSpec`, which is what
            # every artifact and the critic read.
            #
            # Without this, one vertical clip among landscape ones rendered
            # as a narrow strip with blurred bars while the rest filled the
            # frame, and the finished video did not read as one piece.
            "orientation": (spec.canvas_orientation if spec.framing == "fill"
                            and s.beat_index is None and "looked at:" not in s.reason
                            else s.orientation),
            **({"crop": list(s.subject_crop)} if s.subject_crop else {}),
            **({"detail_move": s.detail_move.model_dump()} if s.detail_move else {}),
            # a looked-at window must render as looked at: no time-lapse
            # stretching it into footage nobody checked
            **({"checked": True} if s.beat_index is not None or
               "looked at:" in s.reason else {}),
            "slowmo": False,
            "mean_ydif": 0.0,
            "reason": s.reason or "from the typed EditPlan",
            "index": s.index,
            "caption": s.caption,
        }
        for s in spec.segments
    ]
    m["_projected_from"] = "EditPlan"      # so nobody mistakes this for truth
    m["hook_text"] = spec.hook_text
    if spec.visual_hook:
        m["segments"][0]["checked"] = True
    # the Video Editor's finish: a measured grade on every shot and, in a
    # long video, a time-lapse on a few middle shots (same slot length)
    from . import look_tools as _look
    try:
        m["_finish"] = _look.finish(
            m, long_form=spec.canvas_orientation == "horizontal")
    except Exception as exc:                                # noqa: BLE001
        m["_finish"] = {"error": f"{type(exc).__name__}: {exc}"}
    if any(s.get("index") == _look.GLIMPSE_INDEX for s in m["segments"]):
        # the glimpse is re-cut every render: it follows the current reveal
        (build_dir / "parts" / f"p{_look.GLIMPSE_INDEX:02d}.mp4").unlink(
            missing_ok=True)
    build_video.save(str(build_dir), m)

    # one caption per manifest segment, in order: stage_cut zips them by
    # position, and the finish may have put the opening glimpse first
    caps = [s.get("caption") or "" for s in m["segments"]]
    if question_card(spec):
        caps[0] = ""
    (build_dir / "captions.json").write_text(json.dumps(caps, indent=2))

    # Graphics, beside the captions and in the same semantic shape: an
    # asset name, a segment and a word for where and how long. No pixel
    # and no second crosses this boundary - `build_video` computes both
    # from the canvas and the segment's own measured duration.
    rows = [
        {"segment_index": s.index, "asset": ov.asset, "anchor": ov.anchor,
         "scale_pct": ov.scale_pct, "hold": ov.hold}
        for s in spec.segments for ov in s.overlays
    ]
    target = build_dir / "overlays.json"
    if rows:
        target.write_text(json.dumps(rows, indent=2))
    elif target.exists():
        # a re-render after the overlays were removed must not keep them
        target.unlink()
    return m


# ----------------------------------------------------------- cache logic

def _key_path(build_dir: Path, index: int) -> Path:
    return build_dir / "parts" / f"p{index:02d}.key"


def _part_path(build_dir: Path, index: int) -> Path:
    return build_dir / "parts" / f"p{index:02d}.mp4"


def plan_cache(spec: RenderSpec) -> dict[int, bool]:
    """Which segments can legitimately be reused? Does not mutate anything.

    A segment is a cache hit only when the rendered file exists, passes the
    pipeline's own `good_video` check, AND its stored content key matches the
    segment it is supposed to represent.
    """
    build_dir = Path(spec.build_dir)
    hits: dict[int, bool] = {}
    for s in spec.segments:
        part, key = _part_path(build_dir, s.index), _key_path(build_dir, s.index)
        ok = part.exists() and build_video.good_video(str(part))
        if ok and key.exists():
            try:
                ok = key.read_text().strip() == s.cache_key
            except OSError:
                ok = False
        elif ok:
            ok = False          # rendered by something that left no key
        hits[s.index] = ok
    return hits


def invalidate_stale(spec: RenderSpec) -> tuple[list[int], list[int]]:
    """Delete parts that no longer match their segment.

    Returns (reused_indices, invalidated_indices). Drops `_joined.mp4` when
    anything was invalidated, because stage_join's own skip check compares
    total duration only and two different cuts can total the same.
    """
    build_dir = Path(spec.build_dir)
    (build_dir / "parts").mkdir(parents=True, exist_ok=True)
    hits = plan_cache(spec)

    reused = [i for i, ok in hits.items() if ok]
    stale = [i for i, ok in hits.items() if not ok]

    for idx in stale:
        _part_path(build_dir, idx).unlink(missing_ok=True)
        _key_path(build_dir, idx).unlink(missing_ok=True)

    if stale:
        (build_dir / "_joined.mp4").unlink(missing_ok=True)
    return sorted(reused), sorted(stale)


def write_cache_keys(spec: RenderSpec) -> None:
    """Stamp each rendered part with the content it represents."""
    build_dir = Path(spec.build_dir)
    for s in spec.segments:
        part = _part_path(build_dir, s.index)
        if part.exists():
            _key_path(build_dir, s.index).write_text(s.cache_key)


# -------------------------------------------------------------- stages

def run_cut(spec: RenderSpec, on_line=None, *, pool=None,
            timeout_s: float | None = None) -> tuple[int, str]:
    return run_pipeline_stage("cut", spec.build_dir,
                              env_overrides=spec.env_overrides(),
                              on_line=on_line, pool=pool,
                              job_id=spec.job_id, timeout_s=timeout_s)


def run_join(spec: RenderSpec, on_line=None, *, pool=None,
             timeout_s: float | None = None) -> tuple[int, str]:
    return run_pipeline_stage("join", spec.build_dir,
                              env_overrides=spec.env_overrides(),
                              on_line=on_line, pool=pool,
                              job_id=spec.job_id, timeout_s=timeout_s)


def _cut_shape(spec: RenderSpec) -> tuple[float, list[float]]:
    """How long the cut runs, and where its joins fall.

    Each crossfade overlaps its neighbours, so the finished length is the
    sum of the segments less one overlap per join - the same arithmetic
    that makes a 30-second brief arrive as 28.4 seconds of video.
    """
    durs = [sg.duration for sg in spec.segments]
    total = sum(durs) - max(0, len(durs) - 1) * spec.xfade_duration
    marks, t = [], 0.0
    for d in durs[:-1]:
        t += d - spec.xfade_duration
        marks.append(round(t, 3))
    return max(0.1, round(total, 3)), marks


def _cut_frames(spec: RenderSpec, most: int = 3) -> list[bytes]:
    """A frame from the first, middle and last shots of the cut, as the
    viewer will see them, so the music can be written to what the video
    shows. Empty when anything is missing; the music is then written from
    words alone."""
    from . import shot_check as _sc
    try:
        src = Path(read_manifest(str(spec.build_dir)).get("src") or "")
    except Exception:                                       # noqa: BLE001
        return []
    segs = list(spec.segments)
    if not segs or not str(src) or not src.is_dir():
        return []
    canvas = tuple(spec.canvas)
    out = []
    for i in sorted({0, len(segs) // 2, len(segs) - 1})[:most]:
        sg = segs[i]
        fill = (spec.framing == "fill"
                and (sg.orientation == "vertical") != (canvas[1] > canvas[0]))
        f = _sc.frame_jpeg(src / sg.clip_id, (sg.start + sg.end) / 2,
                           canvas, fill)
        if f:
            out.append(f)
    return out


def run_music(job_id: str, spec: RenderSpec, on_line=None,
              music: "Music | None" = None, composition=None) -> dict:
    """Stage 7, via the EXISTING extras.music_stage. No second audio engine.

    Must run after `join` and before `master`: `music_stage` measures
    `_joined.mp4` for the post-speed duration and the rescaled transition
    marks, then writes `_audio.json`, which `master_stage` reads back.

    The settings it is given are compiled from the Music artifact by
    `RenderSpec.audio_settings()`. With `music_source="none"` this is a
    no-op that records a silent plan, which is exactly what a job with no
    Music artifact should get.

    THE SCORE THE AGENT ACTUALLY ASKED FOR
    --------------------------------------
    `extras.MOODS` maps a mood to `--style lofi` or `--style bright` and
    nothing else, so seven moods produced two scores and the same mood
    produced a byte-identical wav every time - while the Music agent had
    decided a tempo, an energy arc, an instrumentation and a per-beat
    section plan that reached nothing.

    So when there is a Music artifact to read, the score is rendered here
    first, from all of it, and handed to `music_stage` down the path it
    already has for an operator's own track. `prepare_track` still does
    the fitting, `master_stage` still does the mix, and no protected file
    changes. Claude MIDI requires its own score. For other providers the settings are left
    exactly as they were and the mood-only engine runs, so this can make
    the music better and cannot make the build silent.
    """
    settings = {
        "quality": _quality_for_crf(spec.crf),
        "title": spec.title,
        "speed": "normal",
        **spec.audio_settings(),
    }
    emit = on_line or (lambda _l: None)
    plan: dict = {}
    if music is not None and settings.get("music_source") == "generate":
        from . import score_tools as _score
        duration, marks = _cut_shape(spec)
        track = None
        import os as _os
        from . import music_library as _lib
        provider = _os.getenv("AT_MUSIC_PROVIDER", "").strip().lower()
        claude_mode = provider == "claude-midi" or composition is not None
        if composition is not None:
            from . import composer
            try:
                track, plan = composer.render(composition, spec.build_dir,
                                              duration, marks, emit)
            except Exception as exc:                        # noqa: BLE001
                track, plan = None, {"provider": "claude-midi",
                                     "error": f"render failed ({type(exc).__name__})"}
            if not track or not Path(track).is_file():
                track = None
        if claude_mode and track is None:
            # Claude could not score this cut (outage, credit, unusable
            # reply). A whole day's video must not fail for it, and a
            # licensed track is never the stand-in: the built-in score
            # below is used, and the miss is reported, not hidden.
            emit("no Claude score for this cut; the built-in score is used")
            plan = {"provider": "claude-midi", "error": plan.get("error")
                    if plan else "no Claude score"}
        # Other providers keep their original fallback chain.
        if (track is None and not claude_mode
                and (_os.environ.get("AT_MUSIC_LIBRARY") or "on").lower() != "off"):
            try:
                track, lib_plan = _lib.build(
                    getattr(music, "mood", None) or "lofi", duration,
                    job_id, Path(spec.build_dir) / "_library_score.wav",
                    on_line=emit)
            except Exception as exc:                        # noqa: BLE001
                track, lib_plan = None, {"provider": "library",
                                         "why": type(exc).__name__}
            if track is not None:
                plan = lib_plan
        from . import ai_music as _ai
        if track is None and not claude_mode and _ai.enabled():
            track, ai_plan = _ai.compose(music, job_id, spec.build_dir,
                                         duration, marks, on_line=emit,
                                         images=_cut_frames(spec))
            plan = ai_plan
        if track is None:
            track, code_plan = _score.compose(
                music, job_id, Path(spec.build_dir) / "_agent_score.wav",
                duration, marks, on_line=emit)
            if plan.get("provider"):
                code_plan["ai_attempt"] = plan    # why the AI track is absent
            plan = code_plan
        if track is not None:
            # brick clicks, whooshes at the joins and a reveal hit, mixed
            # into the score so the protected stages still fit and level it
            from . import sfx_tools as _sfx
            try:
                src = Path(read_manifest(str(spec.build_dir)).get("src") or "")
            except Exception:                               # noqa: BLE001
                src = None
            # the opening title lands about a quarter second in (it slides
            # and fades in over 0.35s): the clank marks that moment
            titled = bool(spec.visual_hook) or question_card(spec)
            track, sfx_plan = _sfx.apply(
                Path(track), spec.segments, spec.xfade_duration,
                src if src and str(src) not in ("", ".") else None,
                on_line=emit, title_at=0.25 if titled else None)
            plan = {**plan, "sfx": sfx_plan}
            settings["music_source"] = "upload"
            settings["music_file"] = str(track)

    out = extras_mod.music_stage(job_id, settings, emit)
    if plan:
        # carried back so the trace can account for the score; a piece of
        # music nobody can explain is no better than a random one
        out = {**(out or {}), "score_plan": plan}
    return out


def run_master(job_id: str, spec: RenderSpec, on_line=None) -> dict:
    """Mux, loudness-normalise, thumbnail and VERIFY, via existing extras.py.

    The audio settings come from the spec, which compiled them from the
    Music artifact. They were literal `"none"`s here until 2026-10-02, which
    meant `master_stage` always took its silent-mux path and every
    agent-built video shipped as digital silence regardless of what the
    Music agent had decided. `music_stage` has normally already written
    `_audio.json` by this point; passing the same settings keeps the two
    stages reading one decision rather than two.
    """
    settings = {
        "quality": _quality_for_crf(spec.crf),
        "title": spec.title,
        "speed": "normal",
        **spec.audio_settings(),
    }
    return extras_mod.master_stage(job_id, settings, on_line or (lambda _l: None))


def _quality_for_crf(crf: int) -> str:
    for name, value in adapter_mod.QUALITY.items():
        if value == crf:
            return name
    return "high"


__all__ = ["compile_render_spec", "project_manifest", "plan_cache",
           "invalidate_stale", "write_cache_keys", "run_cut", "run_join",
           "run_music", "run_master"]
