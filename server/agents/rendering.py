"""
Rendering Agent.

A deterministic service with zero creative authority. It compiles the typed
EditPlan into a RenderSpec, projects that onto manifest.json (the interface the
existing stages read), and runs the UNMODIFIED pipeline:

    build_video.py cut  ->  build_video.py join  ->  extras.master_stage

Every one of those runs on the bounded media pool, never inside the graph node.

Its one real decision is which segments may be reused. That is not a rename of
`good_video()`: the existing cache is keyed on the file path, so after a
revision that changes segment 1's in/out points it would happily serve the
stale render. Correct reuse needs a content key, which is computed here and
enforced before `cut` runs.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import time
from pathlib import Path

from .artifacts import (Animation, Artifact, Cost, Decision, EditPlan, Music,
                        RenderResult, RenderSpec, RenderTechnical,
                        SegmentRenderInfo)
from .base import Agent, AgentContext
from .tools import render_tools as RT
from .tools import verify_tools as VT
from .tools.pipeline_bridge import adapter_mod
from .trace import TraceSpan


@contextlib.contextmanager
def _outputs_root(build_dir: str):
    """Point the existing adapter at this job's outputs root.

    `extras.master_stage` resolves its own paths through `adapter.build_dir`,
    which reads adapter's module-level OUTPUTS. Tests and alternate roots need
    that to follow the job rather than the process-wide default, and this is
    the least invasive way to do it - adapter.py itself is not touched.
    """
    parent = Path(build_dir).resolve().parent
    previous = adapter_mod.OUTPUTS
    adapter_mod.OUTPUTS = parent
    try:
        yield
    finally:
        adapter_mod.OUTPUTS = previous




def _title_card(spec, target):
    """Burn the short opening question into the already framed shot, once."""
    import subprocess
    import tempfile
    from PIL import Image, ImageDraw, ImageFont
    from .branding import font

    width, height = spec.canvas
    size = round(min(width, height) * 0.075)
    face = font()
    if not face:
        raise RuntimeError("No title font available")
    text = spec.hook_text
    while size >= 12:
        style = ImageFont.truetype(face, size)
        x0, y0, x1, y1 = style.getbbox(text)
        if x1 - x0 < width * 0.84:
            break
        size -= 2
    else:
        raise ValueError("Opening title exceeds safe width")
    inset = round(size * 0.36)
    w = x1 - x0 + inset * 2
    h = y1 - y0 + inset * 2
    left = (width - w) // 2
    top = round(height * (0.82 if width >= height else 0.14)) - h // 2
    title = Image.new("RGBA", (width, height))
    pen = ImageDraw.Draw(title)
    pen.rounded_rectangle((left, top, left+w, top+h), radius=round(size*0.18),
                          fill=(12, 20, 34, 237))
    pen.rounded_rectangle((left, top, left+max(4, size//7), top+h),
                          radius=3, fill="#FFCF22")
    pen.text((left+inset-x0, top+inset-y0), text, font=style, fill="#FFDC54")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        layer = Path(tmp) / "question.png"
        output = Path(tmp) / "intro.mp4"
        title.save(layer)
        subprocess.run([
            os.environ.get("AT_FFMPEG", "ffmpeg"), "-nostdin", "-v", "error",
            "-i", str(target), "-i", str(layer), "-filter_complex_threads", "2",
            "-filter_complex", "[0:v][1:v]overlay=repeatlast=1:format=auto,format=yuv420p[v]",
            "-map", "[v]", "-map", "0:a?", "-c:a", "copy", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", str(spec.crf), str(output)
        ], timeout=90, capture_output=True, check=True)
        frames = VT.frame_count(str(output))
        if not frames or frames != VT.frame_count(str(target)):
            raise RuntimeError("Opening title changed frame count")
        os.replace(output, target)


class RenderingAgent(Agent):
    id = "rendering"
    produces = "RenderResult"
    uses_llm = False
    agency = "deterministic"

    def execute(self, ctx: AgentContext, span: TraceSpan, plan: EditPlan,
                attempt: int, revision: int = 0,
                edit_plan_id: str = "",
                music: Music | None = None,
                animation: Animation | None = None,
                stage_timeout_s: float | None = None
                ) -> Artifact[RenderResult]:
        started = time.time()
        job = ctx.job

        spec = RT.compile_render_spec(
            job_id=job.job_id, build_dir=job.build_dir, src_dir=job.src_dir,
            plan=plan, quality=job.settings.quality,
            xfade_duration=job.settings.transition_duration,
            framing=job.settings.framing,
            # the operator asking for no music beats any mood the agent chose
            title=job.settings.title,
            music=None if job.settings.music == "none" else music,
            # the graphics the Animation agent chose, if the job has any
            # assets for it to have chosen from
            animation=animation)
        inputs_hash = self.hash_inputs(spec.model_dump(mode="json"))

        # ---- projection: typed plan -> the interface ffmpeg reads ---------
        span.tool("render.project_manifest", segments=len(spec.segments))
        RT.project_manifest(spec)

        # ---- cache: what may honestly be reused --------------------------
        reused, stale = RT.invalidate_stale(spec)
        span.tool("render.plan_cache", reused=reused, invalidated=stale)
        span.cache(len(reused))
        ctx.emit("cache: %d segment(s) reused (%s), %d re-rendering (%s)"
                 % (len(reused), reused or "-", len(stale), stale or "-"))

        decisions = [Decision(
            what="Segment cache",
            chose=f"{len(reused)} reused, {len(stale)} re-rendered",
            why=("a segment is reused only when its rendered file exists, "
                 "passes the pipeline's own good_video check, AND its stored "
                 "content key still matches the clip, in-point, out-point and "
                 "caption it is meant to represent; anything else is deleted "
                 "so the existing cut stage re-renders it"),
            decided_by="policy", confidence=1.0)]

        warnings: list[str] = []

        # ---- the existing render path, on the pool -----------------------
        seg_started = time.time()
        span.tool("pipeline.cut", stage="cut", env=spec.env_overrides())
        rc, out = ctx.pool.run(RT.run_cut, spec, ctx.emit,
                               pool=ctx.pool, timeout_s=stage_timeout_s)
        if rc != 0:
            raise RuntimeError(f"cut failed (exit {rc}): {out[-500:]}")
        hook_applied = False
        if spec.visual_hook:
            from . import creative_hook
            import subprocess
            try:
                if 1 not in reused:
                    target = Path(spec.build_dir) / "parts" / "p01.mp4"
                    ctx.pool.run(creative_hook.render, spec, target)
                hook_applied = True
                span.tool("render.visual_hook", text=spec.visual_hook.text,
                          reused=1 in reused)
            except (OSError, ValueError, KeyError, ImportError, RuntimeError,
                    subprocess.SubprocessError) as exc:
                # Do not silently deliver a different opening than the one reviewed.
                RT._key_path(Path(spec.build_dir), 1).unlink(missing_ok=True)
                raise RuntimeError("Could not render the verified opening") from exc
        if RT.question_card(spec) and 1 not in reused:
            target = Path(spec.build_dir) / "parts" / "p01.mp4"
            ctx.pool.run(_title_card, spec, target)
            span.tool("render.question_card", shot=1)
        RT.write_cache_keys(spec)
        if spec.visual_hook and not hook_applied:
            # A fallback is not a successful hook cache entry.
            RT._key_path(Path(spec.build_dir), 1).unlink(missing_ok=True)
        seg_wall = round(time.time() - seg_started, 2)

        span.tool("pipeline.join", stage="join", cuts=len(spec.segments) - 1)
        rc, out = ctx.pool.run(RT.run_join, spec, ctx.emit,
                               pool=ctx.pool, timeout_s=stage_timeout_s)
        if rc != 0:
            raise RuntimeError(f"join failed (exit {rc}): {out[-500:]}")

        # ---- the score, through the pipeline's own music stage ----------
        # Must sit between join and master: music_stage measures _joined.mp4
        # and writes _audio.json, which master_stage reads back. Skipping it
        # is what made every agent-built video silent.
        span.tool("extras.music_stage", stage="music",
                  music_source=spec.music_source, mood=spec.mood,
                  keep_audio=spec.keep_audio)
        composition = None
        reply = None
        provider = os.getenv("AT_MUSIC_PROVIDER", "").strip().lower()
        if (music and spec.music_source == "generate" and provider == "claude-midi"
                and ctx.llm.available()):
            from .tools import composer as midi_composer
            try:
                _, marks = RT._cut_shape(spec)
                composition, reply = midi_composer.request(
                    ctx.llm, spec, music, marks, ctx.emit, span)
            except (ValueError, TypeError, AttributeError, OSError) as exc:
                span.note(f"No usable MIDI composition: {type(exc).__name__}")
        with _outputs_root(job.build_dir):
            args = (music,) if composition is None else (music, composition)
            audio = ctx.pool.run(RT.run_music, job.job_id, spec, ctx.emit, *args)
        track = (audio or {}).get("track")
        score_plan = (audio or {}).get("score_plan") or {}
        composer = None
        if (provider == "claude-midi" and spec.music_source == "generate"
                and not (score_plan.get("provider") == "claude-midi"
                         and score_plan.get("engine"))):
            warnings.append("Claude music unavailable for this cut; the "
                            "built-in score was used instead")
            ctx.emit("warning: " + warnings[-1])
        if score_plan.get("provider") == "claude-midi":
            composer = "Claude MIDI / " + score_plan["engine"]
            span.tool("music.midi", engine=score_plan["engine"],
                      lead=score_plan["lead"], cues=score_plan["cues"],
                      bpm=score_plan["bpm"])
        elif score_plan.get("provider") == "lyria" and not score_plan.get("error"):
            composer = score_plan.get("model") or "lyria"
            span.tool("music.lyria", model=composer, bpm=score_plan.get("bpm"),
                      key=score_plan.get("key"),
                      plain_prompt=score_plan.get("plain_prompt"),
                      cached=bool(score_plan.get("cached")))
        elif score_plan.get("bpm"):
            composer = "code (bgm_stdlib)"
            span.tool("score.compose", style=score_plan["style"],
                      bpm=score_plan["bpm"], root_midi=score_plan["root_midi"],
                      seed=score_plan["seed"])
        elif score_plan.get("error"):
            span.note(f"the agent's score could not be rendered "
                      f"({score_plan['error']}); the mood-only engine ran")
        if (score_plan.get("ai_attempt") or {}).get("error"):
            span.note("the AI-composed track was not used ("
                      f"{score_plan['ai_attempt']['error']}); the "
                      "code-composed score ran instead")
        decisions.append(Decision(
            what="Audio bed",
            chose=(f"{spec.music_source}"
                   + (f" / {spec.mood}" if spec.mood else "")
                   + (f", composed by {composer}" if composer else "")
                   + f", keep_audio={spec.keep_audio}"),
            why=("compiled from the Music artifact, whose mood is the same "
                 "closed vocabulary extras.MOODS implements; keep_audio is "
                 "not an agent decision and follows the app's own default"
                 if music is not None else
                 "no Music artifact for this job, so the renderer takes the "
                 "silent-mux path it has always taken"),
            decided_by="policy", confidence=1.0))
        if spec.music_source != "none" and not track:
            warnings.append("music stage produced no track; the master will "
                            "be muxed silent")

        span.tool("extras.master_stage", stage="master")
        with _outputs_root(job.build_dir):
            meta = ctx.pool.run(RT.run_master, job.job_id, spec, ctx.emit)

        canonical = meta.get("path") or ""
        if not canonical or not Path(canonical).exists():
            raise RuntimeError("master stage reported no output file on disk")

        # ---- archive this attempt ----------------------------------------
        # master_stage always writes the same filename, so without this the
        # next attempt overwrites this one and the critic loses the ability to
        # compare two renders - or to ship attempt 1 when attempt 2 is worse.
        attempts_dir = Path(job.build_dir) / "attempts"
        attempts_dir.mkdir(parents=True, exist_ok=True)
        archived = attempts_dir / f"attempt_{attempt:02d}.mp4"
        shutil.copy2(canonical, archived)
        video_path = str(archived)
        span.tool("render.archive_attempt", attempt=attempt,
                  path=archived.name)

        # ---- what was actually produced ----------------------------------
        probe = VT.probe_final(video_path)

        # master_stage counts frames with extras.frame_count, which cannot
        # read a rotated (vertical) render: ffprobe appends an empty CSV
        # field and the count comes back None. extras.py is protected, so
        # recount here with the tolerant reader rather than record a verified
        # file as unverified. Horizontal renders already had a count and keep
        # it untouched.
        frames = meta.get("frames")
        frames_ok = bool(meta.get("frames_ok"))
        expected = meta.get("frames_expected")
        if frames is None:
            frames = VT.frame_count(video_path)
            if frames is not None:
                span.note(f"frame count recovered by re-reading the file "
                          f"({frames}); the master stage could not parse it")
                frames_ok = (expected is None) or (frames >= int(expected) * 0.98)

        technical = RenderTechnical(
            duration=probe["duration"],
            frames=frames,
            frames_expected=expected,
            frames_ok=frames_ok,
            width=probe["width"], height=probe["height"], fps=probe["fps"],
            video_codec=probe["video_codec"], audio_codec=probe["audio_codec"],
            size=probe["size"], lufs=meta.get("lufs"),
            black_frames=bool(meta.get("black_frames")),
        )
        span.tool("verify.probe_final", duration=probe["duration"],
                  resolution=f"{probe['width']}x{probe['height']}")

        seg_info = [
            SegmentRenderInfo(
                index=s.index,
                path=str(Path(job.build_dir) / "parts" / f"p{s.index:02d}.mp4"),
                cache_hit=s.index in reused,
                rendered=s.index in stale,
                wall_s=0.0 if s.index in reused else seg_wall / max(len(stale), 1),
            )
            for s in spec.segments
        ]

        result = RenderResult(
            attempt=attempt, video_path=video_path, visual_hook_applied=hook_applied,
            canonical_path=canonical,
            thumbnail_path=(str(Path(job.build_dir) / meta["thumbnail"])
                            if meta.get("thumbnail") else None),
            technical=technical, segments=seg_info,
            music_source=spec.music_source, mood=spec.mood,
            keep_audio=spec.keep_audio, audio_track=track,
            beat_error_s=(score_plan.get("beat_error_s") if track and
                          len(spec.segments) > 1 and not score_plan.get("error") else None),
            wall_s=round(time.time() - started, 2), warnings=warnings)

        ctx.emit("rendered attempt %d: %s  %.2fs  %sx%s  frames=%s"
                 % (attempt, Path(video_path).name, technical.duration,
                    technical.width, technical.height, technical.frames))

        return self.wrap(ctx, result, revision=revision,
                         inputs_hash=inputs_hash, span=span,
                         decisions=decisions, confidence=1.0,
                         cost=Cost(wall_s=result.wall_s,
                                   tokens_in=reply.tokens_in if reply else 0,
                                   tokens_out=reply.tokens_out if reply else 0,
                                   usd=reply.usd if reply else 0.0))


__all__ = ["RenderingAgent"]
