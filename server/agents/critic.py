"""
Critic / QA Agent.

The critic decodes the render and checks its technical properties. The
creative score combines measured opening motion, available visual review
scores and a planned beat-grid alignment estimate. Missing measurements
never earn points. An incomplete requested review requires a human.
"""

from __future__ import annotations

import time

from .artifacts import (Artifact, ClipAnalysisSet, Cost, CreativeCheck,
                        CriticResult, Decision, EditPlan, RenderResult,
                        RevisionRequest, TechnicalCheck, VisualReview)
from . import playbook as PB
from .base import Agent, AgentContext
from .tools import verify_tools as VT
from .trace import TraceSpan

DEFAULT_PASS_THRESHOLD = 80.0
WEIGHTS = {"progression": 20, "shots_show_subject": 20, "pace": 15,
           "music_sync": 15, "first_3s_hook": 10, "continuity": 10,
           "variety": 5, "payoff": 5, "model_visible": 10}


# Opening cap applied by a hook revision. Long openings on flat footage are the
# common failure; 8s leaves room for a real shot while forcing a tighter start.
HOOK_OPENING_CAP_S = 8.0


# Loudness. ebur128 reports its floor (about -70) for digital silence, and
# the master stage normalises a real bed to -14 (two passes plus a check),
# so the two are nowhere near each other and the floor does not need to be tight.
TARGET_LUFS = -14.0
LUFS_TOLERANCE = 1.0
SILENCE_LUFS = -50.0


class CriticAgent(Agent):
    id = "critic"
    produces = "CriticResult"
    uses_llm = False           # Phase 1: measurement only. Phase 5 adds vision.
    agency = "deterministic"

    def execute(self, ctx: AgentContext, span: TraceSpan,
                render: RenderResult, plan: EditPlan,
                clip_set: ClipAnalysisSet, attempt: int,
                revision_count: int, max_revisions: int,
                previous: CriticResult | None = None,
                previously_tried: list[dict] | None = None,
                pass_threshold: float = DEFAULT_PASS_THRESHOLD,
                revision: int = 0,
                render_id: str = "",
                visual: VisualReview | None = None
                ) -> tuple[Artifact[CriticResult], RevisionRequest | None]:
        started = time.time()
        path = render.video_path
        measurements_only = (visual is not None and not visual.reviewed and
                             visual.summary.startswith("not reviewed: switched off"))
        if measurements_only and pass_threshold == DEFAULT_PASS_THRESHOLD:
            # The explicit review-off workflow uses the original motion scale,
            # on which a typical opening scores 70. This is not creative QA.
            pass_threshold = 65.0
        inputs_hash = self.hash_inputs(
            "critic-v2-local-repair", path, attempt, pass_threshold,
            visual.model_dump(mode="json") if visual else None)

        technical = self._technical(ctx, span, path, plan, render)
        creative, profile = self._creative(ctx, span, path)
        shots = self._shots(visual)
        if shots is not None:
            creative.append(shots)
            for dim in ("progression", "pace", "continuity", "variety", "payoff",
                        "model_visible"):
                if dim in visual.ratings:
                    creative.append(CreativeCheck(
                        dimension=dim, score=visual.ratings[dim], confidence=0.65,
                        evidence=("Share of the model hidden behind hands or arms, "
                                  "from sampled frames" if dim == "model_visible" else
                                  "Visual estimate from sampled frames and shot durations")))
        if (not measurements_only and render.beat_error_s is not None
                and render.music_source == "generate"):
            creative.append(CreativeCheck(
                dimension="music_sync", confidence=0.7, routes_to="music",
                score=max(0, 100 - 400 * abs(render.beat_error_s)),
                evidence=f"Mean planned beat-to-cut error: {render.beat_error_s:.3f}s; "
                         "not a listening test"))
        short = self._short_length(plan, render)
        if short is not None:
            creative.append(short)
        weak = self._weak_windows(visual)
        mismatches = [s for s in visual.shots if s.caption_ok is False] if visual else []

        blocking = [t for t in technical
                    if not t.passed and t.severity == "blocking"]
        overall = self._overall(creative)
        fixes = self._story_fixes(visual, plan) if overall < pass_threshold else {}
        # A review can find a concrete flaw at exactly 4/10, or a poorly
        # visible joint, without failing the hard <4 / 60% obstruction gate.
        # Only ask for bounded repairs on a failing edit; never change the score.
        if (overall < pass_threshold and not weak and not blocking and not mismatches
                and not self._weak_opening(visual) and (plan.target_seconds or 0) >= 60
                and plan.canvas[0] > plan.canvas[1]):
            weak = self._repair_candidates(visual, plan)


        # A blocking technical failure short-circuits: there is no point
        # scoring the hook of a file with corrupt frames.
        if blocking:
            verdict = ("REVISE" if revision_count < max_revisions
                       else "ESCALATE")
            summary = ("blocking technical failure: "
                       + "; ".join(t.check for t in blocking))
        elif (visual is not None and not measurements_only
              and (not visual.reviewed or visual.attempt != attempt or
                   len(visual.shots) != len(plan.segments) or
                   {s.index for s in visual.shots} != {s.index for s in plan.segments})):
            verdict = "ESCALATE"
            summary = (f"Incomplete visual review: {len(visual.shots)}/"
                       f"{len(plan.segments)} shots; manual review required")
        elif weak and revision_count >= max_revisions:
            verdict = "ESCALATE"
            summary = f"{len(weak)} weak shot(s) remain; manual review required"
        elif mismatches:
            verdict = "REVISE" if revision_count < max_revisions else "ESCALATE"
            summary = ("Caption mismatch; correct the affected beats and re-check"
                       if verdict == "REVISE" else
                       "Caption mismatch persists; manual review required")
        elif (overall >= pass_threshold and weak
              and revision_count < max_revisions):
            verdict, summary = "REVISE", (
                "the score is %.1f, but the visual review found %d weak "
                "shot(s) that do not show the subject; they are re-cut from "
                "other moments" % (overall, len(weak)))
        elif overall >= pass_threshold:
            verdict, summary = "PASS", (
                "technical checks passed and the score is %.1f against a "
                "%.0f threshold" % (overall, pass_threshold)
            )
        elif revision_count >= max_revisions:
            verdict, summary = "ESCALATE", (
                "the score is still %.1f after %d revision(s); the maximum "
                "is %d, so this goes to a human rather than looping"
                % (overall, revision_count, max_revisions))
        elif (visual is not None and visual.reviewed and not weak
              and not fixes and not self._weak_opening(visual)):
            # Every shot passed the review and the opening is clear. The old
            # move here - "open on something livelier" - picks the opening by
            # motion alone, and in build footage motion is arms (13 Dec: the
            # Short fell from 63.6 to 58.1 doing it). Nothing is left that a
            # re-cut can fix, so a person decides.
            verdict, summary = "ESCALATE", (
                "the score is %.1f against a %.0f threshold, but every shot "
                "passed the visual review and the opening is clear: nothing "
                "is left to re-cut automatically" % (overall, pass_threshold))
        else:
            verdict, summary = "REVISE", (
                "the score is %.1f against a %.0f threshold"
                % (overall, pass_threshold))

        # A score nobody looked at must say so. On a real production Gemini
        # answered 503 for the whole run, the Visual Reviewer could not run,
        # and the verdict read "PASS 100" from measurements alone - as clean
        # as a run where every shot was seen. Switched off on purpose is a
        # choice, not a gap, and is not flagged.
        not_looked_at = None
        if (visual is not None and not visual.reviewed
                and "switched off" not in visual.summary):
            not_looked_at = (visual.summary.removeprefix("not reviewed: ")
                             or "the vision model gave no answer")
            summary += ("; NOT LOOKED AT - the Visual Reviewer could not run "
                        "(%s), so this score is from measurements only"
                        % not_looked_at)

        if measurements_only:
            summary += "; technical/motion mode only; visual review disabled"
        compared = None
        if previous is not None:
            delta = round(overall - previous.overall_score, 1)
            compared = {"previous_attempt": previous.attempt,
                        "previous_score": previous.overall_score,
                        "delta": delta, "better": delta > 0}
            span.note(f"attempt {attempt} vs {previous.attempt}: "
                      f"{delta:+.1f} points")

        result = CriticResult(
            attempt=attempt, verdict=verdict, overall_score=overall,
            pass_threshold=pass_threshold, technical=technical,
            creative=creative, compared_to_previous=compared,
            unreviewed_creative=True, summary=summary,
            not_looked_at=not_looked_at)

        request = None
        if verdict == "REVISE":
            opening = (self._weak_opening(visual)
                       if visual is not None and visual.reviewed else [])
            if opening and not blocking and not mismatches and not weak:
                # a looked-at opening that is unclear is re-cut by LOOKING
                # again (shot check, model visibility counted), never by
                # motion alone
                request = self._with_replacements(
                    None, attempt, opening, visual, previously_tried or [])
                request = request.model_copy(update={
                    "issue": ("the opening shot is not clear enough (%.0f/10, "
                              "model hidden %s): re-cut it from another moment"
                              % (opening[0]["score"],
                                 "unknown" if opening[0].get("blocked") is None
                                 else "%.0f%%" % opening[0]["blocked"]))})
            elif fixes and not blocking:
                # A vague continuity note alone led to an identical second cut.
                # Preserve the hook and reveal; request a different middle shot.
                if (not weak and not mismatches and
                        {"continuity", "variety", "progression"} & fixes["edit_feedback"].keys()):
                    middle = [s for s in visual.shots if 1 < s.index < len(plan.segments)]
                    if middle:
                        replace = min(middle, key=lambda s: (s.score, -(s.blocked or 0)))
                        weak = [{"index": replace.index, "clip_id": replace.clip_id,
                                 "start": replace.start, "end": replace.end,
                                 "score": replace.score}]
                request = RevisionRequest(
                    from_attempt=attempt, target_agent="editing_director",
                    issue="Improve the specific weak parts of the edit: " +
                          ", ".join(fixes["edit_feedback"]),
                    severity="high", constraints=fixes,
                    previously_tried=list(previously_tried or []))
            elif blocking or (overall < pass_threshold and not mismatches and not weak):
                request = self._revision_request(
                    attempt, creative, plan, clip_set, profile,
                    previously_tried or [])
            request = self._with_replacements(
                request, attempt, weak, visual, previously_tried or [])
            if mismatches:
                bad = {s.index for s in mismatches}
                omit = {s.beat_index for s in plan.segments if s.index in bad and s.beat_index}
                # the hook line is the director's, not a beat's caption: a
                # line the reviewer found untrue is not drawn again
                drop_hook = (1 in bad and bool(plan.visual_hook)) or bool(plan.hook_text) and any(
                    s.index in bad and s.caption == plan.hook_text
                    for s in plan.segments)
                for previous_try in previously_tried or []:
                    tried = previous_try.get("constraints") or {}
                    omit.update(tried.get("suppress_caption_beats", []))
                    drop_hook = drop_hook or bool(tried.get("drop_hook_text"))
                if request is None:
                    request = RevisionRequest(
                        from_attempt=attempt, target_agent="editing_director",
                        issue="Remove unsupported captions and re-check the selected action",
                        severity="high", previously_tried=list(previously_tried or []))
                request = request.model_copy(update={"constraints": {
                    **request.constraints, "suppress_caption_beats": sorted(omit),
                    "recheck_caption_shots": sorted(bad),
                    **({"drop_hook_text": True} if drop_hook else {})}})

        if request:
            # A subsequent pacing or framing revision must not restore a
            # rejected label, opening, or source window.
            carry = {}
            for old in previously_tried or []:
                old_constraints = old.get("constraints") or {}
                for key in ("drop_hook_text", "suppress_caption_beats", "replace_windows"):
                    if old_constraints.get(key):
                        carry[key] = old_constraints[key]
            request = request.model_copy(update={
                "constraints": {**carry, **request.constraints, **fixes}})
        decisions = [
            Decision(
                what="Verdict", chose=verdict, why=summary,
                decided_by="measurement",
                confidence=min((c.confidence for c in creative), default=1.0)),
            Decision(
                what="Technical checks",
                chose=f"{sum(1 for t in technical if t.passed)}/"
                      f"{len(technical)} passed",
                why="; ".join(f"{t.check}={t.value}" for t in technical),
                decided_by="measurement", confidence=1.0),
            Decision(
                what="Creative coverage",
                chose=f"{sum(c.measured for c in creative)} of 10 dimensions measured",
                why=("Measured: " + ", ".join(c.dimension for c in creative if c.measured)
                     + ". Frame sampling cannot verify sound design or full-motion effects."),
                decided_by="policy", confidence=1.0),
        ]
        if not_looked_at:
            decisions.append(Decision(
                what="Looked at", chose="no",
                why=("the Visual Reviewer could not run (%s); the verdict "
                     "rests on the technical checks and the measured hook "
                     "only" % not_looked_at),
                decided_by="fallback", confidence=1.0))
        if weak:
            decisions.append(Decision(
                what="Weak shots",
                chose=", ".join(f"#{w['index']} {w['clip_id']} "
                                f"{w['start']:.1f}-{w['end']:.1f}s"
                                for w in weak),
                why="Selected for replacement after the visual and sequence review",
                decided_by="llm", confidence=0.7))

        ctx.emit("critic: %s  score %.1f/%.0f  %s"
                 % (verdict, overall, pass_threshold, summary))
        for t in technical:
            ctx.emit("  [%s] %-16s %s" % ("ok" if t.passed else "FAIL",
                                          t.check, t.value))
        for c in creative:
            ctx.emit("  [%.0f] %-16s %s" % (c.score, c.dimension, c.evidence))

        art = self.wrap(ctx, result, revision=revision,
                        inputs_hash=inputs_hash, span=span,
                        decisions=decisions,
                        confidence=min((c.confidence for c in creative),
                                       default=1.0),
                        cost=Cost(wall_s=round(time.time() - started, 2)))
        return art, request

    # ----------------------------------------------------------- technical

    def _technical(self, ctx: AgentContext, span: TraceSpan, path: str,
                   plan: EditPlan, render: RenderResult) -> list[TechnicalCheck]:
        out: list[TechnicalCheck] = []

        span.tool("verify.probe_final", path=path)
        probe = ctx.pool.run(VT.probe_final, path)

        # --- decode validity (blocking) ---------------------------------
        span.tool("verify.decode_check")
        decode_ok, decode_err = ctx.pool.run(VT.decode_check, path)
        out.append(TechnicalCheck(
            check="decode_valid", value="clean" if decode_ok else decode_err,
            threshold="a full decode pass emits no errors", passed=decode_ok,
            severity="blocking", routes_to="rendering"))

        # --- frame count (blocking) -------------------------------------
        span.tool("verify.frame_count")
        frames = ctx.pool.run(VT.frame_count, path)
        expected = int(round(probe["duration"] * 30))
        frames_ok = frames is not None and abs(frames - expected) <= 2
        out.append(TechnicalCheck(
            check="frame_count", value=f"{frames} decoded vs {expected} expected",
            threshold="within 2 frames", passed=frames_ok,
            severity="blocking", routes_to="rendering"))

        # --- resolution (blocking) --------------------------------------
        want = tuple(plan.canvas)
        got = (probe["width"], probe["height"])
        out.append(TechnicalCheck(
            check="resolution", value=f"{got[0]}x{got[1]}",
            threshold=f"{want[0]}x{want[1]}", passed=got == want,
            severity="blocking", routes_to="rendering"))

        # --- fps ---------------------------------------------------------
        out.append(TechnicalCheck(
            check="fps", value=probe["fps"], threshold="30/1",
            passed=probe["fps"] == "30/1", severity="high",
            routes_to="rendering"))

        # --- duration ----------------------------------------------------
        drift = abs(probe["duration"] - plan.total_duration)
        out.append(TechnicalCheck(
            check="duration", value=f"{probe['duration']:.2f}s vs "
                                    f"{plan.total_duration:.2f}s planned",
            threshold="within 0.5s", passed=drift <= 0.5, severity="high",
            routes_to="editing_director"))

        # --- black frames (blocking) -------------------------------------
        span.tool("verify.black_frames")
        has_black, black_detail = ctx.pool.run(VT.black_frames, path)
        out.append(TechnicalCheck(
            check="black_frames", value=black_detail or "none",
            threshold="no run of 0.3s or longer", passed=not has_black,
            severity="blocking", routes_to="rendering"))

        # --- audio stream present ----------------------------------------
        out.append(TechnicalCheck(
            check="audio_stream", value=probe["audio_codec"] or "missing",
            threshold="an audio stream exists", passed=probe["has_audio"],
            severity="blocking", routes_to="rendering"))

        # --- loudness -----------------------------------------------------
        # Judged against what the render was ASKED for, which the
        # RenderResult now carries. A video muxed silent on purpose
        # (music_source="none", keep_audio="none") is correct and passes
        # informationally. A video that was supposed to carry a bed and came
        # out inaudible is a real defect, and until 2026-10-02 it scored
        # 100/100: this check returned passed=True unconditionally, so every
        # agent build shipped silent with the critic's blessing.
        span.tool("verify.loudness")
        lufs = render.technical.lufs
        if lufs is None:
            span.tool("verify.loudness", recomputed=True)
            lufs = ctx.pool.run(VT.loudness, path)

        wanted = render.wanted_audio
        silent = lufs is None or lufs <= SILENCE_LUFS
        span.tool("verify.loudness", wanted_audio=wanted, lufs=lufs,
                  silent=silent)
        if not wanted:
            out.append(TechnicalCheck(
                check="loudness",
                value=(f"{lufs} LUFS" if lufs is not None else "unmeasurable"),
                threshold="no bed was requested for this build, so loudness "
                          "is reported but not judged",
                passed=True, severity="low", routes_to="music"))
        elif silent:
            out.append(TechnicalCheck(
                check="loudness",
                value=(f"{lufs} LUFS - inaudible" if lufs is not None
                       else "unmeasurable"),
                threshold=(f"a bed was requested ({render.music_source}"
                           + (f"/{render.mood}" if render.mood else "")
                           + f", keep_audio={render.keep_audio}) so the "
                           f"track must measure above {SILENCE_LUFS} LUFS"),
                passed=False, severity="blocking", routes_to="music"))
        else:
            ok = abs(lufs - TARGET_LUFS) <= LUFS_TOLERANCE
            out.append(TechnicalCheck(
                check="loudness", value=f"{lufs} LUFS",
                threshold=f"{TARGET_LUFS} +/-{LUFS_TOLERANCE} LUFS",
                passed=True, severity="low", routes_to="music")
                if ok else TechnicalCheck(
                check="loudness", value=f"{lufs} LUFS",
                threshold=(f"{TARGET_LUFS} +/-{LUFS_TOLERANCE} LUFS; audible "
                           f"but off target, which the loudnorm pass should "
                           f"have corrected"),
                passed=True, severity="low", routes_to="music"))

        return out

    # ------------------------------------------------------------ creative

    def _creative(self, ctx: AgentContext, span: TraceSpan,
                  path: str) -> tuple[list[CreativeCheck], dict]:
        span.tool("verify.output_motion_profile", path=path, window_s=3.0)
        profile = ctx.pool.run(VT.output_motion_profile, path, 10.0, 3.0)
        score, evidence, confidence = VT.score_hook(profile)
        span.tool("verify.score_hook", score=score,
                  hook_mean=profile.get("hook_mean"),
                  overall_median=profile.get("overall_median"))

        return [CreativeCheck(
            dimension="first_3s_hook", score=score, evidence=evidence,
            confidence=confidence, severity="high",
            routes_to="editing_director",
            measured=bool(profile.get("measured")))], profile

    @staticmethod
    def _short_length(plan: EditPlan,
                      render: RenderResult) -> CreativeCheck | None:
        """A vertical video is a Short; the research playbook caps its
        length. None when there is no playbook or the video is horizontal.
        Every second over the cap costs 5 points."""
        pb = PB.load()
        w, h = plan.canvas
        if pb is None or h <= w:
            return None
        # the rendered file's own length; the plan's only if unprobed
        d = float(render.technical.duration or plan.total_duration)
        over = max(0.0, d - pb.short_max_s)
        return CreativeCheck(
            dimension="short_length",
            score=round(max(0.0, 100.0 - 5.0 * over), 1),
            evidence=(f"{d:.1f}s long; Shorts that did far better than "
                      f"normal on the channels studied ran about "
                      f"{pb.short_target_s:.0f}s, and the limit is "
                      f"{pb.short_max_s:.0f}s"),
            confidence=0.8, severity="medium" if over else "low",
            routes_to="editing_director", measured=True)

    @staticmethod
    def _shots(visual: VisualReview | None) -> CreativeCheck | None:
        """The Visual Reviewer's scores as a creative dimension, or None
        when nobody looked - never a made-up number."""
        if visual is None or not visual.reviewed or not visual.shots:
            return None
        score = round((visual.mean_score or 0.0) * 10, 1)
        return CreativeCheck(
            dimension="shots_show_subject", score=score,
            evidence=visual.summary, confidence=0.7, severity="high",
            routes_to="editing_director", measured=True)

    @staticmethod
    def _story_fixes(visual, plan):
        """A clear opener is not a reason to ignore poor pacing or continuity."""
        if not visual or not visual.reviewed:
            return {}
        guidance = {
            "progression": "Keep distinct assembly actions; show the change each makes.",
            "pace": "Cut idle holds. Use 2-3 second steps; keep each action legible.",
            "continuity": "Keep assembly in order. Do not jump back to an earlier state.",
            "variety": "Replace duplicate views with a different part being attached.",
            "payoff": "Finish on the clearest real outcome. Do not invent movement."
        }
        feedback = {key: message for key, message in guidance.items()
                    if visual.ratings.get(key, 100) < 70}
        if not feedback:
            return {}
        result = {"edit_feedback": feedback}
        if "pace" in feedback:
            result["step_cap_s"] = 3.0
        if "continuity" in feedback or "variety" in feedback:
            result["skip_padding"] = True
        if "payoff" in feedback and len(plan.segments) > 2:
            result["require_visible_result"] = True
        return result

    @staticmethod
    def _weak_opening(visual: VisualReview | None) -> list[dict]:
        """The first shot as a weak window when the review found it unclear:
        below 6/10, or 40% or more of the model hidden. [] otherwise. Hands
        at work on a model that can be seen are not a weak opening."""
        if visual is None or not visual.reviewed or not visual.shots:
            return []
        first = min(visual.shots, key=lambda s: s.index)
        if first.score >= 6 and (first.blocked is None or first.blocked < 40):
            return []
        return [{"index": first.index, "clip_id": first.clip_id,
                 "start": round(first.start, 2), "end": round(first.end, 2),
                 "score": first.score, "blocked": first.blocked}]

    @staticmethod
    def _repair_candidates(visual, plan):
        """Rank at most two evidenced interior defects, never an arbitrary shot."""
        if visual is None or not visual.reviewed:
            return []
        from .visual_review import BLOCKED_HEAVY, WEAK_BELOW
        protected = {1, len(plan.segments)}
        if plan.visual_hook:
            protected.update((plan.visual_hook.setup.shot, plan.visual_hook.reveal.shot))
        candidates = [s for s in visual.shots if s.index not in protected
                      and (s.score <= WEAK_BELOW or
                           (s.score < 7 and (s.blocked or 0) >= BLOCKED_HEAVY))]
        ranked = sorted(candidates, key=lambda s: (s.score, -(s.blocked or 0), s.index))
        return [{"index": s.index, "clip_id": s.clip_id, "start": s.start,
                 "end": s.end, "score": s.score} for s in ranked[:2]]

    @staticmethod
    def _weak_windows(visual: VisualReview | None) -> list[dict]:
        if visual is None or not visual.reviewed:
            return []
        weak = set(visual.weak)
        return [{"index": x.index, "clip_id": x.clip_id,
                 "start": round(x.start, 2), "end": round(x.end, 2),
                 "score": x.score}
                for x in visual.shots if x.index in weak]

    @staticmethod
    def _with_replacements(request: RevisionRequest | None, attempt: int,
                           weak: list[dict], visual: VisualReview | None,
                           previously_tried: list[dict]
                           ) -> RevisionRequest | None:
        """Add "do not use these moments again" to the revision.

        Windows rejected on EARLIER attempts are carried too, so a third
        cut cannot drift back to a shot the reviewer turned down in the
        first one."""
        if not weak:
            return request
        rejected = []
        for t in previously_tried:
            rejected += (t.get("constraints") or {}).get("replace_windows", [])
        rejected += [{k: w[k] for k in ("clip_id", "start", "end")}
                     for w in weak]
        seen, unique = set(), []
        for w in rejected:
            key = (w["clip_id"], round(float(w["start"]), 2),
                   round(float(w["end"]), 2))
            if key not in seen:
                seen.add(key)
                unique.append({"clip_id": key[0], "start": key[1],
                               "end": key[2]})
        issue = "replace the reviewed source windows for " + ", ".join(
            f"shot {w['index']} ({w['score']:.1f}/10)" for w in weak)
        if request is None:
            return RevisionRequest(
                from_attempt=attempt, target_agent="editing_director",
                issue=issue, severity="high",
                constraints={"replace_windows": unique},
                rationale=("re-cut those shots from other moments of the same "
                           "footage; never the rejected windows"),
                previously_tried=list(previously_tried))
        return request.model_copy(update={
            "issue": request.issue + "; " + issue,
            "constraints": dict(request.constraints,
                                replace_windows=unique)})

    @staticmethod
    def _overall(creative: list[CreativeCheck]) -> float:
        measured = [c for c in creative if c.measured]
        if not measured:
            return 0.0
        # A Short within the length budget earns no bonus for that alone.
        items = [c for c in measured if c.dimension != "short_length"]
        weight = sum(WEIGHTS.get(c.dimension, 1) for c in items)
        if not weight:
            return 0.0
        base = sum(c.score * WEIGHTS.get(c.dimension, 1) for c in items) / weight
        penalty = sum(100 - c.score for c in measured if c.dimension == "short_length")
        return round(max(0, base - penalty), 1)

    # ------------------------------------------------------------ revision

    def _revision_request(self, attempt: int, creative: list[CreativeCheck],
                          plan: EditPlan, clip_set: ClipAnalysisSet,
                          profile: dict,
                          previously_tried: list[dict]) -> RevisionRequest:
        """Turn a measured failure into machine-readable constraints.

        The constraints are expressed in the SOURCE motion domain, because that
        is what the EditingDirector's window search can actually act on. The
        floor is the median of the usable clips' own mean motion: "do not open
        on something quieter than your typical clip" is a bar the footage can
        be checked against, unlike a number carried over from the encoded
        output's scale.
        """
        hook = next((c for c in creative if c.dimension == "first_3s_hook"), None)
        motions = sorted(c.motion.mean_ydif for c in clip_set.usable_clips)
        median_source = motions[len(motions) // 2] if motions else 0.0

        present = {s.clip_id for s in plan.segments}
        liveliest = max(
            (c for c in clip_set.usable_clips if c.clip_id in present),
            key=lambda c: c.motion.mean_ydif, default=None)

        constraints: dict = {
            "opening_min_mean_ydif": round(median_source, 3),
            "opening_max_duration": HOOK_OPENING_CAP_S,
            "opening_must_be_liveliest": True,
        }
        if liveliest is not None and liveliest.clip_id != plan.opening_clip:
            constraints["opening_clip"] = liveliest.clip_id

        return RevisionRequest(
            from_attempt=attempt,
            target_agent="editing_director",
            issue=("the opening 3 seconds of the rendered file measure "
                   "%.2f mean motion against a whole-video median of %.2f "
                   "(ratio %.2f); the video opens quieter than it typically is"
                   % (profile.get("hook_mean", 0.0),
                      profile.get("overall_median", 0.0),
                      (profile.get("hook_mean", 0.0)
                       / profile["overall_median"])
                      if profile.get("overall_median") else 0.0)),
            severity="high",
            constraints=constraints,
            rationale=(hook.evidence if hook else "")
                      + "; re-plan so the cut opens on its liveliest available "
                        "material and does not linger there",
            previously_tried=list(previously_tried),
        )


__all__ = ["CriticAgent", "DEFAULT_PASS_THRESHOLD"]
