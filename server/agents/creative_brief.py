"""
The Creative Director's deliverable: one creative brief + editing blueprint.

The brief (PDF, Agent 2) asks for "a complete creative brief and editing
blueprint": what is being built, the story, how it opens and ends, how
curiosity is built, the format and the visual style - then the blueprint the
editor follows. All of that is already decided inside the run by Content
Strategy, Story, Animation and the Editing Director, but spread over four
artifacts. This module gathers them into one document a person can read.

It writes, it does not decide: every line is copied from an artifact the run
stored, and a section the run did not produce says so instead of being
invented.

    creative_brief.md / creative_brief.json   in the job's build folder
"""

from __future__ import annotations

import json
from pathlib import Path

BRIEF_MD = "creative_brief.md"
BRIEF_JSON = "creative_brief.json"

# The PDF's storyline, mapped onto the Story agent's beat roles.
PDF_SEQUENCE = (
    ("Opening", "a glimpse of the finished model", ("hook",)),
    ("Introduction", "the unbuilt pieces", ("setup", "context")),
    ("Building", "the most interesting stages", ("develop", "progress")),
    ("Challenge", "a difficult or interesting moment", ("tension", "turn")),
    ("Final reveal", "the completed build", ("payoff", "reveal", "climax")),
    ("Ending", "ask viewers to subscribe", ("ending", "cta", "outro")),
)

# When Story has no shot-level beats (it could not see the footage) it still
# writes its outline as text: these are the fields that stand in, per
# sequence. The Challenge has no outline field of its own.
OUTLINE_FIELD = {"Opening": "hook", "Introduction": "setup",
                 "Building": "progression", "Final reveal": "payoff",
                 "Ending": "ending"}
END_CARD = "end card: 'Subscribe for the next build'"


def _payload(store, job_id: str, kind: str, cls):
    try:
        a = store.get(job_id, kind, cls)
    except Exception:                                    # noqa: BLE001
        return None
    return a.payload.model_dump(mode="json") if a else None


def gather(job_id: str, build_dir) -> dict:
    from .artifacts import Animation, ContentStrategy, EditPlan, Story, RenderResult
    from .store import shared_store
    build = Path(build_dir)
    store = shared_store(outputs=build.parent)
    strat = _payload(store, job_id, "ContentStrategy", ContentStrategy) or {}
    story = _payload(store, job_id, "Story", Story) or {}
    anim = _payload(store, job_id, "Animation", Animation) or {}
    plan = _payload(store, job_id, "EditPlan", EditPlan) or {}
    render = _payload(store, job_id, "RenderResult", RenderResult) or {}
    # When an earlier attempt wins, document the selected plan, not the last.
    if (build / "checkpoints.db").is_file():
        from .compat import _graph_status
        state = _graph_status(job_id, build)
        for kind, cls, key in (("EditPlan", EditPlan, "edit_plan_id"),
                               ("RenderResult", RenderResult, "render_id")):
            if state.get(key):
                selected = next((a for a in store.all_revisions(job_id, kind, cls)
                                 if a.artifact_id == state[key]), None)
                if selected and kind == "EditPlan":
                    plan = selected.payload.model_dump(mode="json")
                elif selected:
                    render = selected.payload.model_dump(mode="json")
    finish = {}
    try:
        finish = json.loads((build / "manifest.json").read_text(
            encoding="utf-8")).get("_finish") or {}
    except (OSError, ValueError):
        pass

    beats = story.get("beats") or []
    segs = plan.get("segments") or []
    mapped = any(s.get("beat_index") is not None for s in segs)
    if mapped:
        lookup = {(b.get("clip_id"), b.get("index")): b for b in beats}
        beats = [lookup[k] for k in ((s.get("clip_id"), s.get("beat_index"))
                                    for s in segs) if k in lookup]
    by_role: dict[str, list[dict]] = {}
    for b in beats:
        by_role.setdefault(str(b.get("role") or "develop"), []).append(b)
    sequence = []
    for name, pdf_says, roles in PDF_SEQUENCE:
        hit = [b for r in roles for b in by_role.get(r, [])]
        sequence.append({
            "sequence": name, "pdf": pdf_says,
            "ours": "; ".join(b.get("narrative") or b.get("why") or ""
                              for b in hit if b.get("narrative")
                              or b.get("why")) or None,
            "beats": [b.get("index") for b in hit]})
    if not story:
        sequence = [dict(s, ours=None) for s in sequence]
    # no beats for a sequence: use Story's written outline, marked as such
    for s in sequence:
        text = (story.get(OUTLINE_FIELD.get(s["sequence"], "")) or "").strip()
        if not mapped and not s["ours"] and text:
            s["ours"] = f"{text} (story outline, not tied to a shot)"
            s["from_outline"] = True
    # the ending is always ours: the end card asks to subscribe
    for s in sequence:
        if s["sequence"] == "Ending" and END_CARD not in (s["ours"] or ""):
            s["ours"] = f"{s['ours']}; {END_CARD}" if s["ours"] else END_CARD

    hook = strat.get("hook") or {}
    opening = plan.get("hook_text") or story.get("hook") or hook.get("description")
    pair = plan.get("visual_hook")
    if render.get("visual_hook_applied") and pair:
        opening = " → ".join(f"{pair[k]['upper']} {pair[k]['lower']}"
                             for k in ("setup", "reveal"))
        sequence[0]["ours"] = opening
    return {
        "job_id": job_id,
        "what_is_built": strat.get("central_topic") or story.get("logline"),
        "story": story.get("logline"),
        "angle": strat.get("core_angle"),
        "audience": strat.get("audience"),
        "format": (f"{len(beats)}-beat build story"
                   + (" (opens on the result)" if by_role.get("hook") else "")
                   if beats else
                   "build story, outline only (no shot-by-shot beats)"
                   if any(s.get("from_outline") for s in sequence) else None),
        "start": opening,
        "finish": ((beats[-1].get("narrative") if beats else None) if mapped
                   else story.get("payoff") or story.get("ending")),
        "curiosity": strat.get("engagement_strategy")
        or story.get("progression"),
        "pacing": strat.get("pacing"),
        "visual_style": anim.get("visual_style"),
        "sequence": sequence,
        "blueprint": [{
            "n": s.get("index"), "clip": s.get("clip_id"),
            "from": round(float(s.get("start") or 0), 1),
            "to": round(float(s.get("end") or 0), 1),
            "caption": s.get("caption") or "",
            "why": s.get("reason") or ""} for s in segs],
        "target_s": plan.get("target_seconds"),
        "total_s": plan.get("total_duration"),
        "opening_rationale": plan.get("opening_rationale"),
        "finishing": {k: finish.get(k) for k in ("timelapse", "zoom")
                      if finish.get(k)},
        "missing": [k for k, v in (("ContentStrategy", strat),
                                   ("Story", story), ("Animation", anim),
                                   ("EditPlan", plan)) if not v],
    }


def _md(b: dict) -> str:
    def v(x):
        return x if x not in (None, "", []) else "_not produced by this run_"
    out = [f"# Creative brief: {b['job_id']}", ""]
    if b["missing"]:
        out += [f"> Not produced by this run: {', '.join(b['missing'])}.", ""]
    out += ["## The idea",
            f"- **What is being built:** {v(b['what_is_built'])}",
            f"- **The story:** {v(b['story'])}",
            f"- **Angle:** {v(b['angle'])}",
            f"- **Audience:** {v(b['audience'])}",
            f"- **Format:** {v(b['format'])}, pacing {v(b['pacing'])}",
            f"- **How it starts:** {v(b['start'])}",
            f"- **How it finishes:** {v(b['finish'])}",
            f"- **Curiosity and suspense:** {v(b['curiosity'])}",
            f"- **Visual style:** {v(b['visual_style'])}", "",
            "## Storyline", "", "| Sequence | Brief asks for | This video |",
            "|---|---|---|"]
    for s in b["sequence"]:
        out.append(f"| {s['sequence']} | {s['pdf']} | "
                   f"{(s['ours'] or '-').replace('|', '/')} |")
    out += ["", "## Editing blueprint",
            f"Target {v(b['target_s'])}s, cut {v(b['total_s'])}s. "
            f"Opening: {v(b['opening_rationale'])}", "",
            "| # | Clip | From | To | Caption | Why |", "|---|---|---|---|---|---|"]
    for r in b["blueprint"]:
        out.append(f"| {r['n']} | {r['clip']} | {r['from']} | {r['to']} | "
                   f"{r['caption'].replace('|', '/')} | "
                   f"{r['why'][:90].replace('|', '/')} |")
    if b["finishing"]:
        out += ["", "## Finishing",
                *(f"- {k}: {json.dumps(val)[:300]}"
                  for k, val in b["finishing"].items())]
    return "\n".join(out) + "\n"


def write_brief(job_id: str, build_dir) -> Path:
    build = Path(build_dir)
    b = gather(job_id, build)
    (build / BRIEF_JSON).write_text(json.dumps(b, indent=2), encoding="utf-8")
    p = build / BRIEF_MD
    p.write_text(_md(b), encoding="utf-8")
    return p


__all__ = ["BRIEF_MD", "OUTLINE_FIELD", "PDF_SEQUENCE", "gather", "write_brief"]
