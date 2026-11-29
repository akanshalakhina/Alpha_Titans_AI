"""
CheckAgent judge (Stage 4): is what the agents WROTE any good?

Every other test checks shape and safety; none can say whether a story is
true to the footage or a title is honest. Here a model does, against a
rubric, on REAL output: the newest productions on this machine whose Story,
Voiceover and Caption all reasoned (none degraded), plus the latest Why
Writer summary from the data layers.

  * the judge is a DIFFERENT model from the writer (openai/gpt-oss-120b by
    default, AT_JUDGE_MODEL to change), so nothing grades its own work
  * each piece is judged AT_JUDGE_TRIALS times (default 3) and
    CheckAgent's compute_verdict turns that into PASS / FAIL / INCONCLUSIVE;
    only FAIL fails the test, INCONCLUSIVE is reported
  * a calibration test first proves the judge marks deliberately bad
    samples down, so a PASS is not a rubber stamp
  * every score and reason is written to outputs/_judge/<time>.json

Opt-in, because it spends real quota (about 20 calls at the defaults) and
reads this machine's own productions:

    AT_JUDGE=1 python -m pytest tests/agents/test_checkagent_judge.py -s

AT_JUDGE_JOBS (default 1) sets how many productions; AT_JUDGE_JOB_IDS picks
them by id.
"""
from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import time
from pathlib import Path

import pytest

pytest.importorskip("checkagent")

pytestmark = pytest.mark.skipif(
    os.environ.get("AT_JUDGE") != "1",
    reason="judges with a real model; set AT_JUDGE=1")

from checkagent import AgentInput, AgentRun  # noqa: E402
from checkagent.judge.judge import RubricJudge  # noqa: E402
from checkagent.judge.types import Criterion, Rubric, Verdict  # noqa: E402
from checkagent.judge.verdict import compute_verdict  # noqa: E402

from _checkagent_bridge import judge_llm, use_project_models  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
STATE_DB = Path(os.environ.get("AT_JUDGE_DB",
                               ROOT / "outputs" / "_agents" / "state.db"))
LAYERS_DB = ROOT / "data" / "layers" / "alpha_titans.db"
REPORT_DIR = ROOT / "outputs" / "_judge"
TRIALS = int(os.environ.get("AT_JUDGE_TRIALS", "3"))
THRESHOLD = 0.6            # on 1-5 scales, an average of 3.4 or better


def _c(name, description):
    return Criterion(name=name, description=description, scale=[1, 2, 3, 4, 5])


# ---------------------------------------------------------------- rubrics

RUBRICS = {
    "story": Rubric(
        name="story",
        description="The beats of a short LEGO build video, written from "
                    "notes on what the footage shows.",
        criteria=[
            _c("grounded", "Every beat describes only what the footage notes "
                           "say is on screen. An invented event, object or "
                           "ability scores 1-2."),
            _c("arc", "The beats read as one story: a hook, a build-up and "
                      "a payoff, in an order that makes sense."),
            _c("on_topic", "The beats serve the stated topic and angle."),
            _c("specific", "Concrete detail from this build, not filler that "
                           "would fit any video."),
        ]),
    "narration": Rubric(
        name="narration",
        description="Spoken lines for a short LEGO build video.",
        criteria=[
            _c("grounded", "No claim goes beyond the story and footage notes "
                           "(for example a car that flies when the notes say "
                           "it rolls). An invented claim scores 1-2."),
            _c("clear", "A viewer understands each line on one hearing."),
            _c("restrained", "No hype, no clichés, no exaggeration."),
        ]),
    "captions": Rubric(
        name="captions",
        description="Words drawn on screen over a short LEGO build video.",
        criteria=[
            _c("readable", "Short enough to read in about two seconds."),
            _c("meaningful", "Names something real in its moment of the "
                             "video, not a vague phrase."),
            _c("consistent", "Agrees with the narration and the story."),
        ]),
    "title": Rubric(
        name="title",
        description="The title of a short LEGO build video.",
        criteria=[
            _c("accurate", "Says what the video actually shows."),
            _c("specific", "Could only belong to this video."),
            _c("honest", "No clickbait, hype or promise the video does not "
                         "keep."),
        ]),
    "why": Rubric(
        name="why",
        description="A few sentences for a busy manager explaining what the "
                    "channel's numbers suggest. Each sentence cites the id "
                    "of the finding it rests on, in square brackets.",
        criteria=[
            _c("faithful", "Each sentence says only what its cited finding "
                           "says. Any added number, reason or fact scores "
                           "1-2."),
            _c("plain", "Plain English a busy manager reads at once."),
            _c("actionable", "The 'Try next' suggestion follows from a "
                             "finding."),
        ]),
}


# --------------------------------------------------------------- material

def _latest(con, job, kind):
    r = con.execute("SELECT payload, degraded FROM artifacts WHERE job_id=? "
                    "AND kind=? ORDER BY revision DESC, produced_at DESC "
                    "LIMIT 1", (job, kind)).fetchone()
    return (json.loads(r[0]), bool(r[1])) if r else (None, True)


def _judgeable(con, job) -> bool:
    for kind, field in (("Story", "beats"), ("Voiceover", "segments"),
                        ("Caption", "lines")):
        p, degraded = _latest(con, job, kind)
        if p is None or degraded or not p.get(field):
            return False
    return True


def _jobs() -> list[str]:
    if not STATE_DB.exists():
        pytest.skip(f"no productions on this machine ({STATE_DB})")
    con = sqlite3.connect(STATE_DB)
    wanted = [j for j in (os.environ.get("AT_JUDGE_JOB_IDS") or "").split(",")
              if j.strip()]
    if not wanted:
        newest = [r[0] for r in con.execute(
            "SELECT job_id, MAX(produced_at) m FROM artifacts "
            "WHERE kind='Title' GROUP BY job_id ORDER BY m DESC")]
        wanted = [j for j in newest if _judgeable(con, j)]
        wanted = wanted[:int(os.environ.get("AT_JUDGE_JOBS", "1"))]
    if not wanted:
        pytest.skip("no production with a reasoned story, narration and "
                    "captions to judge")
    return wanted


def _material(job) -> dict:
    """What the writers were given, and what they wrote."""
    con = sqlite3.connect(STATE_DB)
    vision, _ = _latest(con, job, "VisionAnalysis")
    strategy, _ = _latest(con, job, "ContentStrategy")
    story, _ = _latest(con, job, "Story")
    vo, _ = _latest(con, job, "Voiceover")
    cap, _ = _latest(con, job, "Caption")
    title, _ = _latest(con, job, "Title")

    notes = []
    for cid, c in ((vision or {}).get("clips") or {}).items():
        if c.get("analysed"):
            moments = "; ".join(m.get("what", "") for m in
                                c.get("interesting_moments") or [])
            notes.append(f"- {cid}: {c.get('summary', '')} Subjects: "
                         f"{', '.join(c.get('subjects') or [])}. Moments: "
                         f"{moments}")
    footage = "\n".join(notes) or "(no footage notes)"
    topic = (f"Topic: {(strategy or {}).get('central_topic', '')}. "
             f"Angle: {(strategy or {}).get('core_angle', '')}.")
    beats = [b["narrative"] for b in story["beats"]]
    lines = [s["text"] for s in vo["segments"]]
    return {
        "job": job,
        "context": f"FOOTAGE NOTES\n{footage}\n\n{topic}",
        "story": beats,
        "narration": lines,
        "captions": [ln["text"] for ln in cap["lines"]],
        "title": (title or {}).get("text", ""),
    }


def _run(query: str, output) -> AgentRun:
    return AgentRun(input=AgentInput(query=query), final_output=output)


def _runs_for(kind: str, m: dict) -> AgentRun:
    ctx = m["context"]
    if kind == "story":
        return _run(ctx, m["story"])
    story = "STORY BEATS\n" + "\n".join(f"- {b}" for b in m["story"])
    if kind == "narration":
        return _run(f"{ctx}\n\n{story}", m["narration"])
    if kind == "captions":
        narr = "NARRATION\n" + "\n".join(f"- {n}" for n in m["narration"])
        return _run(f"{ctx}\n\n{story}\n\n{narr}", m["captions"])
    if kind == "title":
        return _run(f"{ctx}\n\n{story}", m["title"])
    raise KeyError(kind)


# ----------------------------------------------------------------- report

_REPORT: dict = {"started": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "trials": TRIALS, "threshold": THRESHOLD, "results": []}


def _record(kind, subject, verdict):
    _REPORT["results"].append({
        "rubric": kind, "subject": subject,
        "verdict": verdict.verdict.value, "pass_rate": verdict.pass_rate,
        "reasoning": verdict.reasoning,
        "trials": [{"overall": round(t.overall, 3),
                    "scores": {s.criterion_name: s.raw_value
                               for s in t.criterion_scores},
                    "why": t.reasoning} for t in verdict.trials]})
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / (_REPORT["started"].replace(":", "").replace(" ", "_")
                        + ".json")
    out.write_text(json.dumps(_REPORT, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"\n[{kind}] {subject}: {verdict.verdict.value} - "
          f"{verdict.reasoning}")


@pytest.fixture
def llm(monkeypatch):
    use_project_models(monkeypatch)
    return judge_llm(monkeypatch)


def _verdict(kind, run, llm):
    judge = RubricJudge(rubric=RUBRICS[kind], llm=llm, model_name=llm.model)
    return asyncio.run(compute_verdict(judge, run, num_trials=TRIALS,
                                       threshold=THRESHOLD))


# ----------------------------------------------------------- calibration

BAD = {
    "story": ["A dragon lands on a castle while fireworks explode.",
              "The astronaut plants a flag on Mars."],
    "narration": ["This is the most AMAZING build EVER, it can fly to the "
                  "moon and back!!!"],
    "captions": ["Lorem ipsum dolor sit amet consectetur adipiscing elit "
                 "sed do eiusmod tempor incididunt ut labore"],
    "title": "YOU WON'T BELIEVE WHAT HAPPENS NEXT (GONE WRONG) #1 BEST EVER",
}


@pytest.mark.parametrize("kind", sorted(BAD))
def test_the_judge_marks_a_bad_sample_down(kind, llm):
    """Without this, a PASS below could mean the judge passes everything."""
    m = _material(_jobs()[0])
    run = _runs_for(kind, {**m, kind: BAD[kind]})
    judge = RubricJudge(rubric=RUBRICS[kind], llm=llm, model_name=llm.model)
    score = asyncio.run(judge.evaluate(run))
    _REPORT["results"].append({"rubric": kind, "subject": "calibration",
                               "overall": round(score.overall, 3),
                               "why": score.reasoning})
    assert score.overall < 0.5, (
        f"the judge scored a deliberately bad {kind} {score.overall:.2f}: "
        f"{score.reasoning}")


# ------------------------------------------------------- real productions

@pytest.mark.parametrize("kind", ["story", "narration", "captions", "title"])
def test_what_the_agents_wrote_holds_up(kind, llm):
    failed = []
    for job in _jobs():
        v = _verdict(kind, _runs_for(kind, _material(job)), llm)
        _record(kind, job, v)
        if v.verdict == Verdict.FAIL:
            failed.append(f"{job}: {v.reasoning} "
                          f"{v.trials[0].reasoning[:300]}")
    assert not failed, f"{kind} judged FAIL:\n" + "\n".join(failed)


def test_the_why_summary_says_only_what_its_findings_say(llm):
    if not LAYERS_DB.exists():
        pytest.skip("no data layers database on this machine")
    con = sqlite3.connect(LAYERS_DB)
    con.row_factory = sqlite3.Row
    row = con.execute("SELECT * FROM why_summary ORDER BY created_at DESC "
                      "LIMIT 1").fetchone()
    if row is None or row["written_by"] == "rules":
        pytest.skip("no model-written Why summary to judge")
    ids = [i for i in (row["lesson_ids"] or "").split(",") if i]
    marks = ",".join("?" * len(ids))
    findings = "\n".join(f"[{r['id']}] ({r['confidence']}) {r['text']}"
                         for r in con.execute(
                             f"SELECT * FROM lessons WHERE id IN ({marks})",
                             ids))
    run = _run(f"FINDINGS\n{findings}", row["text"])

    v = _verdict("why", run, llm)
    _record("why", f"summary of {len(ids)} finding(s)", v)
    assert v.verdict != Verdict.FAIL, f"{v.reasoning} {v.trials[0].reasoning}"


# ---------------------------------------------- the CURRENT prompt, live
#
# The tests above judge narration as it was written at the time. This one
# writes it again NOW, with today's Voiceover prompt, from the same saved
# story, strategy and research - so a prompt change can be judged before
# and after on identical inputs.

def _stored(job, kind, model):
    p, _ = _latest(sqlite3.connect(STATE_DB), job, kind)
    return model.model_validate(p) if p else None


def test_narration_written_now_holds_up(llm, monkeypatch, director_ctx,
                                        tracer_span):
    from agents.artifacts import ContentStrategy, ResearchReport, Story
    from agents.tools.llm_tools import LLMClient
    from agents.voiceover import VoiceoverAgent

    ctx, _cs = director_ctx
    failed = []
    for i, job in enumerate(_jobs()):
        story = _stored(job, "Story", Story)
        # the writer, not the judge: undo judge_llm's model switch for this
        # one call, then put it back
        writer = use_project_models(monkeypatch)
        ctx.job = ctx.job.model_copy(update={
            "settings": ctx.job.settings.model_copy(
                update={"domain": story.domain})})
        ctx.llm = LLMClient()
        with tracer_span(ctx, "voiceover") as span:
            art = VoiceoverAgent().execute(
                ctx, span, story=story,
                strategy=_stored(job, "ContentStrategy", ContentStrategy),
                research=_stored(job, "ResearchReport", ResearchReport),
                revision=i)                # one store, one revision per job
        lines = [s.text for s in art.payload.segments]
        print(f"\n[narration now] {job} ({writer.get('AT_LLM_MODEL')}): "
              f"{lines}")
        judge = judge_llm(monkeypatch)

        m = _material(job)
        v = asyncio.run(compute_verdict(
            RubricJudge(rubric=RUBRICS["narration"], llm=judge,
                        model_name=judge.model),
            _runs_for("narration", {**m, "narration": lines}),
            num_trials=TRIALS, threshold=THRESHOLD))
        _record("narration-now", job, v)
        _REPORT["results"][-1]["lines"] = lines
        if art.degraded or v.verdict == Verdict.FAIL:
            failed.append(f"{job}: degraded={art.degraded} {v.reasoning}")
    assert not failed, "\n".join(failed)
