"""Creative holds, end to end on real clips through the real pipeline.

The Creative Director's verdicts are scripted; everything else - probe,
measure, plan, cut, join, mux, the critic's inspection, packaging, the
posting plan and the cycle's per-item retry - is the real code.

Four guarantees:
1. render, visual review and critic use the SELECTED EditPlan, not the newest
2. a creatively held cut is never approved, not even by inheritance or force
3. a mixed package retries only its technically failed items
4. a creative hold never uses up a revision or an attempt
"""
import json
import shutil
from pathlib import Path
from unittest.mock import Mock

import pytest

from agents import creative_hook as creative
from agents import distribution, graph, package
from agents.artifacts import EditPlan, JobSettings, Publishing, RenderResult
from agents.runner import make_job, run_job
from conftest import llm_returning_plan

CALM, LIVELY = "01_calm.mp4", "02_lively.mp4"


def _job(root, calm_clip, lively_clip, job_id):
    src = root / "src"
    src.mkdir(parents=True, exist_ok=True)
    shutil.copy2(calm_clip, src / CALM)
    shutil.copy2(lively_clip, src / LIVELY)
    return make_job(src=src, job_id=job_id, root=root,
                    settings=JobSettings(orientation="horizontal",
                                         resolution="720p", quality="draft",
                                         target_seconds=10.0),
                    max_revisions=2)


def _store(job):
    from agents.store import store_for_build_dir
    return store_for_build_dir(job.build_dir)


@pytest.fixture
def scripted_director(monkeypatch):
    """Round 1 scores the first draft 72 (valid, but below 75): REWRITE.
    The rewrite drops the last shot; round 2 scores it 50 and it is HELD.
    The best valid draft is therefore the FIRST, not the newest."""
    monkeypatch.setenv("AT_CREATIVE_REVIEW", "on")
    monkeypatch.setenv("AT_VISUAL_HOOK", "off")
    monkeypatch.setenv("AT_TEMPORAL_ANALYSIS", "off")
    seen = []

    def review(ctx, span, clips, plan, story):
        seen.append(len(plan.segments))
        if len(seen) == 1:
            return {"decision": "REWRITE", "score": 72.0, "answer_shot": 1,
                    "issues": ["suspense"], "reason": "Opening is fair, payoff thin"}
        return {"decision": "REWRITE", "score": 50.0, "answer_shot": 1,
                "issues": ["hook"], "reason": "Static opening; question generic"}

    def rewrite(ctx, span, plan, clips, request, vision=None):
        shots = plan.segments[:-1] or plan.segments
        return plan.model_copy(update={"segments": shots,
                                       "hook_text": "A different question?"})

    monkeypatch.setattr(creative, "evidence_gate", lambda *a, **k: None)
    monkeypatch.setattr(creative, "review_draft", review)
    monkeypatch.setattr(creative, "compete", lambda *a, **k: (None, None))
    monkeypatch.setattr(creative, "picture_rewrite", rewrite)
    monkeypatch.setattr(creative, "adaptive_story", lambda *a, **k: None)
    monkeypatch.setattr(creative, "rewrite_request",
                        lambda plan, report, previous, attempt: Mock(
                            issue=report["reason"], constraints={}))
    return seen


def _run_held(agent_root, calm_clip, lively_clip, pool, job_id):
    job = _job(agent_root, calm_clip, lively_clip, job_id)
    llm = llm_returning_plan(
        [{"clip_id": LIVELY, "target_seconds": 4.0, "reason": "open strong"},
         {"clip_id": CALM, "target_seconds": 3.0, "reason": "settle"},
         {"clip_id": LIVELY, "target_seconds": 3.0, "reason": "payoff"}])
    return job, run_job(job, llm=llm, pool=pool)


# ------------------------------------------------- 1. the selected plan

@pytest.mark.slow
def test_render_review_and_critic_use_the_selected_plan_not_the_newest(
        agent_root, calm_clip, lively_clip, pool, scripted_director):
    job, final = _run_held(agent_root, calm_clip, lively_clip, pool, "hold-plan")
    store = _store(job)
    plans = store.all_revisions(job.job_id, "EditPlan", EditPlan)
    assert len(plans) >= 2, "the director wrote a first and a rewritten draft"
    newest, first = plans[-1], plans[0]
    assert len(newest.payload.segments) < len(first.payload.segments)

    held = final["creative_reviews"][-1]
    assert held["decision"] == "HOLD"
    assert held["review_only_plan"] == first.artifact_id
    assert final["edit_plan_id"] == first.artifact_id != newest.artifact_id
    assert final["render_plan_id"] == first.artifact_id
    row = final["history"][-1]
    assert row["edit_plan_id"] == first.artifact_id
    # the render really is the first draft: it has that plan's shots
    render = next(a for a in store.all_revisions(job.job_id, "RenderResult", RenderResult)
                  if a.artifact_id == row["render_id"])
    assert len(render.payload.segments) == len(first.payload.segments)


def test_a_missing_selected_plan_is_an_error_not_a_fallback():
    rt = Mock()
    rt.store.all_revisions.return_value = [Mock(artifact_id="plan-2")]
    with pytest.raises(RuntimeError, match="plan-1"):
        graph._pinned(rt, "job", "EditPlan", EditPlan, "plan-1")
    rt.store.get.return_value = "newest"
    assert graph._pinned(rt, "job", "EditPlan", EditPlan, None) == "newest"


# --------------------------------------------- 2. never approved when held

@pytest.mark.slow
def test_a_held_cut_is_rendered_for_review_and_never_ready(
        agent_root, calm_clip, lively_clip, pool, scripted_director):
    job, final = _run_held(agent_root, calm_clip, lively_clip, pool, "hold-ready")
    assert final["status"] == "escalated" and final["verdict"] == "ESCALATE"
    assert final["creative_hold"] and "private review" in final["error"]
    video = Path(final["history"][-1]["video"])
    assert video.exists() and video.read_bytes()[4:8] == b"ftyp"
    pub = _store(job).get(job.job_id, "Publishing", Publishing)
    assert pub is not None and pub.payload.status != "ready"
    assert final["history"][-1]["creative_hold"] is True


def test_no_approval_reaches_a_held_item(tmp_path):
    record = {"package_id": "p", "items": [
        {"job_id": "p-long", "kind": "long", "status": "skipped", "verdict": "HOLD",
         "video": str(tmp_path / "v.mp4"), "creative_reviews": [{"decision": "HOLD"}]},
        {"job_id": "p-s1", "kind": "short", "status": "done", "verdict": "PASS",
         "video": str(tmp_path / "s.mp4")}]}
    (tmp_path / "s.mp4").write_bytes(b"unchanged short")
    (tmp_path / "v.mp4").write_bytes(b"held long")
    record["items"][1]["video_sha256"] = distribution.media_digest(tmp_path / "s.mp4")
    # a plan written while the long video was still approved
    old = distribution.build_plan({**record, "items": [
        {**record["items"][0], "verdict": "PASS", "status": "done",
         "creative_reviews": []}, record["items"][1]]})
    for e in old["entries"]:
        e["status"], e["approved_by"] = "approved", "sir"
    (tmp_path / distribution.PLAN_JSON).write_text(json.dumps(old))

    distribution.write_plan(record, tmp_path)
    plan = json.loads((tmp_path / distribution.PLAN_JSON).read_text())
    held = [e for e in plan["entries"] if e["item"] == "p-long"]
    kept = [e for e in plan["entries"] if e["item"] == "p-s1"]
    assert held and all(e["status"] == distribution.HELD and not e["approved_by"]
                        for e in held), "an earlier approval was inherited"
    assert all(e["status"] == "approved" for e in kept)
    for force in (False, True):
        with pytest.raises(PermissionError, match="creative review"):
            distribution.approve(tmp_path, "p-long", "sir", force=force)
    plan = json.loads((tmp_path / distribution.PLAN_JSON).read_text())
    assert all(e["status"] == distribution.HELD for e in plan["entries"]
               if e["item"] == "p-long")


# ------------------------------------------- 3. mixed package outcomes

def test_a_package_retry_reruns_only_the_named_items(tmp_path, monkeypatch):
    from agents import runner
    pkg_dir = tmp_path / "pkg"
    pkg_dir.mkdir()
    monkeypatch.setattr(runner, "job_paths", lambda j, *a: (tmp_path / "src" / j, pkg_dir))
    monkeypatch.setattr(package, "footage", lambda src: [(Path("a.mov"), 60.0)])
    monkeypatch.setattr(package, "plan_windows",
                        lambda *a: pytest.fail("a retry must not re-plan windows"))
    monkeypatch.setattr(package, "cut_window", lambda pieces, d: None)
    piece = {"clip": "a.mov", "start": 10.0, "end": 30.0}
    (pkg_dir / package.PACKAGE_FILE).write_text(json.dumps({
        "package_id": "p", "items": [
            {"kind": "long", "job_id": "p-long", "status": "done", "verdict": "PASS",
             "video": "long.mp4"},
            {"kind": "short", "job_id": "p-s1", "status": "skipped", "verdict": "HOLD",
             "error": "Creative hold before rendering: no answer"},
            {"kind": "short", "job_id": "p-s2", "status": "failed", "error": "boom",
             "window": [10.0, 30.0], "pieces": [piece]}]}))
    ran = []

    def run_item(item, *a, **k):
        ran.append((item.job_id, item.pieces))
        (tmp_path / "s2.mp4").write_bytes(b"retry render")
        item.status, item.verdict, item.video = "done", "PASS", str(tmp_path / "s2.mp4")
    monkeypatch.setattr(package, "_run_item", run_item)
    rec = package.run_package(tmp_path, "p", llm=Mock(), root=tmp_path,
                              only={"p-s2"}, log=lambda *_: None)
    for protected in ("p-s1", "p-long", "p-s2"):
        with pytest.raises(ValueError, match="Cannot retry delivered or held"):
            package.run_package(tmp_path, "p", llm=Mock(), root=tmp_path,
                                only={protected}, log=lambda *_: None)
    assert ran == [("p-s2", [piece])], "only the failed item ran, on its own window"
    by = {i["job_id"]: i for i in rec["items"]}
    assert by["p-long"]["video"] == "long.mp4" and by["p-long"]["status"] == "done"
    assert by["p-s1"]["verdict"] == "HOLD" and not by["p-s1"].get("video")
    assert by["p-s2"]["status"] == "done" and by["p-s2"]["error"] is None
    assert rec["retries"][-1]["items"] == ["p-s2"]
    with pytest.raises(ValueError):
        package.run_package(tmp_path, "p", llm=Mock(), root=tmp_path,
                            only={"p-s9"}, log=lambda *_: None)


# --------------------------------------- 4. no revision used by a hold

@pytest.mark.slow
def test_a_held_review_render_counts_no_revision(
        agent_root, calm_clip, lively_clip, pool, scripted_director):
    job, final = _run_held(agent_root, calm_clip, lively_clip, pool, "hold-count")
    assert final["attempt"] == 1
    assert final["revision_count"] == 0
    assert len(final["history"]) == 1, "the critic never looped on a held cut"
    assert final.get("revision_request") is None
    assert final.get("previously_tried") in (None, [])


def test_a_recut_held_after_a_critic_revision_gives_the_revision_back(monkeypatch):
    """The critic asked for a re-cut (attempt 2, revision 1); the Creative
    Director held it, so nothing was rendered: the counters go back."""
    monkeypatch.setenv("AT_CREATIVE_REVIEW", "on")
    runtime = Mock()
    monkeypatch.setattr(graph, "runtime_for", lambda _: runtime)
    monkeypatch.setattr(graph, "_check_cancelled", lambda _: None)
    monkeypatch.setattr(graph, "_run_node", lambda *args: args[-1](Mock()))
    plan = Mock(segments=[1, 2, 3], visual_hook=None)
    monkeypatch.setattr(graph.EditingDirectorAgent, "execute",
                        lambda self, ctx, span, **kw: Mock(artifact_id="recut",
                                                           payload=plan))
    monkeypatch.setattr(creative, "draft_key", lambda p: "k")
    monkeypatch.setattr(creative, "review_draft",
                        lambda *a: creative.hold("Recut lost the answer"))
    monkeypatch.setattr(creative, "evidence_gate", lambda *a, **k: None)
    state = {"job_id": "audit", "attempt": 2, "revision_count": 1,
             "history": [{"attempt": 1, "edit_plan_id": "first", "render_id": "r1"}]}
    out = graph.node_editing_director(state)
    assert graph.route_after_edit({**state, **out}) == "previous"
    assert out["attempt"] == 1 and out["revision_count"] == 0
    assert out["edit_plan_id"] == "first" and out["render_plan_id"] == "first"
