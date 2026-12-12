"""An escalation ships the best attempt, not a worse last one.

Each revision renders over the same file. On 12 Dec 2026 a long video scored
61.3, 64.2, then 54.3 and the 54.3 render was uploaded.
"""

from __future__ import annotations

from pathlib import Path

from agents.graph import (_best_attempt, _keep_copy, node_escalate,
                          node_finish)


def _attempt(n, score, video, verdict="REVISE"):
    return {"attempt": n, "verdict": verdict, "score": score,
            "video": str(video), "render_id": f"r{n}",
            "edit_plan_id": f"p{n}", "critic_id": f"c{n}", "cache_hits": 0}


def _render(video: Path, content: str, history: list[dict]) -> None:
    """What node_render + node_critic do for one attempt."""
    video.write_text(content)
    if _best_attempt(history) is history[-1]:
        history[-1]["kept"] = _keep_copy(str(video), history)


def test_best_attempt_prefers_the_higher_score_and_the_later_on_a_tie():
    h = [{"score": 61.3}, {"score": 64.2}, {"score": 54.3}]
    assert _best_attempt(h) is h[1]
    h = [{"score": 60}, {"score": 60}]
    assert _best_attempt(h) is h[1]
    assert _best_attempt([]) is None


def test_escalate_ships_the_best_attempt_and_points_at_it(tmp_path):
    video = tmp_path / "ALPHA_TITANS_horizontal.mp4"
    history: list[dict] = []
    for n, score in ((1, 61.3), (2, 64.2), (3, 54.3)):
        history.append(_attempt(n, score, video,
                                "ESCALATE" if n == 3 else "REVISE"))
        _render(video, f"render {n}", history)

    out = node_escalate({"job_id": "j", "history": history})

    assert video.read_text() == "render 2"
    assert (out["render_id"], out["edit_plan_id"], out["critic_id"]) == \
        ("r2", "p2", "c2")
    assert out["status"] == "escalated"
    assert not list(tmp_path.glob(".*best*")), "kept copy left behind"


def test_escalate_keeps_the_last_attempt_when_it_is_the_best(tmp_path):
    video = tmp_path / "v.mp4"
    history: list[dict] = []
    for n, score in ((1, 50.0), (2, 60.0)):
        history.append(_attempt(n, score, video))
        _render(video, f"render {n}", history)

    out = node_escalate({"job_id": "j", "history": history})

    assert video.read_text() == "render 2"
    assert "render_id" not in out
    assert not list(tmp_path.glob(".*best*"))


def test_only_one_kept_copy_exists_at_a_time(tmp_path):
    video = tmp_path / "v.mp4"
    history: list[dict] = []
    for n, score in ((1, 40.0), (2, 55.0), (3, 50.0)):
        history.append(_attempt(n, score, video))
        _render(video, f"render {n}", history)
    kept = [h for h in history if h.get("kept")]
    assert [h["attempt"] for h in kept] == [2]
    assert Path(kept[0]["kept"]).read_text() == "render 2"


def test_a_pass_cleans_up_the_kept_copy(tmp_path):
    video = tmp_path / "v.mp4"
    history = [_attempt(1, 50.0, video)]
    _render(video, "render 1", history)
    history.append(_attempt(2, 80.0, video, "PASS"))
    video.write_text("render 2")

    node_finish({"history": history})

    assert video.read_text() == "render 2"
    assert not list(tmp_path.glob(".*best*"))


def test_a_missing_video_is_not_an_error(tmp_path):
    history = [_attempt(1, 60.0, tmp_path / "gone.mp4"),
               _attempt(2, 40.0, tmp_path / "gone.mp4")]
    assert _keep_copy(str(tmp_path / "gone.mp4"), history) is None
    out = node_escalate({"job_id": "j", "history": history})
    assert out["status"] == "escalated" and "render_id" not in out
