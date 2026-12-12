"""The Distribution Manager's posting plan and approval step."""

from __future__ import annotations

import datetime as dt
import json

import pytest

from agents import distribution as D


def item(tmp_path, job, kind, verdict="PASS", status="done"):
    g = tmp_path / f"{job}.json"
    g.write_text(json.dumps({
        "title": f"T {job}", "tags": ["lego"],
        "hashtags": ["#Shorts", "#LEGO"] if kind == "short" else ["#LEGO"],
        "description": "Seen line.\nAlpha Titans.\n\n#Shorts #LEGO"}))
    return {"job_id": job, "kind": kind, "status": status, "verdict": verdict,
            "score": 80.0, "video": f"{job}.mp4", "branded": f"{job}_b.mp4",
            "thumbnail": f"{job}.jpg", "growth": str(g)}


def record(tmp_path):
    return {"package_id": "p", "items": [
        item(tmp_path, "p-long", "long"), item(tmp_path, "p-s1", "short"),
        item(tmp_path, "p-s2", "short", "ESCALATE", "failed"),
        {"job_id": "p-s3", "kind": "short", "status": "failed", "video": None}]}


SHORT_PLATFORMS = ["youtube_shorts", "instagram_reels", "tiktok",
                   "facebook_reels"]


def test_long_first_then_one_short_a_day_on_every_platform(tmp_path):
    """The brief's deliverables: YouTube master, Shorts, Reels, TikTok and
    Facebook videos."""
    plan = D.build_plan(record(tmp_path), start=dt.date(2026, 12, 11))
    e = plan["entries"]
    assert [x["platform"] for x in e] == (
        ["youtube", "facebook"] + SHORT_PLATFORMS * 2)  # p-s3 has no video
    assert e[0]["date"] == e[1]["date"] == "2026-12-11"
    assert {x["date"] for x in e[2:6]} == {"2026-12-12"}
    assert {x["date"] for x in e[6:]} == {"2026-12-13"}
    assert e[0]["file"] == "p-long_b.mp4"              # branded copy wins
    assert e[0]["tags"] == ["lego"] and e[2]["tags"] == []
    # every Short / Reel carries its cover image
    assert all(x["thumbnail"] for x in e)
    assert "not measured" in plan["time_note"]


def test_tiktok_and_facebook_get_their_own_captions(tmp_path):
    e = D.build_plan(record(tmp_path))["entries"]
    tt = next(x for x in e if x["platform"] == "tiktok")
    fb = next(x for x in e if x["platform"] == "facebook_reels")
    assert "#Shorts" not in tt["caption"] and "#Reels" not in tt["caption"]
    assert "#Reels" in fb["caption"] and "#Shorts" not in fb["caption"]


def test_instagram_gets_reels_not_shorts(tmp_path):
    e = D.build_plan(record(tmp_path))["entries"]
    ig = next(x for x in e if x["platform"] == "instagram_reels")
    assert "#Reels" in ig["caption"] and "#Shorts" not in ig["caption"]
    assert ig["caption"].count("#LEGO") == 1


def test_escalated_video_needs_review_before_approval(tmp_path):
    D.write_plan(record(tmp_path), tmp_path)
    with pytest.raises(PermissionError):
        D.approve(tmp_path, "p-s2", "sachi")
    hit = D.approve(tmp_path, "p-s2", "sachi", force=True)
    assert all(h["status"] == "approved" for h in hit)
    D.approve(tmp_path, "p-s1", "sachi")
    with pytest.raises(KeyError):
        D.approve(tmp_path, "nope", "sachi")


def test_rewriting_the_plan_keeps_approvals(tmp_path):
    rec = record(tmp_path)
    D.write_plan(rec, tmp_path)
    D.approve(tmp_path, "p-long", "sachi")
    D.write_plan(rec, tmp_path)
    plan = json.loads((tmp_path / D.PLAN_JSON).read_text())
    e = next(x for x in plan["entries"] if x["item"] == "p-long")
    assert e["status"] == "approved" and e["approved_by"] == "sachi"
    assert "approve --package p" in (tmp_path / D.PLAN_MD).read_text()


def test_the_days_shorts_run_as_a_mini_series(tmp_path):
    rec = record(tmp_path)
    rec["items"][2] = item(tmp_path, "p-s2", "short")
    plan = D.build_plan(rec)
    assert plan["series"]["parts"] == {"p-s1": 1, "p-s2": 2}
    ig = [e for e in plan["entries"] if e["item"] == "p-s2"]
    assert all("part 2 of 2" in e["caption"] for e in ig)
