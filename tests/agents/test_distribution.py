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
    assert e[0]["tags"] == ["brick"] and e[2]["tags"] == []   # no brand names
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
    assert ig["caption"].count("#Bricks") == 1 and "LEGO" not in ig["caption"]


def test_escalated_video_needs_review_before_approval(tmp_path):
    rec = record(tmp_path)
    for row in rec["items"]:
        if row.get("branded"):
            media = tmp_path / row["branded"]
            media.write_bytes(b"reviewed video")
            row["branded"] = str(media)
    D.write_plan(rec, tmp_path)
    with pytest.raises(PermissionError):
        D.approve(tmp_path, "p-s2", "sachi")
    hit = D.approve(tmp_path, "p-s2", "sachi", force=True)
    assert all(h["status"] == "approved" for h in hit)
    D.approve(tmp_path, "p-s1", "sachi")
    with pytest.raises(KeyError):
        D.approve(tmp_path, "nope", "sachi")


def test_rewriting_the_plan_keeps_approvals(tmp_path):
    rec = record(tmp_path)
    export = tmp_path / "master.mp4"
    export.write_bytes(b"same checked bytes")
    rec["items"][0]["branded"] = str(export)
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


def _current_plan(tmp_path):
    from agents.package import PACKAGE_FILE
    master = tmp_path / "master.mp4"
    master.write_bytes(b"first master")
    row = item(tmp_path, "p-long", "long")
    row.update(branded=str(master), branded_sha256=D.media_digest(master),
               release_status="AWAITING_APPROVAL", run_id="a")
    record = {"package_id": "p", "items": [row], "run_id": "a",
              "run_state": "complete", "finished": "2026-12-16T03:22:00"}
    record["posting_plan"] = str(D.write_plan(record, tmp_path))
    manifest = tmp_path / PACKAGE_FILE
    manifest.write_text(json.dumps(record))
    return master, manifest, record


def test_approval_is_bound_to_the_actual_export_not_its_name(tmp_path):
    master, manifest, rec = _current_plan(tmp_path)
    signed = D.approve(tmp_path, "p-long", "reviewer")
    assert all(e["release_status"] == "APPROVED" for e in signed)
    master.write_bytes(b"other master")  # same name and length
    with pytest.raises(PermissionError, match="changed"):
        D.approve(tmp_path, "p-long", "reviewer", force=True)
    # Even reusing the original receipt cannot restore an old approval.
    D.write_plan(rec, tmp_path)
    rows = json.loads((tmp_path / D.PLAN_JSON).read_text())["entries"]
    assert all(e["release_status"] == "REVIEW_ONLY" and not e["approved_by"] for e in rows)
    # A replacement of known provenance has to earn a new sign-off.
    rec["items"][0]["branded_sha256"] = D.media_digest(master)
    manifest.write_text(json.dumps(rec))
    D.write_plan(rec, tmp_path)
    rows = json.loads((tmp_path / D.PLAN_JSON).read_text())["entries"]
    assert all(e["release_status"] == "AWAITING_APPROVAL" and not e["approved_by"] for e in rows)
    assert len(D.approve(tmp_path, "p-long", "reviewer")) == 2


@pytest.mark.parametrize("change", ["different run", "running", "private", "unissued", "other export"])
def test_approval_requires_current_eligible_package_even_if_forced(tmp_path, change):
    master, manifest, rec = _current_plan(tmp_path)
    if change == "different run":
        rec["run_id"] = "b"
    elif change == "running":
        rec["run_state"] = "running"
    elif change == "private":
        rec["items"][0]["release_status"] = "REVIEW_ONLY"
    elif change == "unissued":
        del rec["posting_plan"]
    else:
        rec["items"][0]["branded_sha256"] = "0" * 64
    manifest.write_text(json.dumps(rec))
    original = (tmp_path / D.PLAN_JSON).read_bytes()
    with pytest.raises(PermissionError):
        D.approve(tmp_path, "p-long", "reviewer", force=True)
    assert (tmp_path / D.PLAN_JSON).read_bytes() == original


def test_review_only_cannot_inherit_approval_even_for_identical_video(tmp_path):
    _, _, rec = _current_plan(tmp_path)
    D.approve(tmp_path, "p-long", "reviewer")
    rec["items"][0].update(status="skipped", release_status="REVIEW_ONLY")
    D.write_plan(rec, tmp_path)
    rows = json.loads((tmp_path / D.PLAN_JSON).read_text())["entries"]
    assert all(e["status"] == D.REVIEW_ONLY and not e["approved_by"] for e in rows)
    with pytest.raises(PermissionError, match="Review-only"):
        D.approve(tmp_path, "p-long", "reviewer", force=True)
