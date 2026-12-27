"""
The bucket flow: footage filed by shooting day in GCS becomes one finished
video per day, written next to it, with DONE.json written last.

Everything here runs against a fake `gcloud storage` - no bucket, no VM.
"""
import hashlib
import json
import os
from pathlib import Path

import pytest

from cloud import bucket_cycle as B

ROOT = "gs://b/P63"


def test_only_days_with_clips_and_no_record_are_waiting():
    clean = [f"{ROOT}/clean/2026/07/16/IMG_0056.MOV",
             f"{ROOT}/clean/2026/07/16/notes.txt",
             f"{ROOT}/clean/2026/07/14/IMG_0001.MOV",
             f"{ROOT}/clean/2026/07/15/IMG_0010.mp4",
             f"{ROOT}/clean/2026/07/17/readme.txt",          # no video
             f"{ROOT}/clean/misc/IMG_9.MOV"]                  # not a day
    finished = [f"{ROOT}/finished/2026/07/14/p63-20260714.mp4",
                f"{ROOT}/finished/2026/07/14/DONE.json",
                f"{ROOT}/finished/2026/07/15/FAILED.json",
                f"{ROOT}/finished/2026/07/16/p63-20260716.mp4"]   # no DONE
    assert B.days_waiting(clean, finished) == ["20260716"]


def test_oldest_day_comes_first():
    clean = [f"{ROOT}/clean/2026/07/22/a.MOV", f"{ROOT}/clean/2026/07/09/b.MOV"]
    assert B.days_waiting(clean, []) == ["20260709", "20260722"]


def test_names_follow_the_guides_layout():
    assert B.day_path("20260716") == "2026/07/16"
    assert B.job_id_for("20260716") == "p63-20260716"


def test_a_second_pass_does_not_start_while_one_runs(tmp_path):
    lock = tmp_path / "x.lock"
    with B.Lock(lock):
        with pytest.raises(SystemExit, match="another pass is running"):
            with B.Lock(lock):
                pass
    assert not lock.exists()


def test_a_lock_left_by_a_dead_process_is_cleared(tmp_path):
    lock = tmp_path / "x.lock"
    lock.write_text("999999999 2026-01-01")
    with B.Lock(lock):
        assert lock.read_text().split()[0] == str(os.getpid())


# ------------------------------------------------------- a whole pass

@pytest.fixture
def fake(tmp_path, monkeypatch):
    """A fake bucket and a fake pipeline run."""
    monkeypatch.setattr(B, "BUCKET", ROOT)
    monkeypatch.setattr(B, "WORK_ROOT", tmp_path / "opt")
    bucket = {f"{ROOT}/clean/2026/07/16/IMG_0056.MOV": b"clip"}
    calls = []

    class P:
        def __init__(self, rc=0, out="", err=""):
            self.returncode, self.stdout, self.stderr = rc, out, err

    def gs(*args, check=True):
        calls.append(args)
        if args[0] == "ls":
            pre = args[1].rstrip("*")
            hits = [k for k in bucket if k.startswith(pre)]
            return P(0, "\n".join(hits)) if hits else \
                P(1, "", "One or more URLs matched no objects.")
        if args[0] == "cp":
            src, dst = args[1], args[2]
            if src.startswith("gs://"):
                d = Path(dst)
                d.mkdir(parents=True, exist_ok=True)
                for k, v in bucket.items():
                    if k.startswith(src.rstrip("*")):
                        (d / k.rsplit("/", 1)[1]).write_bytes(v)
            else:
                bucket[dst] = Path(src).read_bytes()
            return P(0)
        if args[0] == "rsync":
            src, dst = args[2], Path(args[3])
            for k, v in bucket.items():
                if k.startswith(src + "/"):
                    f = dst / k[len(src) + 1:]
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_bytes(v)
            return P(0)
        raise AssertionError(args)

    monkeypatch.setattr(B, "_gs", gs)

    build = tmp_path / "build"
    build.mkdir()
    video = build / "final.mp4"
    short = build / "short.mp4"
    thumb = build / "thumb.jpg"

    def fake_run(cmd, **kw):
        assert cmd[1:4] == ["-m", "agents.runner", "package"]
        fake.env = kw.get("env") or {}
        assert cmd[cmd.index("--shorts") + 1] == str(B.SHORTS)
        only = cmd[cmd.index("--only") + 1].split(",") if "--only" in cmd else None
        fake.runs.append(only)
        items = []
        if fake.produce:
            video.write_bytes(b"video")
            thumb.write_bytes(b"jpg")
            short.write_bytes(b"short")
            s2_ok = not fake.s2_fails or (only and fake.s2_heals)
            items = [{"job_id": "p63-20260716-long", "kind": "long",
                      "status": "done", "verdict": "PASS", "score": 81.0,
                      "target_seconds": 60.0, "rendered_seconds": 59.6,
                      "video": str(video), "thumbnail": str(thumb)},
                     {"job_id": "p63-20260716-s1", "kind": "short",
                      "status": "done", "verdict": "PASS", "score": 77.0,
                      "video": str(short)},
                     {"job_id": "p63-20260716-s2", "kind": "short",
                      "status": "done", "verdict": "PASS", "score": 76.0,
                      "video": str(short)} if s2_ok else
                     {"job_id": "p63-20260716-s2", "kind": "short",
                      "status": "failed", "error": "boom"},
                     {"job_id": "p63-20260716-s3", "kind": "short",
                      "status": "skipped", "verdict": "HOLD", "video": None,
                      "error": "Creative hold before rendering: no answer"}]
        if fake.held:
            items = [{"job_id": f"p63-20260716-{k}", "kind": kind,
                      "status": "skipped", "verdict": "HOLD", "score": None,
                      "video": None,
                      "error": "Creative hold before rendering: weak opening"}
                     for k, kind in (("long", "long"), ("s1", "short"))]
        if only:
            # a re-run touches only the named items; the rest stay as recorded
            old = json.loads((build / "package.json").read_text())["items"]
            fresh = {i["job_id"]: i for i in items}
            items = [fresh[i["job_id"]] if i["job_id"] in only else i for i in old]
        run_id = cmd[cmd.index("--run-id") + 1]
        fake.ids.append(run_id)
        if fake.no_receipt:
            return P(fake.exit_code)
        if fake.review_only:
            video.write_bytes(b"private draft")
            items = [{"job_id": "p63-20260716-long", "kind": "long", "video": str(video),
                      "status": "skipped", "verdict": "HOLD", "score": 70.0}]
        targets = only or [item["job_id"] for item in items]
        for item in items:
            if item["job_id"] not in targets:
                continue
            item["run_id"] = run_id
            if item.get("video"):
                item["video_sha256"] = hashlib.sha256(Path(item["video"]).read_bytes()).hexdigest()
                item["release_status"] = ("AWAITING_APPROVAL" if item["status"] == "done"
                                          else "REVIEW_ONLY")
            else:
                item["release_status"] = "HELD" if item.get("verdict") == "HOLD" else "FAILED"
        receipt = {"package_id": "p63-20260716", "run_id": run_id,
                   "run_state": "complete", "finished": "2026-12-16T12:00:00",
                   "run_targets": sorted(targets), "shorts_planned": max(0, len(items) - 1),
                   "done": sum(item["status"] == "done" for item in items), "items": items}
        fake.adjust(receipt)
        (build / "package.json").write_text(json.dumps(receipt))
        return P(fake.exit_code)

    fake.exit_code = 0
    fake.no_receipt = False
    fake.review_only = False
    fake.adjust = lambda receipt: None
    fake.ids = []
    fake.build = build
    fake.produce = True
    fake.held = False
    fake.s2_fails, fake.s2_heals = False, True
    fake.runs = []
    monkeypatch.setattr(B.subprocess, "run", fake_run)
    monkeypatch.setattr(B, "_refresh_insights", lambda log: None)

    import agents.runner as runner
    monkeypatch.setattr(runner, "job_paths", lambda j, *a: (tmp_path, build))
    fake.bucket, fake.calls = bucket, calls
    return fake


def test_a_pass_builds_the_day_and_closes_it_last(fake, capsys):
    assert B.main([]) == 0
    dest = f"{ROOT}/finished/2026/07/16/"
    assert dest + "p63-20260716-long.mp4" in fake.bucket
    assert dest + "p63-20260716-long_thumb.jpg" in fake.bucket
    assert dest + "p63-20260716-s1.mp4" in fake.bucket
    assert dest + "p63-20260716_package.json" in fake.bucket
    assert not any("-s3" in k for k in fake.bucket), "a held cut with no draft has no file"
    done = json.loads(fake.bucket[dest + "DONE.json"])
    by = {i["job_id"]: i for i in done["items"]}
    assert by["p63-20260716-long"]["verdict"] == "PASS"
    assert by["p63-20260716-s3"]["verdict"] == "HOLD"
    uploads = [c[2] for c in fake.calls
               if c[0] == "cp" and not c[1].startswith("gs://")]
    assert uploads[-1].endswith("DONE.json"), "the day was closed early"
    # and the next pass finds nothing to do
    assert B.main(["--pending"]) == 0


def test_pending_says_whether_work_is_waiting(fake, capsys):
    assert B.main(["--pending"]) == 10
    assert json.loads(capsys.readouterr().out) == {"waiting": ["20260716"]}


def test_a_day_that_keeps_failing_is_left_for_a_person(fake):
    fake.produce = False
    assert B.main([]) == 1
    failed = f"{ROOT}/finished/2026/07/16/FAILED.json"
    assert failed not in fake.bucket, "one failure is not enough to give up"
    assert B.main([]) == 1
    assert failed in fake.bucket
    assert B.main(["--pending"]) == 0, "a failed day blocks the queue"


def test_the_music_library_is_synced_from_the_bucket_before_a_build(fake):
    fake.bucket[f"{ROOT}/music/bright/track one.mp3"] = b"song"
    assert B.main([]) == 0
    lib = B.music_dir()
    assert (lib / "bright" / "track one.mp3").read_bytes() == b"song"
    # and the build is told where it is
    assert fake.env["AT_MUSIC_DIR"] == str(lib)


def test_a_failed_music_sync_does_not_stop_the_build(fake, monkeypatch):
    real = B._gs

    def gs(*args, check=True):
        if args[0] == "rsync":
            raise RuntimeError("gcloud storage rsync: no access")
        return real(*args, check=check)
    monkeypatch.setattr(B, "_gs", gs)
    assert B.main([]) == 0
    assert f"{ROOT}/finished/2026/07/16/DONE.json" in fake.bucket


def test_a_day_held_by_creative_review_is_not_retried(fake, capsys):
    """Every cut held with no review draft: the same footage would be held
    again, so the day closes at once with HELD.json and no attempt counts."""
    fake.produce, fake.held = False, True
    assert B.main([]) == 0
    dest = f"{ROOT}/finished/2026/07/16/"
    held = json.loads(fake.bucket[dest + "HELD.json"])
    assert held["held"] is True and "creative review" in held["reason"]
    assert {i["verdict"] for i in held["items"]} == {"HOLD"}
    assert dest + "FAILED.json" not in fake.bucket
    assert dest + "DONE.json" not in fake.bucket
    assert B._attempts() == {}
    assert B.main(["--pending"]) == 0, "a held day is closed, not retried"
    runs = [c for c in fake.calls if c[0] == "cp" and c[1].startswith("gs://")
            and "/clean/" in c[1]]
    assert len(runs) == 1, "the held day was built only once"


def test_a_technical_failure_is_still_retried(fake):
    fake.produce = False
    assert B.main([]) == 1
    assert B._attempts() == {"20260716": 1}
    assert f"{ROOT}/finished/2026/07/16/HELD.json" not in fake.bucket
    assert B.main(["--pending"]) == 10, "a technical failure stays waiting"


def test_only_the_technically_failed_item_is_retried(fake, capsys):
    """Mixed outcome: long and s1 delivered, s2 crashed, s3 creatively held.
    The next pass re-runs s2 alone; nothing delivered or held is rebuilt."""
    fake.s2_fails = True
    dest = f"{ROOT}/finished/2026/07/16/"
    assert B.main([]) == 1
    assert dest + "p63-20260716-long.mp4" in fake.bucket, "kept what worked"
    assert dest + "DONE.json" not in fake.bucket, "s2 is still owed"
    assert B._attempts() == {"20260716": 1}
    assert B._retries() == {"20260716": ["p63-20260716-s2"]}
    uploads_before = [c for c in fake.calls if c[0] == "cp" and c[2].endswith("long.mp4")]

    assert B.main([]) == 0
    assert fake.runs == [None, ["p63-20260716-s2"]], "the retry re-ran s2 only"
    uploads_after = [c for c in fake.calls if c[0] == "cp" and c[2].endswith("long.mp4")]
    assert uploads_after == uploads_before, "the delivered long was not rebuilt or resent"
    assert dest + "p63-20260716-s2.mp4" in fake.bucket
    done = json.loads(fake.bucket[dest + "DONE.json"])
    assert {i["job_id"]: i["verdict"] for i in done["items"]}["p63-20260716-s3"] == "HOLD"
    assert B._attempts() == {} and B._retries() == {}


def test_a_failed_item_that_never_heals_closes_the_day_with_what_shipped(fake):
    fake.s2_fails, fake.s2_heals = True, False
    dest = f"{ROOT}/finished/2026/07/16/"
    assert B.main([]) == 1
    assert B.main([]) == 1
    done = json.loads(fake.bucket[dest + "DONE.json"])
    assert done["gave_up_on"] == ["p63-20260716-s2"]
    assert dest + "FAILED.json" not in fake.bucket
    assert fake.runs == [None, ["p63-20260716-s2"]]
    assert B.main(["--pending"]) == 0


@pytest.mark.parametrize("exit_code", [0, 1, 2, -9])
def test_old_manifest_is_not_a_new_delivery(fake, exit_code):
    # First stage a real-looking old draft, then leave it on disk and let
    # the next worker exit without ever producing a completion receipt.
    fake.review_only = True
    B.build_day("20260716")
    before = len(fake.calls)
    fake.no_receipt = True
    fake.exit_code = exit_code
    with pytest.raises(B.ItemsFailed) as exc:
        B.build_day("20260716")
    assert exc.value.delivered == 0
    assert len(set(fake.ids)) == 2
    assert not any(call[0] == "cp" and call[-1].startswith("gs://")
                   for call in fake.calls[before:])


@pytest.mark.parametrize("bad", ["wrong_job", "wrong_run", "unfinished", "partial",
                                 "duplicate", "wrong_target", "old_item", "pending",
                                 "wrong_status", "changed_bytes", "missing_video",
                                 "no_duration", "short_master", "no_target"])
def test_no_upload_before_whole_receipt_and_media_are_valid(fake, bad):
    def corrupt(rec):
        rows = rec["items"]
        if bad == "wrong_job":
            rec["package_id"] = "previous-day"
        elif bad == "wrong_run":
            rec["run_id"] = "previous-attempt"
        elif bad == "unfinished":
            rec["run_state"] = "running"
        elif bad == "partial":
            rows.pop()
        elif bad == "duplicate":
            rows[-1] = rows[0]
        elif bad == "wrong_target":
            rec["run_targets"] = []
        elif bad == "old_item":
            rows[0]["run_id"] = "old"
        elif bad == "pending":
            rows[-1]["status"] = "pending"
        elif bad == "wrong_status":
            rows[0]["release_status"] = "APPROVED"
        elif bad == "no_duration":
            rows[0].pop("rendered_seconds")
        elif bad == "short_master":
            rows[0]["rendered_seconds"] = 6.5
        elif bad == "no_target":
            rows[0].pop("target_seconds")
        elif bad == "changed_bytes":
            Path(rows[1]["video"]).write_bytes(b"other render")
        elif bad == "missing_video":
            Path(rows[1]["video"]).unlink()

    fake.adjust = corrupt
    assert B.main([]) == 1
    assert B._attempts() == {"20260716": 1}
    assert not any("/finished/" in key for key in fake.bucket)
    assert B.main(["--pending"]) == 10


def test_nonzero_worker_cannot_close_a_day_even_with_matching_manifest(fake):
    fake.exit_code = 2
    assert B.main([]) == 1
    assert B.main([]) == 1
    finished = [key for key in fake.bucket if "/finished/" in key]
    assert finished == [f"{ROOT}/finished/2026/07/16/FAILED.json"]


def test_review_only_delivery_is_not_approved_and_old_plan_is_not_sent(fake):
    fake.review_only = True
    (fake.build / "posting_plan.md").write_text("stale details")
    assert B.main([]) == 0
    dest = f"{ROOT}/finished/2026/07/16/"
    marker = json.loads(fake.bucket[dest + "DONE.json"])
    assert marker["release_counts"] == {
        "REVIEW_ONLY": 1, "HELD": 0, "FAILED": 0, "AWAITING_APPROVAL": 0,
    }
    assert marker["items"][0]["release_status"] == "REVIEW_ONLY"
    assert marker["run_id"] == fake.ids[-1]
    assert marker["items"][0]["video_sha256"] == hashlib.sha256(b"private draft").hexdigest()
    assert not any(key.endswith("posting_plan.md") for key in fake.bucket)
    assert B._attempts() == {} and B._retries() == {}


def test_retry_crash_never_credits_the_prior_pass(fake):
    fake.s2_fails = True
    assert B.main([]) == 1
    fake.no_receipt = True
    fake.exit_code = 2
    assert B.main([]) == 1
    dest = f"{ROOT}/finished/2026/07/16/"
    assert dest + "FAILED.json" in fake.bucket
    assert dest + "DONE.json" not in fake.bucket
    assert fake.runs == [None, ["p63-20260716-s2"]]


def test_review_only_drafts_go_to_review_not_finished(fake):
    """A held 5-second draft must never sit in finished/ looking finished."""
    fake.review_only = True
    assert B.main([]) == 0
    finished = [k for k in fake.bucket if "/finished/" in k]
    review = [k for k in fake.bucket if "/review/" in k]
    assert not any(k.endswith(".mp4") for k in finished)
    assert any(k.endswith("_REVIEW.mp4") for k in review)
    assert all("/review/2026/07/16/" in k for k in review)
    assert f"{ROOT}/finished/2026/07/16/DONE.json" in fake.bucket
