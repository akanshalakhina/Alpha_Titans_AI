"""
The bucket flow: footage filed by shooting day in GCS becomes one finished
video per day, written next to it, with DONE.json written last.

Everything here runs against a fake `gcloud storage` - no bucket, no VM.
"""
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
        items = []
        if fake.produce:
            video.write_bytes(b"video")
            thumb.write_bytes(b"jpg")
            short.write_bytes(b"short")
            items = [{"job_id": "p63-20260716-long", "kind": "long",
                      "status": "done", "verdict": "PASS", "score": 81.0,
                      "video": str(video), "thumbnail": str(thumb)},
                     {"job_id": "p63-20260716-s1", "kind": "short",
                      "status": "done", "verdict": "PASS", "score": 77.0,
                      "video": str(short)},
                     {"job_id": "p63-20260716-s2", "kind": "short",
                      "status": "failed", "error": "boom"}]
        (build / "package.json").write_text(json.dumps({"items": items}))

        class R:
            returncode = 0 if fake.produce else 1
        return R()
    fake.produce = True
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
    assert not any("-s2" in k for k in fake.bucket), "a failed Short has no file"
    done = json.loads(fake.bucket[dest + "DONE.json"])
    by = {i["job_id"]: i for i in done["items"]}
    assert by["p63-20260716-long"]["verdict"] == "PASS"
    assert by["p63-20260716-s2"]["status"] == "failed"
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
