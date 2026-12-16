"""One pass of the bucket flow: new footage in GCS becomes a finished video.

    python -m cloud.bucket_cycle            # build what is waiting, then exit
    python -m cloud.bucket_cycle --pending  # only say what is waiting
    python -m cloud.bucket_cycle --dry-run  # say what a pass would do

THE FLOW (as the project owner set it out)
------------------------------------------
Footage is not uploaded through the app. It lands in the projects bucket,
filed by shooting day:

    gs://mysamriddhi-projects/P63_Alpha_Titans/clean/2026/07/16/IMG_0056.MOV

A cron job on the VM runs this module (through Claude Code, see
`deploy/vm/claude_cycle.sh`). Each pass takes the OLDEST shooting day that
has no finished video yet, copies its clips to the VM, runs the existing
agent pipeline on them as a PACKAGE (`python -m agents.runner package`:
one long video and `AT_PACKAGE_SHORTS` Shorts, default 3), and writes the
results next to the footage:

    .../P63_Alpha_Titans/finished/2026/07/16/p63-20260716-long.mp4
                                             p63-20260716-long_branded.mp4
                                             p63-20260716-long_thumb.jpg
                                             p63-20260716-long_youtube.txt
                                             p63-20260716-long_footage_report.md
                                             p63-20260716-s1.mp4  ... s3
                                             p63-20260716_package.json
                                             DONE.json   <- written LAST

WHAT "DONE" MEANS
-----------------
`DONE.json` in the day's finished folder is the only record that a day is
finished, and it is written after the video, so a pass that died half-way
through an upload leaves the day pending and the next pass does it again.
The record lives in the bucket rather than on the VM's disk, so a rebuilt
VM, or a second one, does not make the same video twice. A day that fails
`MAX_ATTEMPTS` times gets `FAILED.json` instead and is left for a person:
retrying a broken day forever would also block every day after it.

Only TECHNICAL failures are retried, and only the items that failed: a
day whose long video was delivered but whose second Short crashed re-runs
just that Short next pass (`--only`), with the window it was planned with.
Delivered items and creatively held items are never rebuilt. After
`MAX_ATTEMPTS` a day that delivered something is closed with `DONE.json`
naming what was given up on; one that delivered nothing gets `FAILED.json`.
When the Creative Director held every cut and no review draft could be
rendered, the same footage would be held again, so the day is closed at
once with `HELD.json` (the reasons, for a person to review) and no attempt
is counted.

ONE PASS AT A TIME
------------------
A video takes minutes to build and cron does not wait. A lock file stops a
second pass starting while one is running; a lock older than `STALE_S`
belonging to a process that is gone is cleared.

Storage goes through `gcloud storage`, as the VM guide says (`gsutil` and
`rsync` misbehave on these paths). On the VM, access is the VM's own
service account: there is no key to manage.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BUCKET = os.environ.get("AT_BUCKET_ROOT",
                        "gs://mysamriddhi-projects/P63_Alpha_Titans")
WORK_ROOT = Path(os.environ.get("AT_WORK_ROOT", "/opt/alpha_titans"))
MAX_ATTEMPTS = 2
STALE_S = 6 * 3600
RUN_TIMEOUT_S = int(os.environ.get("AT_CYCLE_TIMEOUT_S", 5 * 3600))
# Shorts per shooting day, besides the long video (agents/package.py).
SHORTS = int(os.environ.get("AT_PACKAGE_SHORTS", 3))
VIDEO_EXT = {".mov", ".mp4", ".m4v", ".mkv", ".webm", ".avi"}

# clean/YYYY/MM/DD/<file> - the guide's layout, and nothing else
_CLEAN = re.compile(r"/clean/(\d{4})/(\d{2})/(\d{2})/([^/]+)$")
_FINISHED = re.compile(r"/finished/(\d{4})/(\d{2})/(\d{2})/(DONE|FAILED|HELD)\.json$")


# ------------------------------------------------------------- gcloud

def _gcloud() -> str:
    exe = (os.environ.get("AT_GCLOUD") or shutil.which("gcloud")
           or shutil.which("gcloud.cmd"))
    if not exe:
        raise SystemExit("gcloud not found on PATH (set AT_GCLOUD)")
    return exe


def _gs(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    p = subprocess.run([_gcloud(), "storage", *args], capture_output=True,
                       text=True, timeout=1800)
    if check and p.returncode != 0:
        raise RuntimeError(f"gcloud storage {' '.join(args[:2])}: "
                           f"{(p.stderr or p.stdout).strip()[-400:]}")
    return p


def _ls(pattern: str) -> list[str]:
    p = _gs("ls", pattern, check=False)
    if p.returncode != 0:
        # an empty match is an error to gcloud, and not one to us
        if "matched no objects" in (p.stderr or "").lower() or \
                "one or more urls matched no objects" in (p.stderr or "").lower():
            return []
        raise RuntimeError(f"gcloud storage ls {pattern}: "
                           f"{(p.stderr or p.stdout).strip()[-400:]}")
    return [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]


# ------------------------------------------------------------- state

def days_waiting(clean: list[str], finished: list[str]) -> list[str]:
    """Shooting days (YYYYMMDD, oldest first) with clips and no record.

    Pure: given the two bucket listings, so it is tested without a bucket.
    """
    days: dict[str, int] = {}
    for url in clean:
        m = _CLEAN.search(url)
        if m and Path(m.group(4)).suffix.lower() in VIDEO_EXT:
            d = m.group(1) + m.group(2) + m.group(3)
            days[d] = days.get(d, 0) + 1
    closed = {m.group(1) + m.group(2) + m.group(3)
              for m in map(_FINISHED.search, finished) if m}
    return sorted(d for d in days if d not in closed)


def day_path(day: str) -> str:
    return f"{day[:4]}/{day[4:6]}/{day[6:]}"


def job_id_for(day: str) -> str:
    return f"p63-{day}"


class Lock:
    """A pid file. Not fcntl: this also has to run on Windows for tests."""

    def __init__(self, path: Path):
        self.path = path

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            try:
                pid = int(self.path.read_text().split()[0])
            except (ValueError, IndexError, OSError):
                pid = -1
            old = time.time() - self.path.stat().st_mtime
            if _alive(pid) and old < STALE_S:
                raise SystemExit(f"another pass is running (pid {pid})")
            self.path.unlink(missing_ok=True)
        fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{os.getpid()} {datetime.now(timezone.utc).isoformat()}"
                     .encode())
        os.close(fd)
        return self

    def __exit__(self, *exc):
        self.path.unlink(missing_ok=True)
        return False


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except (OSError, SystemError):
        return False
    return True


def _attempts_file() -> Path:
    return WORK_ROOT / "logs" / "bucket_cycle_attempts.json"


def _attempts() -> dict:
    try:
        return json.loads(_attempts_file().read_text())
    except (OSError, ValueError):
        return {}


def _save_attempts(a: dict) -> None:
    _attempts_file().parent.mkdir(parents=True, exist_ok=True)
    _attempts_file().write_text(json.dumps(a, indent=2))


# ------------------------------------------------------------- one day

def _refresh_insights(log) -> None:
    """The brief's feedback loop: before each day is built, re-read the
    channel's numbers from BigQuery so the agents plan with the latest
    lessons. Never blocks a build: no access or no network keeps the last
    file (AT_CHANNEL_REFRESH=off skips it)."""
    if os.environ.get("AT_CHANNEL_REFRESH", "on").lower() in ("off", "0", "no"):
        return
    try:
        from agents import channel_report
        channel_report.write_report(WORK_ROOT / "reports")
        log("channel numbers refreshed for the agents")
    except Exception as e:                     # noqa: BLE001
        log(f"channel numbers not refreshed ({type(e).__name__}); "
            "the agents use the last ones")


def music_dir() -> Path:
    return Path(os.environ.get("AT_MUSIC_DIR") or (WORK_ROOT / "music"))


def _sync_music(log) -> None:
    """Licensed tracks for the Music agent's moods: `<bucket>/music/<mood>/`
    is mirrored to music_dir() before each day, so adding a track to the
    library means uploading it to the bucket. Never blocks a build: no
    folder, no access or no network leaves the last copy (or none, and the
    score is composed as before)."""
    d = music_dir()
    try:
        d.mkdir(parents=True, exist_ok=True)
        _gs("rsync", "--recursive", f"{BUCKET}/music", str(d))
        n = sum(1 for p in d.rglob("*") if p.is_file())
        log(f"music library synced: {n} file(s) in {d}")
    except Exception as e:                     # noqa: BLE001
        log(f"music library not synced ({type(e).__name__}); "
            "using what is already on the VM")


class CreativeHold(RuntimeError):
    """Every cut was held by the Creative Director: not worth a retry."""

    def __init__(self, message: str, record: dict):
        super().__init__(message)
        self.record = record


class ItemsFailed(RuntimeError):
    """Some items failed for a technical reason. Only those are retried;
    what was delivered or creatively held is kept as it is."""

    def __init__(self, message: str, failed: list[str] | None, record: dict,
                 delivered: int = 0):
        super().__init__(message)
        self.failed = failed          # None: the package itself did not run
        self.record = record
        self.delivered = delivered    # videos of this day already in the bucket


def _sort(items: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """(delivered, creatively held, technically failed), per item.

    A held cut whose review draft was rendered has a video: it is delivered
    for private review. A held cut with no draft is left for a person and is
    never retried. Anything else without a video is a technical failure.
    """
    delivered = [i for i in items if i.get("video")]
    held = [i for i in items if not i.get("video") and i.get("verdict") == "HOLD"]
    failed = [i for i in items if not i.get("video") and i.get("verdict") != "HOLD"]
    return delivered, held, failed


def _all_held(items: list[dict]) -> bool:
    delivered, held, failed = _sort(items)
    return bool(held) and not delivered and not failed


def _retry_file() -> Path:
    return WORK_ROOT / "logs" / "bucket_cycle_retry.json"


def _retries() -> dict:
    try:
        return json.loads(_retry_file().read_text())
    except (OSError, ValueError):
        return {}


def _save_retries(r: dict) -> None:
    _retry_file().parent.mkdir(parents=True, exist_ok=True)
    _retry_file().write_text(json.dumps(r, indent=2))


def _record(job: str, day: str, rc: int, items: list[dict], began: float) -> dict:
    return {"job_id": job, "day": day, "exit_code": rc,
            "items": [{k: i.get(k) for k in ("job_id", "kind", "status",
                                             "verdict", "score", "error")}
                      for i in items],
            "minutes": round((time.monotonic() - began) / 60, 1),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "files": []}


def build_day(day: str, log=print, only: list[str] | None = None) -> dict:
    """Copy, build, deliver one shooting day. Returns the record written.

    `only` re-runs just those items of the day's package (a technical retry);
    everything already delivered or creatively held is left untouched.
    """
    job = job_id_for(day)
    src = WORK_ROOT / "clean" / day
    src.mkdir(parents=True, exist_ok=True)
    log(f"[{job}] copying {BUCKET}/clean/{day_path(day)}/ -> {src}")
    _gs("cp", f"{BUCKET}/clean/{day_path(day)}/*", str(src) + "/")

    run_log = WORK_ROOT / "logs" / f"{job}.log"
    run_log.parent.mkdir(parents=True, exist_ok=True)
    if only:
        log(f"[{job}] retrying only {', '.join(only)} (log: {run_log})")
    else:
        log(f"[{job}] building a package: 1 long + {SHORTS} Short(s) "
            f"(log: {run_log})")
    began = time.monotonic()
    _refresh_insights(log)
    _sync_music(log)
    server = Path(__file__).resolve().parents[1]
    cmd = [sys.executable, "-m", "agents.runner", "package", "--src",
           str(src), "--job-id", job, "--shorts", str(SHORTS)]
    if only:
        cmd += ["--only", ",".join(only)]
    with run_log.open("a", encoding="utf-8") as fh:
        rc = subprocess.run(
            cmd, cwd=server, stdout=fh, stderr=subprocess.STDOUT,
            env={**os.environ, "AT_MUSIC_DIR": str(music_dir())},
            timeout=RUN_TIMEOUT_S).returncode

    from agents.package import PACKAGE_FILE
    from agents.runner import job_paths
    _src, pkg_dir = job_paths(job)
    try:
        pkg = json.loads((pkg_dir / PACKAGE_FILE).read_text("utf-8"))
    except (OSError, ValueError):
        pkg = {"items": []}
    items = pkg.get("items", [])
    record = _record(job, day, rc, items, began)
    if not items:
        raise ItemsFailed(f"[{job}] no video was produced (exit {rc}); "
                          f"see {run_log}", None, record)
    delivered, held, failed = _sort(items)
    fresh = [i for i in delivered if not only or i["job_id"] in only]
    dest = f"{BUCKET}/finished/{day_path(day)}/"
    names = []
    for it in fresh:
        name = it["job_id"]
        names.append((it["video"], f"{name}.mp4"))
        for key, suffix in (("branded", "_branded.mp4"),
                            ("thumbnail", "_thumb.jpg"),
                            ("sheet", "_youtube.txt"),
                            ("growth", "_growth.json"),
                            ("report", "_footage_report.md"),
                            ("brief", "_creative_brief.md")):
            if it.get(key) and Path(it[key]).exists():
                names.append((it[key], name + suffix))
    names.append((str(pkg_dir / PACKAGE_FILE), f"{job}_package.json"))
    plan = pkg_dir / "posting_plan.md"
    if plan.exists():
        names.append((str(plan), f"{job}_posting_plan.md"))
    work = WORK_ROOT / "work" / job          # where the guide says Sachi looks
    work.mkdir(parents=True, exist_ok=True)
    for path, name in names:
        shutil.copy2(path, work / name)
        _gs("cp", path, dest + name)
        record["files"].append(name)
    if fresh:
        log(f"[{job}] delivered: {len(fresh)} video(s) -> {dest}")
    if failed:
        raise ItemsFailed(f"[{job}] {len(failed)} item(s) failed: "
                          + ", ".join(i["job_id"] for i in failed)
                          + f"; see {run_log}",
                          [i["job_id"] for i in failed], record,
                          delivered=len(delivered))
    if not delivered:
        raise CreativeHold(f"[{job}] every cut was held by creative review; "
                           f"left for manual review (see {run_log})", record)
    _put_json(record, dest + "DONE.json")            # LAST: the day is closed
    log(f"[{job}] done: {len(delivered)} video(s) -> {dest}")
    return record


def _put_json(obj: dict, url: str) -> None:
    tmp = WORK_ROOT / "logs" / f".{Path(url).name}.{os.getpid()}"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(obj, indent=2))
    try:
        _gs("cp", str(tmp), url)
    finally:
        tmp.unlink(missing_ok=True)


# ------------------------------------------------------------- cli

def waiting() -> list[str]:
    return days_waiting(_ls(f"{BUCKET}/clean/**"),
                        _ls(f"{BUCKET}/finished/**"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cloud.bucket_cycle",
                                 description=__doc__.split("\n")[0])
    ap.add_argument("--pending", action="store_true",
                    help="print the days waiting and exit (0 = none)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=1,
                    help="days to build in this pass (default 1)")
    args = ap.parse_args(argv)

    todo = waiting()
    if args.pending:
        print(json.dumps({"waiting": todo}))
        return 0 if not todo else 10       # 10: work is waiting
    if not todo:
        print("nothing waiting")
        return 0
    if args.dry_run:
        print(f"would build {todo[:args.limit]} of {len(todo)} waiting")
        return 0

    failed = 0
    with Lock(WORK_ROOT / "logs" / "bucket_cycle.lock"):
        tries = _attempts()
        retry = _retries()
        for day in todo[:args.limit]:
            dest = f"{BUCKET}/finished/{day_path(day)}/"
            try:
                build_day(day, only=retry.get(day) or None)
                tries.pop(day, None)
                retry.pop(day, None)
            except CreativeHold as held:
                # A creative rejection: no retry, no attempt counted.
                tries.pop(day, None)
                retry.pop(day, None)
                _put_json({**held.record, "held": True, "reason": str(held)},
                          dest + "HELD.json")
                print(f"{held} (HELD.json)", file=sys.stderr)
            except Exception as exc:                    # noqa: BLE001
                failed += 1
                tries[day] = tries.get(day, 0) + 1
                record = getattr(exc, "record", None)
                items = getattr(exc, "failed", None)
                if items:
                    retry[day] = items          # next pass: only these
                else:
                    retry.pop(day, None)        # next pass: the whole day
                print(f"[{job_id_for(day)}] attempt {tries[day]} failed: "
                      f"{exc}", file=sys.stderr)
                if tries[day] >= MAX_ATTEMPTS:
                    if getattr(exc, "delivered", 0):
                        # Something was delivered: close the day with what
                        # there is, the failed items named in DONE.json.
                        _put_json({**record, "gave_up_on": items or []},
                                  dest + "DONE.json")
                        print(f"[{job_id_for(day)}] closed with "
                              f"{len(items or [])} item(s) left failed",
                              file=sys.stderr)
                    else:
                        _put_json({"job_id": job_id_for(day), "day": day,
                                   "error": str(exc)[-2000:],
                                   "attempts": tries[day],
                                   "at": datetime.now(timezone.utc).isoformat()},
                                  dest + "FAILED.json")
                        print(f"[{job_id_for(day)}] left for a person "
                              f"(FAILED.json)", file=sys.stderr)
                    tries.pop(day, None)
                    retry.pop(day, None)
            _save_attempts(tries)
            _save_retries(retry)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
