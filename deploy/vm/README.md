# Alpha Titans on myyukti (bucket → cron → Claude Code)

```
gs://mysamriddhi-projects/P63_Alpha_Titans/clean/YYYY/MM/DD/   new footage
        │  cron, every 15 min (normal user, no sudo)
        ▼
deploy/vm/claude_cycle.sh
        │  nothing waiting → exits, no tokens spent
        │  footage waiting → Claude Code (headless) runs one pass
        ▼
python3 -m cloud.bucket_cycle      oldest waiting day:
        │  copy clips → /opt/alpha_titans/clean/YYYYMMDD/
        │  run the 19-agent pipeline as a package
        │  (python3 -m agents.runner package: 1 long + 3 Shorts)
        │  Groq / Gemini answer; Claude answers when they fail
        ▼
.../P63_Alpha_Titans/finished/YYYY/MM/DD/   per video (-long, -s1..-s3):
                                              .mp4, _branded.mp4, _thumb.jpg,
                                              _youtube.txt, _growth.json,
                                              _footage_report.md
                                              _creative_brief.md
                                            _package.json, _posting_plan.md,
                                            DONE.json (last)
also copied to /opt/alpha_titans/work/p63-YYYYMMDD/ for Sachi

The work is organised as the brief's eight agents (`agents/teams.py`).
Each video is colour-graded per shot (AT_LOOK=off to skip), the long one
opens on a 2 s glimpse of the finished build (AT_GLIMPSE=off) and
time-lapses a few middle shots (AT_TIMELAPSE=off), the music carries
whooshes, brick clicks and a reveal hit (AT_SFX=off), and branded copies
get an intro/end card (AT_BRANDING=off). Nothing is posted: a person
approves each item (`python3 -m agents.runner approve --package p63-YYYYMMDD
--item p63-YYYYMMDD-s1 --by <name>`). `python3 -m agents.runner
channel-report` writes the channel's BigQuery numbers with growth ideas.
```

## One-time setup on the VM

Everything goes under `/opt/alpha_titans/`, where the user can write.

```bash
cd /opt/alpha_titans
git clone https://github.com/akanshalakhina/ContentSystem-Alpha-Titans.git app
cd app && git checkout dev-2
python3 -m venv /opt/alpha_titans/.venv           # Ubuntu 24.04 blocks pip --user
/opt/alpha_titans/.venv/bin/pip install -r requirements.txt
cp deploy/vm/vm.env.example /opt/alpha_titans/vm.env
nano /opt/alpha_titans/vm.env                         # paste the keys
chmod 600 /opt/alpha_titans/vm.env
chmod +x deploy/vm/claude_cycle.sh
```

Check before switching on cron:

```bash
cd /opt/alpha_titans/app/server
python3 -m cloud.bucket_cycle --pending     # lists the waiting days
python3 -m cloud.bucket_cycle --dry-run     # says what a pass would do
```

Switch it on (`crontab -e`, no sudo):

```
*/15 * * * * /opt/alpha_titans/app/deploy/vm/claude_cycle.sh
```

This line has been installed since 10 Dec 2026, under the tag `# alpha-titans daily`.

- **Who starts the VM:** whoever has access presses Start on `myyukti` in the GCP console (the web trigger sir asked for). The owner's idle shutdown stops it again 30 minutes after the work ends.
- **Channel numbers:** BigQuery cannot be reached from the VM. It is not on the internet list, and the account has a storage-only scope. So `vm.env` has `AT_CHANNEL_REFRESH=off`, and the same laptop task pushes `channel_insights.json` instead.

## Previewing Short selection without starting a job

From the checkout's `server` directory, run locally with FFmpeg and ffprobe on PATH:

```sh
python -m agents.package --preview /path/to/a/shooting-day --shorts 3
```

This prints JSON only. It does not start a worker, call a model, create a job,
render, upload or approve anything. The preview uses the same selector as a
new package. Inspect `items[].pieces` and `items[].focus`; the equivalent
production records are `items[].pieces` and `short_focus[]`. Source time is
in seconds in each original file, not in the later stream-copy cut. Keyframe
alignment may add lead-in when cuts are materialized.

- `paired-focus-v2` compares up to six action windows with later views,
  including a newly framed moving demonstration at a real recording end.
  `audit.core_start` and `core_end` mark the proposed view inside the steady
  candidate's source. The color comparison is a cue, not proof of continuity.
  The normal independent creative and release checks are mandatory.
- `issues` marks degraded evidence. A missing motion scan falls back to bounded
  start/middle/end samples for the affected window. Missing detail falls back
  to motion. No separate result is asserted if no convincing pair is found.
- For a controlled comparison, `AT_SHORT_FOCUS=motion` uses the old ranking.
  `AT_SHORT_FOCUS=off` bypasses focus and sends the entire windows onward;
  avoid that expensive mode on long recordings. Existing motion-only analysis
  cache entries remain readable. New full measurements include center detail.
- Use a fresh package ID for a comparison. `--only` is for technical failures,
  not a way to rebuild a delivered or held item. It reuses the recorded slices.
  One writer owns a package at a time. A stale lock filename alone does not mean
  the OS lock is held. The previous generated cut set is retained for rollback;
  an unmarked or mixed input folder is not automatically replaced.

## Long edits and portrait framing

A landscape brief of 60 seconds or more keeps its requested length through
rewrites. The allowance is one minimum insert (2 seconds) in either direction,
after crossfades. The planner uses distinct, screened actions between the
original bookends, not loops, freezes or slower playback. It can replan once
for length; an unresolved shortfall is a hold, not a publishable excerpt.
Check `edit.duration` and the requested and planned seconds in the review.
The package and day record include `target_seconds` and `rendered_seconds` for
long items. A mismatched or unmeasured render cannot enter the approval queue.

Shot checks look at five moments for sustained obstruction of the model and
at the opening and reveal. A hand working on a visible connection isn't a
reason to discard it. A replacement trim must show the same step on recheck.
For portrait edits, crop only verified empty side space around the model's
full travel. Uncertain margins and explicit `fit` keep the full width. The
opening cards are checked separately from their source shots. A failed pair
falls back to the original opening, not an unverified detail crop.

## Completion versus release approval

Upgrade the bucket controller and package worker together while idle. Each
supervised invocation, including a targeted retry, gets a new `--run-id`.
Exit zero means the worker completed its report, **not** that a cut passed.
The controller rejects a nonzero exit or an incomplete, stale, mismatched or
unrecognised receipt. It verifies the SHA-256 of staged videos and the issued
posting plan before the first upload. No old receipt is accepted as a fallback.
A pre-upgrade partial run without this data needs operator review before retry.

`DONE.json` means processing closed, not permission to post. Check `run_id`,
`release_counts` and the per-item `release_status` in the day record:

- `AWAITING_APPROVAL`: passed the automated gates; a person must still sign off.
- `REVIEW_ONLY`: private draft; no branded export or upload kit. Even `--force`
  cannot approve it. Fix the edit and review a new build.
- `HELD`: creative rejection without a video. If all cuts are held, `HELD.json`
  closes the day without consuming an attempt.
- `FAILED`: a technical failure. Retry just the failed items. A partial close at
  the attempt limit names missing cuts in `gave_up_on`.

The day record describes delivery time. The **current local posting plan** is
where a human grants `APPROVED` after watching the export. Sign-off checks the
completed package, item and SHA-256 of the actual file (branded when present).
Changing the bytes under the same filename requires a new review. No platform
upload is performed by this command. A lock file left on disk is not itself
an active OS lock; do not delete the guard to bypass a running worker.

## Logs

| File | What |
|---|---|
| `/opt/alpha_titans/logs/cycle.log` | one line per pass started |
| `/opt/alpha_titans/logs/claude_cycle.log` | Claude Code's report for each pass |
| `/opt/alpha_titans/logs/p63-YYYYMMDD.log` | the full pipeline log for one day |

## Still to confirm with the owner

- **Claude Code install.** It comes from npm (`@anthropic-ai/claude-code`) or
  Anthropic's installer; neither registry is on the approved internet list.
  Ask for it to be installed, or for that site to be added. Until then the
  script runs the pass without it (same result, no report).
- **Writing to `finished/`** uses the VM's service account. In October its
  storage scope was read-only; the owner says writing is now allowed. Check
  with `--dry-run` and one real pass.
- **Auto-shutdown.** A pass keeps the CPU busy, which counts as activity.
  Cron only runs while the VM is on.
