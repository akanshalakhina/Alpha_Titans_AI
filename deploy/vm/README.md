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
