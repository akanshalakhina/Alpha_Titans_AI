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
        │  run the 19-agent pipeline (python3 -m agents.runner run)
        │  Groq / Gemini answer; Claude answers when they fail
        ▼
.../P63_Alpha_Titans/finished/YYYY/MM/DD/   p63-YYYYMMDD.mp4, _thumb.jpg,
                                            _youtube.txt, DONE.json (last)
also copied to /opt/alpha_titans/work/p63-YYYYMMDD/ for Sachi
```

## One-time setup on the VM

Everything goes under `/opt/alpha_titans/`, where the user can write.

```bash
cd /opt/alpha_titans
git clone https://github.com/akanshalakhina/ContentSystem-Alpha-Titans.git app
cd app && git checkout dev-2
python3 -m pip install --user -r requirements.txt   # skip what is installed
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
