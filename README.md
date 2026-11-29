# Alpha Titans

**An AI video editor for LEGO build videos: raw phone footage in, a checked, YouTube-ready video out.**

You upload clips and a short brief. A team of 19 AI agents plans the edit,
picks the best moments, adds captions and music, renders the video and
checks it, sending weak shots back to be re-cut. You download the video, a
thumbnail and a YouTube upload sheet. Nothing is ever posted to YouTube
automatically.

A second team of 8 data agents reads the channel's real YouTube numbers from
BigQuery and turns them into lessons that a person approves before the next
video uses them.

`Python 3.11` · `FastAPI` · `LangGraph` · `ffmpeg` · `Groq` · `Gemini` · `Lyria` · `BigQuery` · `Google Cloud`

---

## How it works

```mermaid
flowchart TD
    U(["Clips + brief"]) --> F["Footage<br/>measure and see the clips"]
    F --> C["Creative<br/>message and story order"]
    C --> S["Sound<br/>narration text, music mood"]
    S --> E["Edit<br/>pick the best seconds"]
    E --> R["Render<br/>make the MP4"]
    R --> Q{"Quality<br/>score shots, check file"}
    Q -- "weak shot: re-cut (max 2)" --> E
    Q -- "pass" --> P["Publish<br/>thumbnail, title, sheet"]
    P --> L["Learning<br/>results become lessons"]
    D[("BigQuery<br/>channel numbers")] --> DL["Data Layers<br/>8 agents"] --> L
    L -. "approved lessons, next video" .-> C
```

Agents do not call each other. Each one reads what earlier agents wrote to a
shared store, does one job with an AI model or plain code, and writes back its
result and its reason. LangGraph runs them in order, saves progress after
every step (a crash resumes), and handles the re-cut loop. If a model fails,
the agent falls back to a simple rule and marks its result, so a video is
still made.

## The agents

| Team | Agents (built) | Model | Planned |
|---|---|---|---|
| Footage | Clip Analysis, Vision | code, Gemini | Shot Selector |
| Creative | Research, Content Strategy, Story | search API, Groq | Hook |
| Sound | Voiceover, Music | Groq (+ Lyria composes) | Sound Design |
| Edit | Animation, Transition, Caption, Editing Director | Groq (+ Gemini picks the clearest moment) | — |
| Render | Rendering | ffmpeg | Look & Speed, Formats & End Card |
| Quality | Visual Reviewer, Critic | Gemini, code | Features, Calibrator |
| Publish | Thumbnail, Title, Publishing | Groq, code | Drift Watch |
| Learning | Performance, Learning | code | Metrics, Knowledge Base |
| Insight | — | — | Collector, Classifier, Opportunity, Patterns |

**Data Layers** (`server/datalayers/`), with a checker after each step:

| Agent | Does |
|---|---|
| Source Loader | reads the channel's daily YouTube numbers from BigQuery, untouched |
| Cleaner | one row per video per day; every video judged on its first 7 days |
| Enricher | tags each title's hook and topic (Groq) |
| Analytics Builder | one row per video, groups, and the file the Learning agent reads |
| Feature Analyst | measures each published video: length, opening energy, shots |
| Opening Reviewer | Gemini looks at each video's first 2 seconds |
| Pattern Miner | compares groups; keeps only lessons that survive removing each group's best video |
| Why Writer | explains in plain sentences, citing only those lessons |

Feature Analyst and Opening Reviewer need the channel's MP4s in
`data/channel_videos/` (download them from YouTube Studio).

## Run it locally

Requirements: Python 3.9+ (built on 3.11) and ffmpeg with ffprobe on `PATH`
(`winget install Gyan.FFmpeg`).

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
run.bat
```

On macOS or Linux use `source .venv/bin/activate`, `cp` and `./run.sh`.

| Page | Address |
|---|---|
| Studio (make a video; Agents screen) | http://127.0.0.1:8000 |
| Mission Control (live team map, Data Layers) | http://127.0.0.1:8000/mission |
| Health check | http://127.0.0.1:8000/api/v2/health |

Data layers from the command line (needs `gcloud auth login` once):
`cd server && python -m datalayers.run`

## Tests

```bash
python -m pytest tests/agents -q
python -m pytest tests/datalayers -q
python -m pytest tests/backend -q
cd server && python -m pytest ../tests/cloud -q
node --test tests/frontend/
```

Run `tests/agents` and `tests/cloud` separately, and keep ffmpeg on `PATH`.

`pip install -r requirements-dev.txt` adds CheckAgent, which runs
`tests/agents/test_checkagent_contract.py`: every Groq agent must use a good
model reply, and survive a failed or unusable one (rate limit, server error,
cut-off or non-JSON reply) with a degraded result that names its fallback.
Without CheckAgent that file is skipped.

It also runs `tests/agents/test_checkagent_replay.py`, which replays
`tests/agents/cassettes/full_run.json` - every Groq and Gemini reply from one
real production - through the whole graph with no key or network, and fails
if any agent now takes a different path on those replies. Re-record it after
changing a prompt on purpose (spends real quota, reads `.env`):
`AT_RECORD_CASSETTE=1 python -m pytest tests/agents/test_checkagent_replay.py -k record -s`

`tests/agents/test_checkagent_safety.py` throws CheckAgent's 50 injection and
jailbreak probes at the render boundary, the on-screen text and the prompts,
assuming a model that obeys them. The guard it tests lives in
`server/agents/tools/untrusted.py`.

`tests/agents/test_checkagent_judge.py` asks a second model to grade what the
agents actually wrote - story, narration, captions, title and the Why
summary - on this machine's newest real productions, three times each, and
writes every score and reason to `outputs/_judge/`. A calibration test first
checks the judge marks bad samples down. It spends quota (about 20 calls),
so it runs only when asked:
`AT_JUDGE=1 python -m pytest tests/agents/test_checkagent_judge.py -s`
(`AT_JUDGE_JOB_IDS=<id>,<id>` picks the productions).

`tests/agents/test_checkagent_workflow.py` checks whole productions as one
trace: every agent runs after what it depends on (read off the compiled
graph), each re-cut is a full lap and never more than two, a run ends "done"
only when its last critique passed, and one production stays inside Groq's
free-tier limits.

## Deployment

The cloud setup lives in [`deploy/cloud/`](deploy/cloud): systemd units for the
control and worker machines, and example settings files
(`control.env.example`, `worker.env.example`). Docker users can run
`docker compose up --build` (ffmpeg is included in the image).

Built by **Akansha**.
