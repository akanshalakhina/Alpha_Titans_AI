# Alpha Titans: content engine

Alpha Titans turns one day of raw LEGO and robotics build footage into a finished long-form YouTube video (1920×1080) and vertical Shorts (1080×1920).

A LangGraph team of 19 agents analyses the footage, plans the story, edits, renders with FFmpeg and checks the result. **Nothing is published automatically:** every item waits for a person's approval.

| | |
|---|---|
| Language | Python 3.11 (backend, agents), plain JavaScript (UI) |
| Orchestration | LangGraph `StateGraph` with SQLite checkpoints |
| Media | FFmpeg / FFprobe (must be on `PATH`) |
| Models (optional) | Claude Opus 5.5, Groq `gpt-oss-20b`, Gemini (vision fallback). Every agent also has a deterministic fallback. |
| Cloud | Google Cloud Storage bucket plus one Compute Engine VM running a cron cycle |

## Contents

1. [Repository layout](#repository-layout)
2. [Prerequisites](#prerequisites)
3. [Install](#install)
4. [Configure](#configure)
5. [Run locally](#run-locally)
6. [Run the tests (offline, zero spend)](#run-the-tests-offline-zero-spend)
7. [Deploy to the VM](#deploy-to-the-vm)
8. [Documentation](#documentation)
9. [Limitations](#current-limitations)

## Repository layout

```
server/                 Python backend
  main.py               FastAPI app: UI, uploads, builds, Mission Control API
  agents/               the 19 agents, LangGraph graph, runner, package builder
    graph.py            the StateGraph: nodes, revise loop, hold/escalate paths
    runner.py           CLI: `python -m agents.runner package --src ... --job-id ...`
    package.py          one day = 1 long video + Shorts, per-item retries
    teams.py            the 8 functional teams shown in Mission Control
    mission.py          Mission Control read model (read-only)
    tools/              LLM client, spend guard, temporal scan, build state, render tools ...
  cloud/bucket_cycle.py scheduler: finds new days in the bucket, runs them, delivers
  datalayers/           BigQuery channel data (read-only)
pipeline/build_video.py FFmpeg render engine (cuts, joins, captions, music, mastering)
frontend/               studio UI, Mission Control (mission.html), cloud page
deploy/vm/              VM cycle (cron), env template, staging scripts
tests/                  agents, backend, cloud, datalayers, research, e2e, frontend
docs/handover/          architecture, deployment, troubleshooting, limitations, changelog
```

## Prerequisites

- Python 3.11 or later
- FFmpeg and FFprobe on `PATH`:
  - Windows: `winget install Gyan.FFmpeg`
  - Debian/Ubuntu: `sudo apt install ffmpeg`
- Node.js 18 or later, only for the frontend unit tests
- Optional, for cloud work: Google Cloud SDK (`gcloud`)

## Install

```bash
python -m venv .venv
. .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-dev.txt   # pytest, Playwright, for the tests
```

## Configure

```bash
cp .env.example .env
```

Every setting is optional. With no keys at all, every agent uses its deterministic fallback and the whole pipeline still renders a video.

| Setting | Purpose |
|---|---|
| `AT_ZERO_SPEND=1` | **Development default.** Blocks every paid call (models, web search, music, BigQuery, VM start) before it is sent. Local endpoints (`localhost`) stay allowed. |
| `AT_LLM_PROVIDER`, `AT_LLM_BASE_URL`, `AT_LLM_MODEL`, `AT_LLM_API_KEY` | Text model. OpenAI-compatible, so it can point at Groq or at a local server such as Ollama. |
| `AT_VISION_*` | Vision model for frame analysis. |
| `ANTHROPIC_API_KEY` / `AT_FALLBACK_*` | Claude, preferred for judgement-heavy agents. `AT_PREFER_CLAUDE=off` disables the preference. |
| `AT_UPLOADS_DIR`, `AT_OUTPUTS_DIR` | Where footage and renders live. Put them on a large disk. |

Never commit `.env`; it is git-ignored. The VM uses its own `vm.env` (template: `deploy/vm/vm.env.example`).

## Run locally

Studio UI and API on one port:

```bash
./run.sh                    # Windows: run.bat     → http://127.0.0.1:8000
```

Mission Control (live view of agents and teams) is at `http://127.0.0.1:8000/mission.html`.

Build a full package (long video and Shorts) from a folder of clips, without the UI:

```bash
cd server
AT_ZERO_SPEND=1 python -m agents.runner package --src /path/to/day_clips --job-id demo-001
```

Outputs are written under `outputs/<job-id>/`, with a `package.json` report.

## Run the tests (offline, zero spend)

Run each suite on its own, from the repository root. Two suites share a module name (`test_api.py`), so one combined `pytest tests` fails to collect.

```bash
export AT_ZERO_SPEND=1
python -m pytest tests/agents  -q --ignore=tests/agents/test_checkagent_replay.py
python -m pytest tests/backend -q
python -m pytest tests/cloud   -q
python -m pytest tests/datalayers tests/research -q
node --test tests/frontend/*.test.mjs
```

- `test_checkagent_replay.py` replays a recorded run made with older prompts. It is excluded on purpose; see `docs/handover/TESTING.md`.
- No test needs an API key or network access. Models are injected and FFmpeg runs locally.
- On Windows with a small `C:` drive, set `TMP` and `TEMP` to a folder on a larger drive and pass `--basetemp`.

## Deploy to the VM

Production runs from `/opt/alpha_titans/app` on the VM. cron runs `deploy/vm/claude_cycle.sh` every 15 minutes and at boot.

Upgrades are first copied to an **isolated staging folder** (`/opt/alpha_titans/staging/app`), which has its own outputs and never touches production jobs.

Full steps, hash verification and rollback are in `docs/handover/DEPLOYMENT.md`.

## Documentation

| Document | What it covers |
|---|---|
| `docs/handover/ARCHITECTURE.md` | System, data flow, the 19 agents and 8 teams |
| `docs/handover/DEPLOYMENT.md` | VM layout, staging, sync, verification, rollback |
| `docs/handover/TESTING.md` | Test suites, zero-spend testing layers, exclusions |
| `docs/handover/TROUBLESHOOTING.md` | Common failures and fixes |
| `docs/handover/LIMITATIONS.md` | What is not done or not yet measured |
| `docs/handover/CHANGELOG.md` | Version history and recent improvements |

## Current limitations

The full list is in `docs/handover/LIMITATIONS.md`. The main points:

- **The December 2026 upgrade has not been measured on paid model runs.** The best measured critic score so far is 71.8, for a manually selected cut. The release bar is 80; the excellence target is 90.
- **Publishing is manual.** The system prepares export packs only.
- **Local open models run only on CPU on the development laptop.** They are good for plumbing tests, not for quality judgements.
