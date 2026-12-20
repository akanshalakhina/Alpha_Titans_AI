# Testing

Every test here runs offline. None needs an API key or network access: models are injected as fakes, and FFmpeg runs locally.

## Suites

Run each suite on its own from the repository root, with `AT_ZERO_SPEND=1` set. Then a missed mock cannot reach a paid API.

| Suite | Command | Needs |
|---|---|---|
| Agents | `python -m pytest tests/agents -q --ignore=tests/agents/test_checkagent_replay.py` | FFmpeg on `PATH` |
| Backend | `python -m pytest tests/backend -q` | FFmpeg; fixtures in `tests/fixtures/` |
| Cloud | `python -m pytest tests/cloud -q` | nothing (fakes for the bucket, VM and queue) |
| Data layers | `python -m pytest tests/datalayers -q` | nothing |
| Research | `python -m pytest tests/research -q` | nothing |
| Frontend | `node --test tests/frontend/*.test.mjs` | Node 18+ |
| End-to-end | `python -m pytest tests/e2e -q` | Playwright plus a browser (`pip install playwright && playwright install chromium`) |

Running everything at once (`pytest tests`) fails to collect, because `tests/backend/test_api.py` and `tests/cloud/test_api.py` share a module name.

## Excluded test

**`tests/agents/test_checkagent_replay.py`**

- **What it does:** it replays a recorded production run and matches every model call by agent and call number.
- **Why it is excluded:**
  - The recording predates the current editing director, and the upgrade adds model calls on purpose: candidate plans, join checks and one re-ask. So the call count no longer matches.
  - Re-recording it makes real model calls. That costs roughly $0.5–1 and needs the owner's approval.
- **Status:** the test file is kept unchanged. It should be re-recorded once the upgrade is accepted.

## Zero-cost testing layers

| Layer | What it proves | Cost |
|---|---|---|
| L0 Unit and flow tests | All logic, with injected fake models | $0 |
| L1 Saved responses | Reuse of cached answers while prompts and inputs are unchanged | $0 |
| L2 Deterministic end-to-end | Full pipeline on real footage with every model blocked: plan, render, joins, packaging | $0 |
| L3 Local open models | The same pipeline against a local OpenAI-compatible server (Ollama or llama.cpp), selected through `AT_LLM_BASE_URL` / `AT_VISION_BASE_URL` | $0 API |
| L4 Paid models | Real quality measurement | **paid: owner approval only** |

Scores from a small local model are not comparable with Claude Opus scores. Never present them as quality evidence.

## Windows notes

- Put FFmpeg's `bin` folder on `PATH` for the Python process. Without it, about 1,300 agent tests error in `conftest._make_clip`.
- If `C:` is short of space, redirect `TMP` and `TEMP` and pass `--basetemp` to a folder on a larger drive.
