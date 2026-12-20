# Architecture

This document was verified against the code on 19 December 2026 (`server/agents/graph.py` and `server/agents/teams.py`).

## Data flow

```
camera ──► Cloud Storage  clean/YYYY/MM/DD/
               │
               ▼   cron: every 15 min and @reboot
           VM: deploy/vm/claude_cycle.sh ──► server/cloud/bucket_cycle.py
               │   finds days with no finished/ folder; one run at a time (process lock);
               │   retry record per day, so a failing day cannot block later days
               ▼
           agents.runner package  (one job = 1 long video + 3-5 Shorts)
               │
               ▼   LangGraph StateGraph, SQLite checkpoint after every node
           19 agents ──► FFmpeg / FFprobe render ──► visual review ──► critic
               │                                         ▲
               │              REVISE (targeted, ≤3) ─────┘
               ▼
           delivery: validate outputs ──► Cloud Storage  finished/YYYY/MM/DD/
               │
               ▼
           Mission Control (read-only) + human approval ──► a person publishes
```

## Model routing (`server/agents/tools/llm_tools.py`)

| Route | Used for |
|---|---|
| **Claude Opus 5.5** (preferred when a key is set) | vision, visual_review, shot_check, content_strategy, story, editing_director, title, caption, thumbnail |
| **Groq `openai/gpt-oss-20b`** (OpenAI-compatible) | research, voiceover, music, animation, transition; and the primary route when no Claude key is set |
| **Gemini flash-lite** | Vision fallback |
| **Deterministic fallback** | Every agent, whenever no model answers |
| **Zero-spend guard** (`tools/spend_guard.py`) | `AT_ZERO_SPEND=1` refuses every non-local call before it is sent |

## The 19 agents

**AI** means the agent calls a model and falls back to rules when no model answers. **TOOL** means deterministic code.

| # | Agent | Team | Kind | Input → output | Engine |
|---|---|---|---|---|---|
| 1 | Clip Analysis | Footage Analyst | TOOL | clips → measurements (motion, frozen/still stretches, duplicates) | FFmpeg / FFprobe |
| 2 | Vision | Footage Analyst | AI | measurements + frames → moments with pickup / contact / release / result times, hand visibility | Claude (Gemini fallback) + temporal scan |
| 3 | Research | Creative Director | AI | footage analysis → research notes | Groq (+ optional web search) |
| 4 | Content Strategy | Creative Director | AI | analysis + research → angle, audience, hook | Claude |
| 5 | Story | Creative Director | AI | strategy + timed moments → story card | Claude |
| 6 | Voiceover | Audio Designer | AI | story → narration script (off for a faceless channel) | Groq |
| 7 | Music | Audio Designer | AI | story → music spec (licence-free library or composed in code) | Groq + local library |
| 8 | Animation | Creative Director | AI | story → visual direction | Groq |
| 9 | Transition | Video Editor | AI | story → transitions | Groq |
| 10 | Caption | Video Editor | AI | story → on-screen words, chapter labels | Claude |
| 11 | Editing Director | Video Editor | AI | everything above → edit plan; 3 candidate plans; targeted revisions; creative review; join checks | Claude + rule checks |
| 12 | Render | Video Editor | TOOL | edit plan → MP4 (16:9 and 9:16) | FFmpeg |
| 13 | Visual Review | Production Manager | AI | rendered frames → shot-by-shot review | Claude (vision) |
| 14 | Critic | Production Manager | TOOL | MP4 + review → PASS / REVISE / ESCALATE | rules and measurements |
| 15 | Thumbnail | Branding Designer | AI | frames → thumbnail / cover | Claude (vision) |
| 16 | Title | Growth Strategist | AI | story → title options | Claude |
| 17 | Publishing | Distribution & Analytics | TOOL | package → platform export pack (never publishes) | deterministic |
| 18 | Performance | Distribution & Analytics | TOOL | channel data → report, or "cannot know yet" | BigQuery (read-only) |
| 19 | Learning | Distribution & Analytics | TOOL | report + creative feedback → lessons for the next brief | deterministic |

That makes 13 AI agents and 6 TOOL agents.

### Teams

The 8 teams in `teams.py` group 33 roles:

- 19 graph agents
- 14 deterministic steps that run inside them (for example the footage report, the end card, the music check)
- 1 planned role: publishing after approval

## Graph order and routing

```
clip_analysis → (vision ‖ research) → content_strategy → story → voiceover → music
  → animation → transition → caption → editing_director
editing_director → render | hold (creative HOLD → review copy only) | previous (keep the earlier plan)
render → visual_review → critic
critic → finish | revise (back to editing_director) | escalate
finish / escalate → thumbnail → title → publishing → performance_analysis → learning → END
```

## Quality thresholds (unchanged)

| Gate | Threshold | Notes |
|---|---|---|
| Creative review | 75 | `creative_hook.REVIEW_MINIMUM` |
| Critic pass | 80 | `critic.DEFAULT_PASS_THRESHOLD`. 65 applies only in the explicit review-off measurement mode. |
| Excellence target | 90 | A goal, not a gate. It is not enforced in code. |

### Critic dimensions and weights

| Dimension | Weight |
|---|---|
| Subject visible | 20 |
| Build progression | 20 |
| Pace | 15 |
| Hook in the first 3 s | 10 |
| Continuity | 10 |
| Model visible | 10 |
| Variety | 5 |
| Payoff | 5 |

### Critic technical checks

All of these are blocking:

- clean decode
- frame count
- resolution
- frame rate
- duration
- black frames
- audio stream
- loudness

## Storage

The SQLite store, `outputs/_agents/state.db`, has two tables:

- `artifacts`: typed outputs per agent and revision
- `traces`: one row per node attempt, with tool calls, model routes and estimated cost

LangGraph checkpoints let an interrupted run resume.
