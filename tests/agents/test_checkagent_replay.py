"""
CheckAgent replay (Stage 2): a real production, played back with no network.

cassettes/full_run.json holds every model call one real run made - Groq for
the reasoning agents, Gemini for Vision, the shot check and the Visual
Reviewer - recorded over the same two synthetic clips this suite generates.
Replaying it drives the CURRENT code through the whole graph with those
exact replies, so a change that stops an agent reading a reply the real
model really gives fails here, not in production.

    record (spends real quota, needs .env):
        AT_RECORD_CASSETTE=1 python -m pytest \
            tests/agents/test_checkagent_replay.py -k record -s
    replay (no key, no network - this is what CI runs):
        python -m pytest tests/agents/test_checkagent_replay.py

A call is matched by (agent, n): the n-th call that agent made, not by the
prompt, because prompts carry ffmpeg measurements that differ slightly
between ffmpeg builds. A prompt that no longer hashes the same is reported
as drift, not failed.

Re-record after changing a prompt on purpose, or when the replay test says
an agent now makes a different number of calls.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

pytest.importorskip("checkagent")

from checkagent.replay.cassette import Cassette  # noqa: E402

from agents.artifacts import JobSettings  # noqa: E402
from agents.runner import make_job, run_job  # noqa: E402
from agents.trace import shared_tracer  # noqa: E402

from _checkagent_bridge import (Replay, RecordingLLM,  # noqa: E402
                                use_project_models)

HERE = Path(__file__).resolve().parent
CASSETTE = HERE / "cassettes" / "full_run.json"
EXPECT = HERE / "cassettes" / "full_run.expect.json"
CALM, LIVELY = "01_calm.mp4", "02_lively.mp4"
# one id for recording and replay: prompts may carry it
JOB_ID = "replayjob"

SETTINGS = JobSettings(
    orientation="horizontal", resolution="720p", quality="draft",
    target_seconds=10.0, domain="a LEGO gearbox build",
    instruction="A short highlight of the gearbox build with captions")


@pytest.fixture
def production_env(monkeypatch):
    """The same switches for recording and replay, so both take one path.

    The shot check and the Visual Reviewer are ON (the rest of the suite
    turns them off), so the Gemini calls are on the tape. Lyria and web
    search are OFF: they call out without going through LLMClient, so a
    replay could not serve them."""
    monkeypatch.setenv("AT_SHOT_CHECK", "1")
    monkeypatch.setenv("AT_CREATIVE_REVIEW", "off")  # pre-gate recording and routing mocks
    monkeypatch.setenv("AT_TEMPORAL_ANALYSIS", "off")  # historical recordings
    monkeypatch.setenv("AT_VISUAL_REVIEW", "1")
    monkeypatch.delenv("AT_MUSIC_PROVIDER", raising=False)
    monkeypatch.delenv("AT_SEARCH_API_KEY", raising=False)
    # The tape was recorded before the 4s cut cap and the music library
    # existed; with them on, the same replies make a different (passing)
    # cut, so the replay would no longer check the run that was recorded.
    # Re-recording (AT_RECORD_CASSETTE=1) lets these go back to defaults.
    monkeypatch.setenv("AT_MAX_CUT", "0")
    monkeypatch.setenv("AT_VISUAL_HOOK", "off")  # tape predates the image pair
    monkeypatch.setenv("AT_MUSIC_LIBRARY", "off")
    # The tape predates checking every draft of a story job (20 Dec):
    # with it on, the second draft asks for a shot check it never recorded.
    monkeypatch.setenv("AT_INSPECT_ALL", "off")


def _job(root: Path, lively_clip, calm_clip, job_id: str):
    src = root / "src"
    src.mkdir(parents=True, exist_ok=True)
    shutil.copy2(lively_clip, src / LIVELY)
    shutil.copy2(calm_clip, src / CALM)
    job = make_job(src=src, job_id=job_id, root=root, settings=SETTINGS)
    (Path(job.build_dir) / "agent_settings.json").write_text(
        job.settings.model_dump_json(indent=2))
    return job


def _outcome(job, final: dict) -> dict:
    """What a run did, agent by agent, in a form two runs can be compared on."""
    spans = shared_tracer(outputs=Path(job.build_dir).parent) \
        .for_job(job.job_id)
    agents: dict[str, list] = {}
    for s in sorted(spans, key=lambda s: s["seq"]):
        agents.setdefault(s["agent"], []).append(
            {"status": s["status"],
             "degraded": bool(s.get("fallback_used"))})
    return {"status": final.get("status"), "agents": agents}


# ---------------------------------------------------------------- record

@pytest.mark.skipif(os.environ.get("AT_RECORD_CASSETTE") != "1",
                    reason="records with real models; set AT_RECORD_CASSETTE=1")
def test_record_a_real_run(production_env, monkeypatch, agent_root,
                           lively_clip, calm_clip, pool):
    # conftest empties every model setting before each test; put this
    # machine's back for this one test, from .env, without printing them
    use_project_models(monkeypatch)

    job = _job(agent_root, lively_clip, calm_clip, JOB_ID)
    llm = RecordingLLM(test_id="tests/agents/test_checkagent_replay")
    assert llm.available()

    # The tape is saved even when the run crashes: a crash on real replies
    # is the most useful thing to be able to replay.
    final, crash = {}, None
    try:
        final = run_job(job, llm=llm, pool=pool, root=agent_root)
    except Exception as exc:                          # noqa: BLE001
        crash = f"{type(exc).__name__}: {exc}"
        final = {"status": "crashed"}
    finally:
        cassette = llm.recorder.finalize()
        CASSETTE.parent.mkdir(exist_ok=True)
        cassette.save(CASSETTE)
        EXPECT.write_text(json.dumps(_outcome(job, final), indent=2) + "\n",
                          encoding="utf-8")
    errors = [i.request.body for i in cassette.interactions
              if i.response.status == "error"]
    print(f"\nrecorded {len(cassette.interactions)} calls, "
          f"status {final.get('status')}, failed calls {errors}")
    assert crash is None, f"the recorded run crashed: {crash}"


# ---------------------------------------------------------------- replay

@pytest.mark.skipif(not CASSETTE.exists(), reason="no cassette recorded yet")
def test_a_recorded_run_replays_the_same_way(production_env, agent_root,
                                             lively_clip, calm_clip, pool):
    cassette = Cassette.load(CASSETTE)
    assert cassette.verify_integrity(), "the cassette was edited by hand"
    expect = json.loads(EXPECT.read_text(encoding="utf-8"))
    replay = Replay(cassette)

    job = _job(agent_root, lively_clip, calm_clip, JOB_ID)
    final = run_job(job, llm=replay.client(), pool=pool, root=agent_root)
    got = _outcome(job, final)
    assert expect["status"] != "crashed", (
        "the recording itself crashed; fix that and re-record")

    if replay.drift:
        print(f"\nprompt drift (not a failure): {replay.drift}")
    assert not replay.mismatches, (
        f"calls the recording never made: {replay.mismatches} - an agent "
        f"now asks the model more often; re-record if that is intended")
    # The tape predates "no narration means no voiceover call": with the
    # setting at "none" that recorded call is expected to go unused.
    unused = [u for u in replay.unused()
              if not (u[0] == "voiceover" and job.settings.voiceover == "none")]
    assert not unused, (
        f"recorded calls never asked for: {unused} - an agent now "
        f"asks less often; re-record if that is intended")
    assert got["status"] == expect["status"]
    assert got["agents"] == expect["agents"], (
        "an agent took a different path on the same model replies")
