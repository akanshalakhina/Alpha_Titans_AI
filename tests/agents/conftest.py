"""
Shared setup for the Phase 1 agent tests.

Every session gets its own uploads/outputs root so nothing here can touch a
real build. Small real clips are synthesised with ffmpeg rather than shipped,
so the suite stays fast and the fixtures directory does not grow.

No test requires an API key. The EditingDirector's LLM is exercised through an
injected transport, which is the only place a mock appears: the ffmpeg work,
the measurements, the renders and the critic's inspection are all real.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_TMP = Path(tempfile.mkdtemp(prefix="at_agents_"))

os.environ["AT_UPLOADS_DIR"] = str(_TMP / "uploads")
os.environ["AT_OUTPUTS_DIR"] = str(_TMP / "outputs")
os.environ["AT_MUSIC_DIR"] = str(_TMP / "music")
# The suite was written before shots were checked by looking at them and
# before the stock graphics became opt-in; its fake models answer every
# call alike, so it runs with the earlier behaviour. test_shot_check.py
# and test_overlays.py cover the new defaults explicitly.
os.environ["AT_SHOT_CHECK"] = "0"
os.environ["AT_STOCK_GRAPHICS"] = "1"
# the Visual Reviewer asks the (injected) model about the rendered video;
# older tests script exact model replies, so it is off unless a test turns
# it on (test_visual_review.py does)
os.environ["AT_VISUAL_REVIEW"] = "0"
# lessons a person approved on THIS machine must not change a test's prompt
os.environ["AT_CHANNEL_LESSONS"] = "0"
os.environ.pop("AT_VISION_API_KEY", None)
os.environ.pop("AT_LLM_API_KEY", None)

sys.path.insert(0, str(ROOT / "server"))

import config  # noqa: E402

config.ensure_dirs()

# Popping the keys above is not enough on its own. `config` loads the
# project's .env on import - the two lines above run BEFORE that import -
# and it uses `os.environ.setdefault`, so a real key in .env is put straight
# back. On a machine with credentials configured, `LLMClient()` then
# reported itself available and the fallback tests made live API calls and
# failed, asserting a deterministic result against a reasoned one. Clearing
# per test happens after every import, so nothing can re-inject them.
_LLM_ENV = ("AT_LLM_API_KEY", "AT_VISION_API_KEY", "AT_LLM_PROVIDER",
            "AT_LLM_MODEL", "AT_LLM_BASE_URL", "AT_VISION_PROVIDER",
            "AT_VISION_MODEL", "AT_VISION_BASE_URL",
            # the Claude fallback is a model too
            "AT_FALLBACK_API_KEY", "ANTHROPIC_API_KEY", "AT_FALLBACK_MODEL",
            "AT_FALLBACK_BASE_URL",
            # a local .env choosing the Claude composer must not change what
            # the tests render; a test that wants it sets it itself
            "AT_MUSIC_PROVIDER")


@pytest.fixture(autouse=True)
def _no_ambient_model():
    """No test here may reach a real model. Injected transports still work."""
    saved = {k: os.environ.pop(k, None) for k in _LLM_ENV}
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v

@pytest.fixture(autouse=True)
def _own_music_history(monkeypatch, tmp_path):
    """Each test starts with no record of tracks earlier tests used."""
    monkeypatch.setenv("AT_MUSIC_HISTORY", str(tmp_path / "music_history.json"))
    monkeypatch.setenv("AT_SCORE_HISTORY", str(tmp_path / "score_history.json"))

@pytest.fixture(autouse=True)
def _no_channel_insights(monkeypatch):
    """Prompts in tests must not change with the real channel's numbers.
    A test that wants them sets AT_CHANNEL_INSIGHTS itself."""
    monkeypatch.setenv("AT_CHANNEL_INSIGHTS", "off")


from agents.artifacts import (ClipAnalysis, ClipAnalysisSet, ClipMotion,  # noqa: E402
                              ClipTechnical, ClipUsability)
from agents.render_pool import MediaPool  # noqa: E402
from agents.tools.llm_tools import LLMClient, LLMReply  # noqa: E402

FFMPEG = os.environ.get("AT_FFMPEG", "ffmpeg")


# ------------------------------------------------------------ real media

def _make_clip(path: Path, source: str, seconds: float = 6.0,
               size: str = "320x240") -> Path:
    """Render a real, decodable clip with ffmpeg."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path
    cmd = [FFMPEG, "-nostdin", "-v", "error", "-y",
           "-f", "lavfi", "-i", f"{source}=s={size}:r=30:d={seconds}",
           "-c:v", "libx264", "-preset", "ultrafast", "-crf", "30",
           "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, check=True, capture_output=True)
    return path


@pytest.fixture(scope="session")
def media_root() -> Path:
    d = _TMP / "media"
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture(scope="session")
def lively_clip(media_root) -> Path:
    """A busy clip: a moving test pattern reads high on YDIF."""
    return _make_clip(media_root / "lively.mp4", "testsrc2")


@pytest.fixture(scope="session")
def calm_clip(media_root) -> Path:
    """A calm but genuinely ALIVE clip - the shape a weak hook has.

    A slowly drifting gradient: nearly every frame differs (so the pipeline's
    live-share floor keeps it, exactly as it keeps a locked-off interview)
    while the per-frame change is small. Measured on this machine it reads
    ~0.99 mean YDIF against the lively clip's ~5.9, which is the contrast the
    hook tests depend on.

    An earlier attempt used temporal noise on flat colour; x264 removed the
    noise entirely and the clip measured as genuinely static, so the pipeline
    correctly rejected it as dead. The encoder has to be survivable for the
    fixture to mean anything.
    """
    path = media_root / "calm.mp4"
    if path.exists():
        return path
    subprocess.run(
        [FFMPEG, "-nostdin", "-v", "error", "-y",
         # FFmpeg randomises both colours and gradient direction by default.
         # Pin the source so the same slow opening is evaluated on every run.
         "-f", "lavfi", "-i",
         "gradients=s=320x240:r=30:d=6:speed=0.02:seed=42:c0=0x304050:c1=0xb4c4d4",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
         "-pix_fmt", "yuv420p", str(path)],
        check=True, capture_output=True)
    return path


@pytest.fixture
def clip_dir(tmp_path, lively_clip, calm_clip) -> Path:
    """A source folder in the pipeline's numeric-prefix convention."""
    d = tmp_path / "clips"
    d.mkdir()
    import shutil
    shutil.copy2(calm_clip, d / "01_calm.mp4")       # calm one FIRST
    shutil.copy2(lively_clip, d / "02_lively.mp4")
    return d


@pytest.fixture
def agent_root(tmp_path) -> Path:
    """An isolated uploads/outputs root for one test."""
    (tmp_path / "uploads").mkdir(exist_ok=True)
    (tmp_path / "outputs").mkdir(exist_ok=True)
    return tmp_path


@pytest.fixture
def pool():
    p = MediaPool(max_workers=2, name="test")
    yield p
    p.close()


# ------------------------------------------------------- synthetic input

def make_clip_analysis(clip_id: str, duration: float = 10.0,
                       mean_ydif: float = 5.0, live_share: float = 0.99,
                       orientation: str = "horizontal",
                       usable: bool = True,
                       series: list[float] | None = None) -> ClipAnalysis:
    """A ClipAnalysis with a controllable motion series.

    The series matters: best_window scans it, so a test that wants the
    liveliest window at a known offset can put it there.
    """
    rate = 10.0
    n = int(duration * rate)
    series = series if series is not None else [mean_ydif] * n
    return ClipAnalysis(
        clip_id=clip_id, path=f"/tmp/{clip_id}",
        technical=ClipTechnical(
            duration=duration, coded=(1920, 1080), display=(1920, 1080),
            fps=30.0, codec="h264", orientation=orientation),
        motion=ClipMotion(
            sample_fps=rate, mean_ydif=mean_ydif,
            max_ydif=max(series) if series else mean_ydif,
            live_share=live_share, freeze_runs=[], freeze_share=0.0,
            ydif_series=series, measured=True),
        usability=ClipUsability(usable=usable,
                                reason="" if usable else "nothing changes in it"),
    )


@pytest.fixture
def clip_set() -> ClipAnalysisSet:
    """Two usable clips: a calm one first, a lively one second."""
    calm = make_clip_analysis("01_calm.mp4", duration=10.0, mean_ydif=1.0,
                              series=[1.0] * 100)
    lively = make_clip_analysis("02_lively.mp4", duration=10.0, mean_ydif=9.0,
                                series=[2.0] * 40 + [16.0] * 40 + [2.0] * 20)
    return ClipAnalysisSet(clips=[calm, lively], orientation="horizontal",
                           canvas=(1280, 720), target_seconds=20.0)


# --------------------------------------------------------------- fake LLM

def llm_returning(text: str, tokens=(120, 80)) -> LLMClient:
    """An LLMClient whose transport returns fixed text. No network, no key."""
    def transport(prompt: str, max_tokens: int) -> LLMReply:
        return LLMReply(text=text, tokens_in=tokens[0], tokens_out=tokens[1],
                        usd=0.001, meta={"provider": "injected"})
    return LLMClient(transport=transport)


def llm_returning_plan(segments, strategy="test strategy",
                       rationale="test rationale") -> LLMClient:
    """A well-formed plan reply, for the happy path."""
    return llm_returning(json.dumps({
        "strategy": strategy, "opening_rationale": rationale,
        "segments": segments, "rejected": [],
    }))


def llm_cut_off_then(segments, strategy="recovered strategy") -> LLMClient:
    """First answer is cut off at the output ceiling part-way through
    `segments`; the second, asked with a wider budget, arrives whole.

    This is the shape of the real failure: the reply stops mid-array, so
    the outer object never closes and the repair layer salvages the last
    complete segment inside it - valid JSON that is not the answer.
    """
    whole = json.dumps({"strategy": strategy, "opening_rationale": "r",
                        "segments": segments, "rejected": []})
    cut = whole[:whole.index('"segments"') + 60]
    calls: list[int] = []

    def transport(prompt: str, max_tokens: int) -> LLMReply:
        calls.append(max_tokens)
        first = len(calls) == 1
        return LLMReply(text=cut if first else whole,
                        tokens_in=120, tokens_out=max_tokens,
                        stop_reason="length" if first else "stop",
                        usd=0.001, meta={"provider": "injected"})

    client = LLMClient(transport=transport)
    client.budgets = calls          # what each call was allowed to write
    return client


def llm_always_cut_off(segments) -> LLMClient:
    """Cut off at every budget, however wide - the reply never finishes."""
    whole = json.dumps({"strategy": "s", "segments": segments})
    cut = whole[:whole.index('"segments"') + 60]
    calls: list[int] = []

    def transport(prompt: str, max_tokens: int) -> LLMReply:
        calls.append(max_tokens)
        return LLMReply(text=cut, tokens_in=120, tokens_out=max_tokens,
                        stop_reason="length", usd=0.001,
                        meta={"provider": "injected"})

    client = LLMClient(transport=transport)
    client.budgets = calls
    return client


def llm_failing(error="ConnectionError: refused") -> LLMClient:
    def transport(prompt: str, max_tokens: int) -> LLMReply:
        return LLMReply(text="", error=error)
    return LLMClient(transport=transport)


@pytest.fixture
def no_llm() -> LLMClient:
    """The default state of this machine: no key configured."""
    return LLMClient()


# ------------------------------------------------- a real analysed job

import contextlib  # noqa: E402

from agents.base import AgentContext  # noqa: E402
from agents.clip_analysis import ClipAnalysisAgent  # noqa: E402
import shutil  # noqa: E402

# the two fixture clip names, used by the shared fixtures below
CALM, LIVELY = "01_calm.mp4", "02_lively.mp4"

from agents import compat  # noqa: E402
from agents.artifacts import JobSettings  # noqa: E402
from agents.runner import make_job, run_job  # noqa: E402
from agents.store import ArtifactStore, shared_store  # noqa: E402
from agents.trace import TraceRecorder, shared_tracer  # noqa: E402


@pytest.fixture
def tracer_span():
    """Open a trace span the way the graph does, for direct agent calls."""
    @contextlib.contextmanager
    def _span(ctx, node, agent=None, attempt=1, inputs=None):
        with ctx.tracer.node(ctx.job.job_id, node, agent or node,
                             attempt=attempt,
                             input_artifacts=inputs or []) as span:
            yield span
    return _span


@pytest.fixture(scope="session")
def _analyzed_session(lively_clip, calm_clip):
    """Probe and measure two real clips once, and reuse across tests.

    This is real ffmpeg work on real files - it is the fixture that makes the
    EditingDirector's deterministic fallback genuine, because that fallback
    runs the production `plan` stage against this manifest.
    """
    import shutil

    root = _TMP / "analyzed"
    src = root / "clips"
    src.mkdir(parents=True, exist_ok=True)
    shutil.copy2(calm_clip, src / "01_calm.mp4")
    shutil.copy2(lively_clip, src / "02_lively.mp4")

    from agents.artifacts import JobSettings
    job = make_job(src=src, job_id="testanalyzed", root=root,
                   settings=JobSettings(orientation="horizontal",
                                        resolution="720p", quality="draft",
                                        target_seconds=12.0))
    outputs = Path(job.build_dir).resolve().parent
    store = shared_store(outputs=outputs)
    tracer = shared_tracer(outputs=outputs)
    pool = MediaPool(max_workers=2, name="analyzed")
    ctx = AgentContext(job=job, store=store, tracer=tracer, pool=pool,
                       llm=LLMClient())

    agent = ClipAnalysisAgent()
    with tracer.node(job.job_id, "clip_analysis", "clip_analysis") as span:
        art = agent.execute(ctx, span, revision=0)
    yield art, ctx
    pool.close()


@pytest.fixture
def analyzed(_analyzed_session):
    return _analyzed_session


@pytest.fixture
def director_ctx(_analyzed_session, tmp_path):
    """A fresh context over the real analysed job.

    The build folder (and therefore the real manifest the production planner
    needs) is shared; the artifact store and trace are per-test so revision
    counters and assertions cannot bleed between tests.
    """
    art, base = _analyzed_session
    store = ArtifactStore(tmp_path / "state.db")
    tracer = TraceRecorder(tmp_path / "state.db")
    ctx = AgentContext(job=base.job, store=store, tracer=tracer,
                       pool=base.pool, llm=LLMClient())
    return ctx, art.payload


# ------------------------------- a published agent job + the real app
# Shared by test_compat.py and test_compat_live.py: both drive the REAL,
# unmodified FastAPI app against a real agent build, so the fixtures belong
# here rather than in whichever test file happened to need them first.

@pytest.fixture(scope="session")
def published_job(lively_clip, calm_clip):
    """A REAL agent build inside the session's config dirs, then published.

    `root=None` means make_job uses config.UPLOADS_DIR / OUTPUTS_DIR, which
    conftest pointed at this session's temp folder - the same folders
    adapter.OUTPUTS walks, so jobs.listing() can genuinely discover it.
    """
    import config

    src = Path(config.UPLOADS_DIR).parent / "compat_src"
    src.mkdir(parents=True, exist_ok=True)
    shutil.copy2(lively_clip, src / LIVELY)
    shutil.copy2(calm_clip, src / CALM)

    job = make_job(src=src, job_id="compatjob", root=None,
                   settings=JobSettings(orientation="horizontal",
                                        resolution="720p", quality="draft",
                                        target_seconds=10.0,
                                        title="COMPAT_TEST"))
    (Path(job.build_dir) / "agent_settings.json").write_text(
        job.settings.model_dump_json(indent=2))

    llm = llm_returning_plan(
        [{"clip_id": LIVELY, "target_seconds": 5.0, "reason": "open strong"},
         {"clip_id": CALM, "target_seconds": 5.0, "reason": "settle"}])
    final = run_job(job, llm=llm)
    assert final["status"] == "done", final

    payload = compat.project(job.job_id)
    return job, payload


@pytest.fixture(scope="session")
def client(published_job):
    """The real FastAPI app, unmodified."""
    from fastapi.testclient import TestClient

    import jobs as legacy_jobs
    import main

    # a clean registry, so discovery has to come off disk exactly as it would
    # on a freshly started server
    legacy_jobs._JOBS.clear()
    with TestClient(main.app) as c:
        yield c
