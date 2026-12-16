"""
Learning Agent.

Deterministic - there is no model to inject, and no process or connection to
make. The properties most of these defend:

  * nothing can be learned: no performance report can be a usable sample,
    the agent reads that from the whole shared store, and parity tests fail
    the moment it changes
  * the architecture's gate - history, valid non-zero data, cohort size,
    time window, holdout, practical effect, human approval - is reported
    gate by gate, with its thresholds and where they come from, and no code
    path in the agent can pass a gate
  * nothing it produces can carry an insight, a correlation, an effect, a
    causal claim, an experiment or a proposal, and `learned` and
    `configuration_changed` are the literal False
  * a pre-publication signal can never be taken for an outcome, and not one
    of its figures reaches the report
  * configuration only, never code: the configurable surface is read from
    the code that consumes it, and running the agent changes no file
"""

import json
import socket
import sqlite3
import typing
from pathlib import Path

import pytest
from pydantic import ValidationError

from agents.artifacts import (CohortArm, CohortFinding,
                              Artifact, ConfigTarget, ContentStrategy,
                              CreativeCheck, CriticResult, EditPlan,
                              GateState, Hook, JobSettings, Learning,
                              LearningGate, LearningGateName, LearningHistory,
                              LearningInput, LearningStatus,
                              PerformanceAnalysis, PerformanceGap,
                              PerformanceMetric, PerformanceStatus,
                              PublishAsset, PublishCheck, Publishing, Segment,
                              UnmeasuredMetric)
from agents.learning import (HOLDOUT_VIDEOS, MIN_COHORT, MIN_EFFECT,
                             MIN_HISTORY, MIN_METRIC_AGE_DAYS,
                             MIN_WINDOW_DAYS, LearningAgent, _configurable,
                             _gates, _history)
from agents.publishing import VIDEO_ON_DISK, _code

GATES = typing.get_args(LearningGateName)
ROOT = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------- helpers

@pytest.fixture
def learn_ctx(director_ctx):
    """A real store and tracer, private to the test."""
    ctx, _cs = director_ctx
    return ctx


def a_performance(plan="ready") -> PerformanceAnalysis:
    """A performance report as that agent leaves it - validated by the real
    schema, so it can only be a state that agent can produce."""
    gaps = ([PerformanceGap(reason="not_published", evidence="x")]
            if plan else
            [PerformanceGap(reason="no_publishing_plan", evidence="x")])
    gaps += [PerformanceGap(reason="no_video_reference", evidence="x"),
             PerformanceGap(reason="no_analytics_provider", evidence="x")]
    return PerformanceAnalysis(
        publishing_status=plan, gaps=gaps,
        unmeasured=[UnmeasuredMetric(metric=m, needs="x")
                    for m in typing.get_args(PerformanceMetric)])


def a_strategy() -> ContentStrategy:
    return ContentStrategy(domain="LEGO Technic", strategy_type="minimal",
                           pacing="moderate",
                           hook=Hook(clip_id="02_lively.mp4"))


def an_edit() -> EditPlan:
    return EditPlan(
        segments=[Segment(index=1, clip_id="02_lively.mp4", start=1.0,
                          end=6.0, duration=5.0, score=8.8,
                          orientation="horizontal"),
                  Segment(index=2, clip_id="01_calm.mp4", start=0.0, end=5.0,
                          duration=5.0, score=1.1,
                          orientation="horizontal")],
        total_duration=10.0, target_seconds=10.0, canvas=(1280, 720))


def a_critic(score=97.3) -> CriticResult:
    return CriticResult(
        attempt=1, verdict="PASS", overall_score=score, pass_threshold=65.0,
        creative=[CreativeCheck(dimension="hook", score=score,
                                evidence="first 3s measures 9.1 mean YDIF",
                                confidence=1.0)],
        summary=f"hook scores {score} against a 65 threshold")


def a_plan() -> Publishing:
    video = PublishAsset(kind="video", path="/b/v.mp4", file_name="v.mp4",
                         size=13_000, width=1920, height=1080, codec="h264",
                         duration=23.5)
    thumb = PublishAsset(kind="thumbnail", path="/b/t.jpg",
                         file_name="t.jpg", size=60_000, width=1920,
                         height=1080, codec="mjpeg")
    return Publishing(status="ready", video=video, thumbnail=thumb,
                      thumbnail_from="thumbnail_agent", title="LEGO Gears",
                      title_from="title_agent",
                      checks=[PublishCheck(check=VIDEO_ON_DISK, passed=True,
                                           blocking=True)])


def run(ctx, tracer_span, performance="default", strategy="default",
        plan="default", critic="default", publishing="default", revision=0):
    pick = {"performance": a_performance, "strategy": a_strategy,
            "plan": an_edit, "critic": a_critic, "publishing": a_plan}
    given = {"performance": performance, "strategy": strategy, "plan": plan,
             "critic": critic, "publishing": publishing}
    kw = {k: pick[k]() if v == "default" else v for k, v in given.items()}
    with tracer_span(ctx, "learning") as span:
        return LearningAgent().execute(ctx, span, revision=revision, **kw)


def other_job(ctx, job_id, payload=None):
    """Another job's performance report in the same shared store."""
    ctx.store.put(Artifact[PerformanceAnalysis](
        job_id=job_id, kind="PerformanceAnalysis",
        produced_by="performance_analysis", inputs_hash="h",
        payload=payload or a_performance()))


def gate(p: Learning, name: str) -> LearningGate:
    return next(g for g in p.gates if g.gate == name)


def every_gate(**states) -> list[LearningGate]:
    return [LearningGate(gate=g, state=states.get(g, "failed"),
                         required="x", observed="x") for g in GATES]


def history(**kw) -> LearningHistory:
    base = dict(jobs_in_store=1, performance_reports=1,
                unavailable_reports=1, unreadable_reports=0,
                usable_samples=0, samples_needed=MIN_HISTORY)
    return LearningHistory(**{**base, **kw})


# -------------------- 1. what there is to learn from, in the real project

def test_the_sample_rule_is_measured_and_non_zero():
    """What counts as something to learn FROM.

    This test used to assert that nothing could: `PerformanceStatus` had
    one value and it was "unavailable". It has two now - an operator can
    record the YouTube id of an upload and drop a warehouse export beside
    it - so the rule has to be written out rather than assumed.

    Both halves are load-bearing. "measured" keeps out the reports that
    say they know nothing. "non-zero" keeps out a video that really was
    published and really got nothing: that row is a true fact and a
    useless one to compare against, and without this half thirty
    unwatched uploads would open a gate that exists to keep conclusions
    honest.
    """
    assert typing.get_args(PerformanceStatus) == ("unavailable", "measured")

    import inspect
    from agents.learning import _history
    rule = inspect.getsource(_history)
    assert 'payload.status == "unavailable"' in rule
    assert "any(m.value > 0 for m in payload.measured)" in rule


def test_a_claim_is_possible_but_only_the_hard_way():
    """This asserted `Literal[False]` while nothing could be learned.

    A finding can exist now, so what has to be pinned instead is the
    price of making one: `learned` is reachable, and the validator -
    not a convention - refuses it unless every gate including
    human_approval passed, a finding is attached and an approver is
    named. `configuration_changed` stays unreachable in practice because
    nothing applies a proposal by itself.
    """
    assert typing.get_args(LearningStatus) == ("insufficient_data", "learned")
    assert Learning.model_fields["learned"].annotation is bool

    passed = every_gate(**{g: "passed" for g in GATES})
    finding = a_finding()
    ok = dict(history=history(usable_samples=MIN_HISTORY,
                              performance_reports=MIN_HISTORY,
                              unavailable_reports=0, samples_needed=0))
    for missing in ("finding", "approved_by", "learned", "status"):
        kw = dict(status="learned", learned=True, finding=finding,
                  approved_by="operator", gates=passed, **ok)
        kw[missing] = {"finding": None, "approved_by": "",
                       "learned": False, "status": "insufficient_data"
                       }[missing]
        with pytest.raises(ValidationError):
            Learning(**kw)

    whole = Learning(status="learned", learned=True, finding=finding,
                     approved_by="operator", gates=passed, **ok)
    assert whole.learned and whole.configuration_changed is False


def a_finding(lift: float = 2.2, agrees: bool = True) -> CohortFinding:
    arm = lambda v, m: CohortArm(value=v, videos=MIN_COHORT, mean_views=m)
    return CohortFinding(
        dimension="pacing", treatment=arm("fast", 9000.0),
        control=arm("slow", 9000.0 / lift), lift=lift,
        effect=abs(lift - 1.0), holdout_videos=6,
        holdout_lift=lift if agrees else 1 / lift, holdout_agrees=agrees)


def test_the_gate_is_the_architectures():
    assert GATES == ("sufficient_history", "valid_nonzero_data",
                     "cohort_size", "time_window", "holdout_validation",
                     "practical_effect", "human_approval")
    assert typing.get_args(GateState) == ("passed", "failed",
                                          "not_evaluated")
    # the architecture's own numbers
    assert MIN_COHORT == 12 and MIN_WINDOW_DAYS == 30
    assert MIN_METRIC_AGE_DAYS == 7
    # the policy ones, consistent with each other
    assert MIN_HISTORY == 2 * MIN_COHORT + HOLDOUT_VIDEOS
    assert 0 < MIN_EFFECT < 1


def test_the_configurable_surface_is_read_from_the_code():
    import inspect

    from agents import runner
    from agents.critic import DEFAULT_PASS_THRESHOLD
    got = {t.key: t.current for t in _configurable()}
    assert got == {
        "JobSettings.target_seconds": "unset",
        "JobSettings.transition_duration":
            f"{JobSettings.model_fields['transition_duration'].default:g}",
        "run_job.pass_threshold": f"{DEFAULT_PASS_THRESHOLD:g}",
        "make_job.max_revisions": str(inspect.signature(
            runner.make_job).parameters["max_revisions"].default)}


def test_code_is_never_a_configuration_target():
    keys = [t.key for t in _configurable()]
    assert not [k for k in keys if k.endswith(".py") or "/" in k]
    for constant in ("HOOK_SLOPE", "DEFAULT_PASS_THRESHOLD",
                     "HOOK_OPENING_CAP_S", "MIN_COHORT"):
        assert not [k for k in keys if constant in k]


def test_the_agent_has_no_path_to_write_or_run_anything():
    code = _code((ROOT / "server/agents/learning.py").read_text())
    for call in ("open(", "write_text", "write_bytes", "unlink", "rmtree",
                 "os.replace", "os.rename", "os.remove", "subprocess",
                 "exec(", "eval(", "importlib", "setattr(", "run_process",
                 "complete_json", "urlopen", "requests"):
        assert call not in code, call


def test_running_it_changes_no_file(learn_ctx, tracer_span):
    def snapshot():
        out = {}
        for base in ("server", "pipeline", "frontend"):
            for f in (ROOT / base).rglob("*"):
                if f.is_file() and "__pycache__" not in f.parts:
                    st = f.stat()
                    out[str(f)] = (st.st_size, st.st_mtime_ns)
        build = Path(learn_ctx.job.build_dir)
        for f in build.rglob("*"):
            if f.is_file():
                out[str(f)] = (f.stat().st_size, f.stat().st_mtime_ns)
        return out
    before = snapshot()
    run(learn_ctx, tracer_span)
    assert snapshot() == before


# --------------------------- 2. unavailable performance: nothing learned

def test_unavailable_performance_learns_nothing(learn_ctx, tracer_span):
    art = run(learn_ctx, tracer_span)
    p = art.payload
    assert p.status == "insufficient_data"
    assert p.learned is False and p.configuration_changed is False
    assert p.performance_status == "unavailable"
    assert p.history.usable_samples == 0
    assert p.history.samples_needed == MIN_HISTORY
    assert p.failed_gates == ["sufficient_history", "valid_nonzero_data",
                              "cohort_size", "time_window"]
    assert p.unevaluated_gates == ["holdout_validation", "practical_effect",
                                   "human_approval"]
    steps = " ".join(p.next_steps)
    assert "Nothing to approve: no proposal was made" in steps
    assert "never applied" in steps


def test_insufficient_data_is_a_declared_fallback(learn_ctx, tracer_span):
    art = run(learn_ctx, tracer_span)
    assert art.degraded is True and art.confidence == 0.0
    assert art.fallback_used.startswith("no learning (insufficient data: "
                                        "0 usable sample(s) of 30")
    assert art.produced_by == "learning" and art.kind == "Learning"
    assert art.inputs_hash


def test_no_performance_report_still_learns_nothing(learn_ctx, tracer_span):
    p = run(learn_ctx, tracer_span, performance=None).payload
    assert p.status == "insufficient_data" and p.performance_status is None
    assert "PerformanceAnalysis" not in [i.kind for i in p.inputs]
    assert p.next_steps[0].startswith("Make the performance report first")


def test_nothing_at_all_still_learns_nothing(learn_ctx, tracer_span):
    p = run(learn_ctx, tracer_span, performance=None, strategy=None,
            plan=None, critic=None, publishing=None).payload
    assert p.status == "insufficient_data" and p.inputs == []


# ------------------------------------- 3. the history is the whole store

def test_the_history_counts_every_job_in_the_store(learn_ctx, tracer_span):
    for i in range(3):
        other_job(learn_ctx, f"other{i}")
    learn_ctx.store.put(Artifact[ContentStrategy](
        job_id="noreport", kind="ContentStrategy", produced_by="x",
        inputs_hash="h", payload=a_strategy()))
    h = run(learn_ctx, tracer_span).payload.history
    # three others with reports, one without, and this job itself
    assert (h.jobs_in_store, h.performance_reports, h.unavailable_reports,
            h.usable_samples) == (5, 3, 3, 0)


def test_this_job_is_always_part_of_its_own_history(learn_ctx, tracer_span):
    """Counted before it has written anything, and the same after - so the
    agent's own output never shifts the count or the cache key."""
    a = run(learn_ctx, tracer_span).payload.history
    assert a.jobs_in_store == 1
    assert learn_ctx.store.has_job(learn_ctx.job.job_id)
    assert _history(learn_ctx.store, learn_ctx.job.job_id) == a


def test_a_mountain_of_unavailable_reports_is_still_no_data(learn_ctx,
                                                            tracer_span):
    """Volume is not evidence: 45 reports of nothing are nothing."""
    for i in range(45):
        other_job(learn_ctx, f"bulk{i:02d}")
    p = run(learn_ctx, tracer_span).payload
    assert p.history.performance_reports == 45
    assert p.history.usable_samples == 0
    assert p.status == "insufficient_data"
    assert gate(p, "sufficient_history").state == "failed"
    assert not [g for g in p.gates if g.state == "passed"]


def test_an_unreadable_report_is_counted_and_never_used(learn_ctx,
                                                       tracer_span):
    with sqlite3.connect(learn_ctx.store.db_path) as con:
        con.execute(
            "INSERT INTO artifacts (artifact_id, job_id, kind,"
            " schema_version, revision, produced_by, produced_at,"
            " inputs_hash, trace_id, payload, decisions, confidence,"
            " degraded, fallback_used, cost) VALUES"
            " ('art_bad', 'corrupt', 'PerformanceAnalysis', 1, 0, 'x', 0,"
            " 'h', '', '{\"views\": 9000}', '[]', 1, 0, NULL, '{}')")
    h = run(learn_ctx, tracer_span).payload.history
    assert h.unreadable_reports == 1 and h.usable_samples == 0


# ---------------------------------------------------------- 4. the gate

def test_every_gate_states_its_bar_and_where_it_comes_from(learn_ctx,
                                                          tracer_span):
    p = run(learn_ctx, tracer_span).payload
    assert [g.gate for g in p.gates] == list(GATES)
    src = {g.gate: g.threshold_from for g in p.gates}
    assert src == {"sufficient_history": "policy",
                   "valid_nonzero_data": "architecture",
                   "cohort_size": "architecture",
                   "time_window": "architecture",
                   "holdout_validation": "policy",
                   "practical_effect": "policy",
                   "human_approval": "architecture"}
    assert f"at least {MIN_HISTORY}" in gate(p, "sufficient_history").required
    assert f"at least {MIN_COHORT} videos" in gate(p, "cohort_size").required
    assert f"{MIN_WINDOW_DAYS} days" in gate(p, "time_window").required
    assert f"{HOLDOUT_VIDEOS} most recent" in \
        gate(p, "holdout_validation").required
    assert "10%" in gate(p, "practical_effect").required
    assert "excludes zero" in gate(p, "practical_effect").required
    assert "approves" in gate(p, "human_approval").required
    assert "30 short" in gate(p, "sufficient_history").observed


@pytest.mark.parametrize("usable", [0, 5, 29])
def test_a_short_history_fails_the_first_gate(usable):
    """Below the bar, nothing opens. This test used to assert that
    NOTHING ever opened at any count, which was true while no comparison
    existed; a data gate can be satisfied now, so what it pins is that
    the count is what decides it."""
    h = history(performance_reports=max(usable, 1), usable_samples=usable,
                unavailable_reports=0,
                samples_needed=MIN_HISTORY - usable)
    gates = _gates(h)
    assert gates[0].state == "failed"
    assert not [g for g in gates if g.gate in ("holdout_validation",
                                               "practical_effect",
                                               "human_approval")
                and g.state == "passed"], "no finding exists to judge"


@pytest.mark.parametrize("usable", [30, 500])
def test_enough_samples_open_the_data_gates_and_no_others(usable):
    """Samples are what the data gates measure. They say nothing about
    whether a pattern exists, so the three that need one stay shut."""
    h = history(performance_reports=usable, usable_samples=usable,
                unavailable_reports=0, samples_needed=0,
                window_days=MIN_WINDOW_DAYS)
    states = {g.gate: g.state for g in _gates(h)}
    assert states["sufficient_history"] == "passed"
    assert states["valid_nonzero_data"] == "passed"
    assert states["time_window"] == "passed"
    # no finding was passed in, so there is nothing to size or validate
    assert states["cohort_size"] == "failed"
    assert states["holdout_validation"] == "not_evaluated"
    assert states["practical_effect"] == "not_evaluated"
    assert states["human_approval"] == "not_evaluated"


def test_the_gate_cannot_be_misreported():
    h = history()
    ok = dict(history=h)
    Learning(gates=every_gate(holdout_validation="not_evaluated"), **ok)
    with pytest.raises(ValidationError):            # a gate left out
        Learning(gates=every_gate()[:-1], **ok)
    with pytest.raises(ValidationError):            # out of order
        Learning(gates=list(reversed(every_gate())), **ok)
    with pytest.raises(ValidationError):            # a gate twice
        Learning(gates=every_gate() + every_gate()[:1], **ok)
    with pytest.raises(ValidationError):            # judgement without evidence
        Learning(gates=every_gate(practical_effect="passed"), **ok)
    with pytest.raises(ValidationError):            # every gate, nothing to show
        Learning(gates=every_gate(**{g: "passed" for g in GATES}), **ok)
    with pytest.raises(ValidationError):            # approval of nothing
        Learning(gates=every_gate(**{g: "passed" for g in GATES[:-1]},
                                  human_approval="passed"), **ok)
    with pytest.raises(ValidationError):            # usable without a report
        Learning(gates=every_gate(),
                 history=history(performance_reports=0, usable_samples=1))


# --------------------- 5. the schema cannot carry a finding or a change

@pytest.mark.parametrize("kw", [
    {"learned": True}, {"configuration_changed": True},
    {"status": "learned"}, {"status": "proposal_ready"},
    {"insights": [{"claim": "short hooks win"}]},
    {"insight": "short hooks win"}, {"correlation": 0.62},
    {"effect_size": 0.18}, {"confidence_interval": [0.1, 0.3]},
    {"causal_status": "causal"}, {"causal_claim": "the hook drives views"},
    {"experiment": {"arm_a": "fast", "arm_b": "slow"}},
    {"proposal": {"key": "run_job.pass_threshold", "to": 70}},
    {"proposals": []}, {"applied_changes": ["x"]},
    {"code_change": "critic.py"}, {"views": 1200},
])
def test_the_schema_still_cannot_carry_an_invented_claim(kw):
    """A measured cohort difference can be recorded now. A correlation,
    a causal claim, an effect size with a confidence interval nobody
    computed, or a configuration change applied by the system itself
    still cannot - those were never measured here.

    `configuration_changed=True` is refused by a validator rather than
    by its type, so the reason is written down: nothing applies a
    proposal, so nothing has changed."""
    base = dict(history=history(), gates=every_gate())
    Learning(**base)                               # the base itself is valid
    with pytest.raises(ValidationError):
        Learning(**{**base, **kw})


@pytest.mark.parametrize("kind,role", [
    ("CriticResult", "outcome"), ("Publishing", "outcome"),
    ("Title", "outcome"), ("Thumbnail", "outcome"),
    ("ContentStrategy", "outcome"), ("EditPlan", "outcome"),
    ("PerformanceAnalysis", "decision"), ("CriticResult", "decision"),
    ("ContentStrategy", "pre_publication"),
])
def test_nothing_made_before_publication_can_be_an_outcome(kind, role):
    with pytest.raises(ValidationError):
        LearningInput(kind=kind, role=role)


def test_a_config_target_is_a_named_key_not_a_patch():
    with pytest.raises(ValidationError):
        ConfigTarget(key="x", where="y", current="z", new="w")


def test_the_agent_is_deterministic_by_design():
    assert LearningAgent.uses_llm is False
    assert LearningAgent.agency == "deterministic"


# ----------------- 6. pre-publication data is never learned from

def test_each_input_is_classified_by_what_it_is(learn_ctx, tracer_span):
    p = run(learn_ctx, tracer_span).payload
    roles = {i.kind: i.role for i in p.inputs}
    assert roles == {"PerformanceAnalysis": "outcome",
                     "ContentStrategy": "decision", "EditPlan": "decision",
                     "CriticResult": "pre_publication",
                     "Publishing": "pre_publication"}
    by = {i.kind: i for i in p.inputs}
    assert by["PerformanceAnalysis"].summary == (
        "status unavailable: not_published, no_video_reference, "
        "no_analytics_provider")
    assert by["ContentStrategy"].summary == (
        "strategy minimal, pacing moderate, hook clip 02_lively.mp4")
    assert by["EditPlan"].summary == "opens on 02_lively.mp4"
    assert by["CriticResult"].summary == "verdict PASS"
    assert "never an outcome" in by["CriticResult"].why


def test_not_one_pre_publication_figure_reaches_the_report(learn_ctx,
                                                          tracer_span):
    """The critic said 97.3 and the cut scored 8.8 and 1.1 - and the report,
    decisions and all, says none of it."""
    art = run(learn_ctx, tracer_span)
    text = art.payload.model_dump_json() + json.dumps(
        [d.model_dump() for d in art.decisions])
    for leaked in ("97.3", "9.1", "8.8", "1.1", "23.5", "13000", "60000"):
        assert leaked not in text, leaked


def test_a_critic_score_never_changes_the_outcome(learn_ctx, tracer_span,
                                                  monkeypatch):
    # made twice for real - the cache would make this trivially true
    monkeypatch.setattr(learn_ctx.store, "get_by_inputs",
                        lambda *a, **kw: None)
    lo = run(learn_ctx, tracer_span, critic=a_critic(12.0))
    hi = run(learn_ctx, tracer_span, critic=a_critic(99.9), revision=1)
    assert lo.artifact_id != hi.artifact_id
    assert lo.payload == hi.payload and lo.decisions == hi.decisions


# --------------------------- 7. no model, no process, no network

class _Refuse:
    def __init__(self, what):
        self.what = what

    def __getattr__(self, name):
        raise AssertionError(f"the agent touched the {self.what} ({name})")


def test_it_never_calls_a_model_or_starts_a_process(learn_ctx, tracer_span):
    learn_ctx.llm = _Refuse("LLM")
    learn_ctx.pool = _Refuse("media pool")
    assert run(learn_ctx, tracer_span).payload.status == "insufficient_data"


def test_it_never_touches_the_network(learn_ctx, tracer_span, monkeypatch):
    attempts = []

    def refuse(self, *a, **kw):
        attempts.append(a)
        raise AssertionError("the learning agent opened a connection")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    p = run(learn_ctx, tracer_span).payload
    assert attempts == [] and p.status == "insufficient_data"


# ---------------------------------------------------------- 8. caching

def test_identical_inputs_reuse_the_report(learn_ctx, tracer_span):
    a = run(learn_ctx, tracer_span)
    b = run(learn_ctx, tracer_span, revision=1)
    assert a.artifact_id == b.artifact_id
    rows = [r for r in learn_ctx.tracer.for_job(learn_ctx.job.job_id)
            if r["node"] == "learning"]
    assert rows[-1]["cache_hits"] == 1 and rows[-1]["status"] == "skipped"


@pytest.mark.parametrize("change", [
    {"performance": None}, {"performance": a_performance(plan=None)},
    {"strategy": None}, {"plan": None}, {"critic": None},
    {"publishing": None}])
def test_the_report_is_remade_when_an_input_changes(learn_ctx, tracer_span,
                                                    change):
    a = run(learn_ctx, tracer_span)
    b = run(learn_ctx, tracer_span, revision=1, **change)
    assert a.inputs_hash != b.inputs_hash


def test_a_grown_history_is_read_again(learn_ctx, tracer_span):
    a = run(learn_ctx, tracer_span)
    other_job(learn_ctx, "newcomer")
    b = run(learn_ctx, tracer_span, revision=1)
    assert a.inputs_hash != b.inputs_hash
    assert b.payload.history.performance_reports == 1


# --------------------------------------------- 9. trace and decisions

def test_the_trace_records_what_was_read_and_the_fallback(learn_ctx,
                                                          tracer_span):
    art = run(learn_ctx, tracer_span)
    rows = [r for r in learn_ctx.tracer.for_job(learn_ctx.job.job_id)
            if r["node"] == "learning"]
    tools = [t["tool"] for r in rows for t in r["tool_calls"]]
    assert tools == ["learning.read_history", "learning.read_configuration",
                     "learning.evaluate_gates"]
    gates = rows[-1]["tool_calls"][2]
    assert gates["failed"] == ["sufficient_history", "valid_nonzero_data",
                               "cohort_size", "time_window"]
    assert rows[-1]["fallback_used"] == art.fallback_used
    assert art.trace_id == rows[-1]["trace_id"]
    assert art.artifact_id in rows[-1]["output_artifacts"]
    assert rows[-1]["tokens_in"] == 0 and rows[-1]["tokens_out"] == 0


def test_decisions_are_measured_policy_or_the_declared_fallback(
        learn_ctx, tracer_span):
    art = run(learn_ctx, tracer_span)
    assert {d.decided_by for d in art.decisions} == {"measurement", "policy",
                                                    "fallback"}
    by = {d.what: d for d in art.decisions}
    assert by["Outcome data"].decided_by == "measurement"
    assert by["Outcome data"].chose.startswith("none usable")
    assert by["Learning gate"].chose == "closed - 4 failed, 3 not evaluated"
    assert by["What was learned"].decided_by == "fallback"
    assert by["What was learned"].chose == "nothing - no insight, no proposal"
    assert "not a cause" in by["What was learned"].why
    assert by["Pre-publication data"].chose == \
        "not learned from: CriticResult, Publishing"
    assert by["Configuration"].chose == \
        "unchanged - nothing proposed, nothing applied"
    assert "no path to code" in by["Configuration"].why
    assert all(d.confidence == 1.0 for d in art.decisions)


def test_the_limitations_say_thresholds_are_not_findings(learn_ctx,
                                                         tracer_span):
    lims = " ".join(run(learn_ctx, tracer_span).payload.limitations)
    assert "thresholds, not findings" in lims
    assert "correlational" in lims and "not a cause" in lims
    assert "no versioned strategy profile" in lims


# ------------------------------------------ 10. reported through the app

def test_the_projection_has_no_place_for_a_finding(learn_ctx, tracer_span):
    from agents.compat import _project_learning
    p = run(learn_ctx, tracer_span).payload
    out = _project_learning(p)
    assert out["status"] == "insufficient_data"
    assert out["learned"] is False and out["configuration_changed"] is False
    assert out["usable_samples"] == 0 and out["samples_needed"] == MIN_HISTORY
    assert list(out["gates"]) == list(GATES)
    assert out["gates"]["human_approval"] == "not_evaluated"
    assert not set(out) & {"insights", "proposal", "proposals",
                           "correlation", "effect_size", "experiment"}
    json.dumps(out)


# ================================ 9. the first outcomes it can learn from
#
# Until an operator could record an upload and drop a warehouse export
# beside it, `_history` returned a hard-coded `usable = 0` and every gate
# failed on the same number. These pin the rule that replaced it.

from agents.artifacts import MeasuredMetric                 # noqa: E402


def _measured(views=1000.0, window=30, vid="dQw4w9WgXcQ"):
    return PerformanceAnalysis(
        status="measured", provider="youtube_export", published=True,
        video_id=vid, window_days=window,
        measured=[MeasuredMetric(metric="views", value=views,
                                 source="oct.csv")])


def test_a_measured_non_zero_report_is_a_usable_sample(learn_ctx):
    other_job(learn_ctx, "published01", _measured())
    h = _history(learn_ctx.store, learn_ctx.job.job_id)
    assert h.usable_samples == 1
    assert h.samples_needed == MIN_HISTORY - 1


def test_a_published_video_nobody_watched_is_not_a_sample(learn_ctx):
    """A row of zeroes is a true fact about that video and a useless one
    to compare against. Without this, thirty unwatched uploads would open
    a gate that exists to keep conclusions honest."""
    other_job(learn_ctx, "published01", _measured(views=0.0))
    h = _history(learn_ctx.store, learn_ctx.job.job_id)
    assert h.usable_samples == 0
    assert h.zero_reports == 1
    assert h.unreadable_reports == 0, "it was read perfectly well"


def test_an_unavailable_report_is_still_not_a_sample(learn_ctx):
    other_job(learn_ctx, "unpublished01")
    h = _history(learn_ctx.store, learn_ctx.job.job_id)
    assert h.usable_samples == 0 and h.unavailable_reports >= 1


def test_the_widest_export_window_is_what_the_gate_reads(learn_ctx):
    other_job(learn_ctx, "a", _measured(window=12, vid="aaaaaaaaaaa"))
    other_job(learn_ctx, "b", _measured(window=45, vid="bbbbbbbbbbb"))
    assert _history(learn_ctx.store, learn_ctx.job.job_id).window_days == 45


def test_samples_short_of_the_bar_still_fail_the_gate(learn_ctx,
                                                      tracer_span):
    """Three real videos are three real videos, and still not thirty."""
    for i in range(3):
        other_job(learn_ctx, f"pub{i}", _measured(vid=f"vid{i:08d}xyz"[:11]))
    p = run(learn_ctx, tracer_span).payload

    assert p.status == "insufficient_data"
    assert gate(p, "sufficient_history").state == "failed"
    assert "3 usable" in gate(p, "sufficient_history").observed
    assert gate(p, "cohort_size").state == "failed"


def test_the_window_gate_reports_the_span_it_read(learn_ctx, tracer_span):
    other_job(learn_ctx, "pub", _measured(window=12))
    g = gate(run(learn_ctx, tracer_span).payload, "time_window")
    assert g.state == "failed" and "12 day(s)" in g.observed


def test_an_export_with_no_dates_says_no_span_could_be_read(learn_ctx,
                                                            tracer_span):
    other_job(learn_ctx, "pub", _measured(window=0))
    g = gate(run(learn_ctx, tracer_span).payload, "time_window")
    assert g.state == "failed" and "no span can be read" in g.observed


def test_nothing_is_learned_however_many_samples_arrive(learn_ctx,
                                                        tracer_span):
    """The schema still cannot carry a finding. Counting samples is not
    the same as drawing a conclusion from them, and the holdout,
    practical-effect and human-approval gates are all still unevaluated."""
    for i in range(3):
        other_job(learn_ctx, f"pub{i}", _measured(vid=f"vid{i:08d}xyz"[:11]))
    p = run(learn_ctx, tracer_span).payload
    assert p.learned is False and p.configuration_changed is False
    for g in ("holdout_validation", "practical_effect", "human_approval"):
        assert gate(p, g).state == "not_evaluated"


# ====================== 10. a finding reaching the job that comes after
#
# Learning runs LAST - `performance_analysis -> learning -> END` - so it
# can never change the video it analysed. The only thing it can do is
# tell the next job what was measured. Until now nothing read its
# artifact at all, which made the whole loop decorative.

from agents.learning import as_guidance, latest_validated     # noqa: E402


def _learned_report(store, job="prior", lift=2.2, approved="operator"):
    passed = every_gate(**{g: "passed" for g in GATES})
    art = Artifact[Learning](
        job_id=job, kind="Learning", produced_by="learning",
        inputs_hash=f"h-{job}",
        payload=Learning(
            status="learned", learned=True, finding=a_finding(lift=lift),
            approved_by=approved, gates=passed,
            history=history(usable_samples=MIN_HISTORY,
                            performance_reports=MIN_HISTORY,
                            unavailable_reports=0, samples_needed=0)))
    store.put(art)
    return art


def test_nothing_is_offered_when_nothing_was_learned(learn_ctx):
    assert latest_validated(learn_ctx.store) is None
    assert as_guidance(None) == ""


def test_a_validated_finding_is_offered_to_the_next_job(learn_ctx):
    _learned_report(learn_ctx.store)
    got = latest_validated(learn_ctx.store)
    assert got is not None and got.finding.lift == 2.2


def test_an_unapproved_finding_is_not_offered(learn_ctx):
    """Six gates of arithmetic are not a decision. Until a person says
    so, a measured difference is a number nobody has looked at."""
    open_gates = every_gate(**{g: "passed" for g in GATES[:-1]},
                            human_approval="failed")
    learn_ctx.store.put(Artifact[Learning](
        job_id="unapproved", kind="Learning", produced_by="learning",
        inputs_hash="h", payload=Learning(
            status="insufficient_data", learned=False,
            gates=open_gates,
            history=history(usable_samples=MIN_HISTORY,
                            performance_reports=MIN_HISTORY,
                            unavailable_reports=0, samples_needed=0))))
    assert latest_validated(learn_ctx.store) is None


def test_the_newest_validated_report_wins(learn_ctx):
    import time
    _learned_report(learn_ctx.store, "older", lift=1.5)
    time.sleep(0.01)
    _learned_report(learn_ctx.store, "newer", lift=3.0)
    assert latest_validated(learn_ctx.store).finding.lift == 3.0


# ------------------------------------------- what the prompt actually says

def test_the_guidance_names_the_numbers_and_the_approver(learn_ctx):
    said = as_guidance(_learned_report(learn_ctx.store).payload)
    assert "fast pacing" in said and "2.2x" in said
    assert "6 videos kept out" in said
    assert "approved by operator" in said


def test_the_guidance_is_evidence_not_an_instruction(learn_ctx):
    """A past average is not an order. A strategist that cannot
    disagree with one is not reasoning."""
    said = as_guidance(_learned_report(learn_ctx.store).payload)
    assert "not an instruction" in said
    assert "where it fits the footage" in said
    assert "`limitations`" in said


# ------------------------------------------------ it reaches both prompts

def test_the_strategist_is_given_the_finding(learn_ctx):
    from agents.content_strategy import ContentStrategyAgent
    said = as_guidance(_learned_report(learn_ctx.store).payload)
    prompt = ContentStrategyAgent()._build_prompt(
        "lego", _clip_set(), None, None, ["a.mp4"], "", said)
    assert "MEASURED ON PAST VIDEOS" in prompt and "2.2x" in prompt


def test_the_strategist_prompt_is_unchanged_with_nothing_learned():
    from agents.content_strategy import ContentStrategyAgent
    prompt = ContentStrategyAgent()._build_prompt(
        "lego", _clip_set(), None, None, ["a.mp4"], "", "")
    assert "MEASURED ON PAST VIDEOS" not in prompt


def _clip_set():
    from agents.artifacts import (ClipAnalysis, ClipAnalysisSet, ClipMotion,
                                  ClipTechnical, ClipUsability)
    return ClipAnalysisSet(
        clips=[ClipAnalysis(
            clip_id="a.mp4", path="/tmp/a.mp4",
            technical=ClipTechnical(duration=10.0, coded=(1920, 1080),
                                    display=(1920, 1080), fps=30.0,
                                    orientation="horizontal"),
            motion=ClipMotion(sample_fps=10.0, mean_ydif=3.0, max_ydif=6.0,
                              live_share=1.0, freeze_runs=[],
                              ydif_series=[1.0] * 100),
            usability=ClipUsability(usable=True))],
        orientation="horizontal", canvas=(1920, 1080), target_seconds=30.0)


# ============ 11. a default is not a decision, and must not be a cohort
#
# Cohorts are built from `ContentStrategy.pacing`. When that agent
# degrades, its deterministic fallback writes `pacing: "moderate"`
# because the field needs a value - not because anything chose moderate.
#
# Counting those builds a "moderate cohort" out of the agent's absence
# and then compares real choices against it. The comparison would look
# perfectly healthy and measure nothing. Of the first four real runs on
# this footage, two had a degraded strategy.

def _strategy(ctx, job, pacing, degraded=False):
    ctx.store.put(Artifact[ContentStrategy](
        job_id=job, kind="ContentStrategy", produced_by="content_strategy",
        inputs_hash=f"s-{job}", degraded=degraded,
        fallback_used="deterministic strategy" if degraded else None,
        payload=ContentStrategy(
            strategy_type="degraded" if degraded else "reasoned",
            pacing=pacing)))


def _outcome(ctx, job, views=1000.0):
    from agents.artifacts import MeasuredMetric
    ctx.store.put(Artifact[PerformanceAnalysis](
        job_id=job, kind="PerformanceAnalysis",
        produced_by="performance_analysis", inputs_hash=f"p-{job}",
        payload=PerformanceAnalysis(
            status="measured", provider="youtube_export", published=True,
            video_id=f"vid{job[:8]}"[:11], window_days=30,
            measured=[MeasuredMetric(metric="views", value=views,
                                     source="x.csv")])))


def test_a_reasoned_strategy_becomes_a_sample(learn_ctx):
    from agents.learning import _samples
    _strategy(learn_ctx, "real01", "fast")
    _outcome(learn_ctx, "real01")
    got = _samples(learn_ctx.store, learn_ctx.job.job_id)
    assert [s.pacing for s in got] == ["fast"]


def test_a_degraded_strategy_is_not_a_sample(learn_ctx):
    """`moderate` here is the field's default, not an agent's judgement."""
    from agents.learning import _samples
    _strategy(learn_ctx, "deg01", "moderate", degraded=True)
    _outcome(learn_ctx, "deg01")
    assert _samples(learn_ctx.store, learn_ctx.job.job_id) == []


def test_the_defaults_cannot_quietly_form_a_cohort(learn_ctx):
    """Twelve absences must not become a comparison arm."""
    from agents.learning import _samples, compare
    for i in range(12):
        _strategy(learn_ctx, f"deg{i:02d}", "moderate", degraded=True)
        _outcome(learn_ctx, f"deg{i:02d}", views=5000.0)
    for i in range(12):
        _strategy(learn_ctx, f"fast{i:02d}", "fast")
        _outcome(learn_ctx, f"fast{i:02d}", views=9000.0)

    got = _samples(learn_ctx.store, learn_ctx.job.job_id)
    assert {s.pacing for s in got} == {"fast"}, "only real choices"
    assert compare(got) is None, "one arm is not a comparison"


def test_a_job_with_an_outcome_but_no_strategy_is_not_a_sample(learn_ctx):
    from agents.learning import _samples
    _outcome(learn_ctx, "orphan01")
    assert _samples(learn_ctx.store, learn_ctx.job.job_id) == []


# ====================== seeded numbers must never become a real finding
#
# `scripts/seed_synthetic_analytics.py` exists because the learning loop
# could not be exercised at all without thirty measured videos, and
# waiting for thirty real ones would have meant shipping the gates
# untested. It writes into its own `data/_synthetic/state.db`, prefixes
# every job with `synthetic-`, and stamps every report SYNTHETIC.
#
# That isolation is a promise about where a file is written, and a
# promise is the wrong kind of guarantee for this. One `--db` pointed
# somewhere else, one copied row, and the agent would announce a real
# finding built out of numbers nobody measured - with every gate
# genuinely passed, because the gates are about statistics and these
# would be statistically fine.
#
# So the refusal is structural and lives next to the samples: a report
# that declares itself seeded is not evidence, wherever it is stored.

def _seeded(ctx, job, views=5000.0):
    from agents.artifacts import MeasuredMetric
    ctx.store.put(Artifact[PerformanceAnalysis](
        job_id=job, kind="PerformanceAnalysis",
        produced_by="performance_analysis", inputs_hash=f"p-{job}",
        payload=PerformanceAnalysis(
            status="measured", provider="youtube_export", published=True,
            video_id=f"vid{job[:8]}"[:11], window_days=30,
            measured=[MeasuredMetric(metric="views", value=views,
                                     source="_synthetic_export.csv")],
            limitations=["SYNTHETIC - seeded for cohort testing"])))


def test_a_seeded_outcome_is_not_a_sample(learn_ctx):
    from agents.learning import _samples
    _strategy(learn_ctx, "syn01", "fast")
    _seeded(learn_ctx, "syn01")
    assert _samples(learn_ctx.store, learn_ctx.job.job_id) == [], (
        "a report that says SYNTHETIC is not evidence of anything")


def test_a_synthetic_job_id_is_not_a_sample(learn_ctx):
    """The second marker, independent of the first: either disqualifies,
    so losing one in a refactor does not lose the guarantee."""
    from agents.learning import _samples
    _strategy(learn_ctx, "synthetic-0001", "slow")
    _outcome(learn_ctx, "synthetic-0001")
    assert _samples(learn_ctx.store, learn_ctx.job.job_id) == []


def test_thirty_seeded_videos_still_leave_the_agent_with_nothing(learn_ctx):
    """The whole point, stated as the thing that must not happen."""
    from agents.learning import _samples
    for i in range(30):
        job = "syn%03d" % i
        _strategy(learn_ctx, job, "fast" if i % 2 else "slow")
        _seeded(learn_ctx, job, views=9000.0 if i % 2 else 1000.0)

    assert _samples(learn_ctx.store, learn_ctx.job.job_id) == []


def test_a_real_outcome_beside_seeded_ones_is_still_counted(learn_ctx):
    """The guard must reject the seeded rows, not the whole store."""
    from agents.learning import _samples
    _strategy(learn_ctx, "syn01", "fast")
    _seeded(learn_ctx, "syn01")
    _strategy(learn_ctx, "real01", "slow")
    _outcome(learn_ctx, "real01")

    got = _samples(learn_ctx.store, learn_ctx.job.job_id)
    assert [s.pacing for s in got] == ["slow"]


def test_nothing_in_the_server_asks_to_see_seeded_rows():
    """The escape hatch is for `scripts/`, and must stay there. A grep
    is the right test: this is a fact about who calls what, and it
    holds whether or not the call is reached at runtime."""
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[2] / "server"
    offenders = [p.relative_to(root).as_posix()
                 for p in root.rglob("*.py")
                 if "include_seeded" in p.read_text(encoding="utf-8")
                 and p.name != "learning.py"]
    assert offenders == [], offenders

    src = (root / "agents" / "learning.py").read_text(encoding="utf-8")
    assert "include_seeded=True" not in src, (
        "learning.py may DEFINE the flag; it must never pass it")


def test_approval_and_changed_metrics_refresh_with_same_report_count(learn_ctx, tracer_span, monkeypatch):
    from datetime import date, timedelta
    from agents import learning as team
    monkeypatch.delenv("AT_LEARNING_AUTO_APPROVE", raising=False)
    start = date(2025, 1, 1)

    def outcome(i, views, rev):
        job = f"cohort-{i:02d}"
        day = start + timedelta(days=2*i)
        metric = _measured(views, 7, f"test{i:07d}").model_copy(update={
            "first_day": str(day), "last_day": str(day + timedelta(days=6))})
        learn_ctx.store.put(Artifact[PerformanceAnalysis](
            job_id=job, kind="PerformanceAnalysis", revision=rev,
            produced_by="performance_analysis", inputs_hash=f"metric-{i}-{rev}",
            payload=metric))

    for i in range(30):
        _strategy(learn_ctx, f"cohort-{i:02d}", "fast" if i % 2 else "slow")
        outcome(i, 2000 if i % 2 else 1000, 0)
    first = run(learn_ctx, tracer_span).payload
    assert first.finding and not first.learned
    assert first.finding.view_difference_ci95[0] > 0
    assert all(g.state == "passed" for g in first.gates[:-1])
    assert team.approve(learn_ctx.job.job_id, first.evidence_key)
    approved = run(learn_ctx, tracer_span, revision=1).payload
    assert approved.learned and not approved.configuration_changed
    assert "fast" in team.guidance(learn_ctx.store)
    outcome(1, 2100, 1)
    changed = run(learn_ctx, tracer_span, revision=2).payload
    assert first.evidence_key != changed.evidence_key
    assert not changed.learned and not team.guidance(learn_ctx.store)


def test_matching_one_video_twice_never_counts_twice(learn_ctx):
    from agents.learning import _samples
    for job in ("first-job", "second-job"):
        _strategy(learn_ctx, job, "fast")
        other_job(learn_ctx, job, _measured())
    assert len(_samples(learn_ctx.store, learn_ctx.job.job_id)) == 1
    _strategy(learn_ctx, "immature-job", "fast")
    other_job(learn_ctx, "immature-job", _measured(vid="other-vid01", window=3))
    assert len(_samples(learn_ctx.store, learn_ctx.job.job_id)) == 1


def test_one_outlier_cannot_win_the_bootstrap():
    from agents.learning import _Sample, compare, _gates
    samples = [_Sample(str(i), "fast" if i%2 else "slow",
                       5000 if i == 1 else (150 if i >= 24 and i%2 else 100),
                       100, 7, i) for i in range(30)]
    finding = compare(samples)
    assert finding.effect > 0.1 and finding.view_difference_ci95[0] <= 0
    h = history(performance_reports=30, usable_samples=30, window_days=45)
    assert next(g for g in _gates(h, finding) if g.gate == "practical_effect").state == "failed"


def test_creative_rejections_are_recorded_as_feedback(learn_ctx, tracer_span):
    """A held or rewritten cut leaves its reason in the Learning report;
    PASS rows and malformed rows are not invented into feedback."""
    reviews = [
        {"decision": "REWRITE", "score": 61.0, "round": 1, "attempt": 1,
         "reason": "Opening is a static, small gearbox", "issues": ["hook", "pace"]},
        {"decision": "HOLD", "score": 48.0, "round": 2, "attempt": 1,
         "reason": "No distinct setup and result", "review_only_plan": "plan-2"},
        {"decision": "PASS", "score": 82.0, "reason": "fine"},
        {"decision": "HOLD", "reason": ""},
        "garbage",
    ]
    with tracer_span(learn_ctx, "learning") as span:
        art = LearningAgent().execute(learn_ctx, span, performance=a_performance(),
                                      strategy=a_strategy(), plan=an_edit(),
                                      critic=a_critic(), publishing=a_plan(),
                                      creative_reviews=reviews)
    fb = art.payload.creative_feedback
    assert [f.decision for f in fb] == ["REWRITE", "HOLD"]
    assert fb[0].issues == ["hook", "pace"] and fb[0].score == 61.0
    assert fb[1].review_draft_rendered is True
    # recording feedback never approves, learns or changes configuration
    assert art.payload.configuration_changed is False
    assert art.payload.learned is False
    rows = [r for r in learn_ctx.tracer.for_job(learn_ctx.job.job_id)
            if r["node"] == "learning"]
    tools = [t for r in rows for t in r["tool_calls"]]
    recorded = [t for t in tools if t["tool"] == "learning.creative_feedback"]
    assert recorded and recorded[0]["held"] == 1 and recorded[0]["rejections"] == 2
