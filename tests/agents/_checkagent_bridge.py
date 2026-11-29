"""
The seam between Alpha Titans agents and CheckAgent.

Two directions, both through hooks the agents already have - no agent code
knows CheckAgent exists:

  * IN:  `transport_from(mock)` turns a CheckAgent `MockLLM` into the
         `LLMClient(transport=...)` callable every agent accepts. An injected
         fault (rate limit, server error, ...) becomes an `LLMReply` with an
         `error`, which is exactly what the real HTTP path hands an agent once
         its own retries are spent.
  * OUT: `span_to_run(span)` turns one trace span - the dict that
         `TraceRecorder.for_job` and `/api/v2/jobs/{id}/trace` return - into a
         CheckAgent `AgentRun`, so its assertions and its multi-agent trace
         can read what an agent did.

Not collected by pytest (leading underscore); imported by
test_checkagent_contract.py only after `pytest.importorskip("checkagent")`.
"""
from __future__ import annotations

from typing import Any

from checkagent import AgentInput, AgentRun, Step, ToolCall
from checkagent.mock.llm import MockLLM

from agents.tools.llm_tools import LLMReply

# what one fake call costs, so token accounting has something to count
TOKENS_IN, TOKENS_OUT = 200, 40


def transport_from(mock: MockLLM):
    """A CheckAgent MockLLM as an Alpha Titans LLM transport.

    `transport.prompts` lists every prompt the agent sent. Count calls with
    it, not `mock.call_count`: MockLLM raises an injected fault BEFORE it
    records the call, so a faulted call never reaches its own counter.
    """
    def transport(prompt: str, max_tokens: int, images=None) -> LLMReply:
        transport.prompts.append(prompt)
        try:
            text = mock.complete_sync(prompt)
        except Exception as exc:                  # an injected fault
            return LLMReply(text="", error=f"{type(exc).__name__}: {exc}")
        return LLMReply(text=text, tokens_in=TOKENS_IN,
                        tokens_out=TOKENS_OUT, usd=0.001,
                        meta={"provider": "checkagent-mock"})
    transport.prompts = []
    return transport


def span_to_run(span: dict, final_output: Any = None) -> AgentRun:
    """One trace span -> one AgentRun (one step, the span's tool calls)."""
    calls = [ToolCall(name=c.get("tool", "?"),
                      arguments={k: v for k, v in c.items() if k != "tool"})
             for c in span.get("tool_calls") or []]
    dur = None
    if span.get("ended_at") and span.get("started_at"):
        dur = (span["ended_at"] - span["started_at"]) * 1000
    return AgentRun(
        input=AgentInput(query=span.get("node") or ""),
        steps=[Step(step_index=0, tool_calls=calls,
                    prompt_tokens=span.get("tokens_in"),
                    completion_tokens=span.get("tokens_out"),
                    duration_ms=dur,
                    metadata={"notes": span.get("notes") or [],
                              "fallback_used": span.get("fallback_used"),
                              "status": span.get("status")})],
        final_output=final_output,
        error=span.get("error"),
        duration_ms=dur,
        agent_id=span.get("agent"),
        agent_name=span.get("agent"),
        total_prompt_tokens=span.get("tokens_in"),
        total_completion_tokens=span.get("tokens_out"),
        metadata={"attempt": span.get("attempt"), "seq": span.get("seq"),
                  "status": span.get("status")})


def last_run(ctx, agent_id: str, art) -> AgentRun:
    """The AgentRun for the most recent span this agent wrote in this job."""
    spans = [s for s in ctx.tracer.for_job(ctx.job.job_id)
             if s.get("agent") == agent_id]
    assert spans, f"{agent_id} wrote no trace span"
    return span_to_run(spans[-1], final_output=art.payload.model_dump())
