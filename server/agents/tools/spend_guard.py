"""
Zero-spend guard: one switch that stops every externally billed call.

    AT_ZERO_SPEND=1   (also true / yes / on)

With it set, any outbound call to a host that is not on this machine -
Anthropic, Groq, Gemini, the web-search providers, Lyria music, BigQuery,
starting a VM - raises `ZeroSpendBlocked` BEFORE a request is built. A local
endpoint (localhost, 127.0.0.1, ::1, *.localhost) is still allowed, so a
locally running open model served over an OpenAI-compatible API works.

`ZeroSpendBlocked` is an OSError on purpose: every call site already treats
an OSError as "the provider could not be reached" and falls back to its
deterministic path, without retries and without trying another provider
(the Claude fallback goes through the same guard). So a run under the
guard finishes, says in its trace that each model was blocked, and costs
nothing.

It is off by default, so production behaves exactly as before.
"""

from __future__ import annotations

import os
import urllib.parse

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


class ZeroSpendBlocked(OSError):
    """An externally billed call was refused because AT_ZERO_SPEND is on."""


def zero_spend() -> bool:
    return (os.environ.get("AT_ZERO_SPEND") or "").strip().lower() in {
        "1", "true", "yes", "on"}


def is_local(url: str) -> bool:
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    return host in LOCAL_HOSTS or host.endswith(".localhost")


def check(url: str, what: str) -> None:
    """Raise if zero-spend mode is on and `url` leaves this machine."""
    if zero_spend() and not is_local(url):
        host = urllib.parse.urlsplit(url).hostname or url
        raise ZeroSpendBlocked(
            f"AT_ZERO_SPEND is on: {what} call to {host} blocked "
            "(no paid API calls)")
