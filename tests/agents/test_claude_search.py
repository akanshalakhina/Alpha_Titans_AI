"""Claude's web search as the research provider."""
import json

from agents.tools import search_tools as S


def _reply(found, written):
    return {"stop_reason": "end_turn", "content": [
        {"type": "server_tool_use", "name": "web_search", "input": {"query": "q"}},
        {"type": "web_search_tool_result", "content": [
            {"type": "web_search_result", "url": u, "title": "T " + u,
             "page_age": "2026-12-01"} for u in found]},
        {"type": "text", "text": "Here:\n" + json.dumps(written)}]}


def test_claude_is_the_provider_when_only_a_claude_key_is_set(monkeypatch):
    monkeypatch.delenv("AT_SEARCH_PROVIDER", raising=False)
    monkeypatch.delenv("AT_SEARCH_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    assert S.provider() == "claude" and S.SearchClient().available()
    monkeypatch.setenv("AT_SEARCH_API_KEY", "t")
    assert S.provider() == "tavily"
    monkeypatch.delenv("AT_SEARCH_API_KEY")
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert S.provider() == "none"


def test_only_urls_the_search_returned_are_kept(monkeypatch):
    monkeypatch.delenv("AT_SEARCH_PROVIDER", raising=False)
    monkeypatch.delenv("AT_SEARCH_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    sent = {}

    def fake(self, url, headers, data=None):
        sent["body"] = json.loads(data)
        return _reply(["https://a.example/x", "https://b.example/y"], [
            {"title": "A", "url": "https://a.example/x", "snippet": "real",
             "published": "2026-12-02"},
            {"title": "Made up", "url": "https://invented.example/z",
             "snippet": "not searched"}])

    monkeypatch.setattr(S.SearchClient, "_get_json", fake)
    out = S.SearchClient().search("brick mech", 5)
    assert out.ok and [h.url for h in out.hits] == ["https://a.example/x"]
    tool = sent["body"]["tools"][0]
    assert tool["type"] == "web_search_20260318" and tool["max_uses"] == S.CLAUDE_SEARCH_USES


def test_a_refusal_or_prose_reply_gives_no_hits(monkeypatch):
    monkeypatch.setenv("AT_SEARCH_PROVIDER", "claude")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setattr(S.SearchClient, "_get_json",
                        lambda self, u, h, d=None: {"stop_reason": "refusal", "content": []})
    assert S.SearchClient().search("q", 3).hits == []
    monkeypatch.setattr(S.SearchClient, "_get_json",
                        lambda self, u, h, d=None: _reply(["https://a.example/x"], "no json"))
    assert S.SearchClient().search("q", 3).hits == []
