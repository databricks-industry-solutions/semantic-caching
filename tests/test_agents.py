from langchain_core.runnables import RunnableLambda

import chain.rag as rag
from chain.chain import StandardRAGAgent
from chain.chain_cache import CachedRAGAgent
from chain.rag import response_text


class CountingChain:
    def __init__(self):
        self.calls = 0

    def build(self, config, client):
        def run(inputs):
            self.calls += 1
            return f"generated answer to: {inputs['question']}"
        return RunnableLambda(run)


def test_standard_agent_always_calls_chain(monkeypatch, config, client):
    counter = CountingChain()
    monkeypatch.setattr(rag, "build_rag_chain", counter.build)
    agent = StandardRAGAgent(config, client)
    response = agent.ask("What is Model Serving?")
    assert response_text(response) == "generated answer to: What is Model Serving?"
    assert response.custom_outputs == {"cache_hit": False}
    agent.ask("What is Model Serving?")
    assert counter.calls == 2


def test_cached_agent_stores_on_miss_and_hits_next_time(monkeypatch, config, client):
    counter = CountingChain()
    monkeypatch.setattr(rag, "build_rag_chain", counter.build)
    agent = CachedRAGAgent(config, client)

    first = agent.ask("What is Model Serving?", user="analyst@example.com")
    assert first.custom_outputs["cache_hit"] is False
    assert counter.calls == 1
    (row,) = client.index.rows.values()
    assert row["creator"] == "analyst@example.com"

    second = agent.ask("What is Model Serving?")
    assert second.custom_outputs["cache_hit"] is True
    assert response_text(second) == response_text(first)
    assert counter.calls == 1  # no LLM call on a cache hit


def test_cached_agent_does_not_store_when_cache_unavailable(monkeypatch, config, client):
    counter = CountingChain()
    monkeypatch.setattr(rag, "build_rag_chain", counter.build)
    agent = CachedRAGAgent(config, client)
    monkeypatch.setattr(agent.cache, "get_from_cache", lambda q, creator="user": {
        "question": q, "answer": "", "cache_hit": False, "score": None, "id": None, "available": False})
    response = agent.ask("What is Model Serving?")
    assert response.custom_outputs["cache_hit"] is False
    assert counter.calls == 1 and client.index.rows == {}  # answered, but not stored
