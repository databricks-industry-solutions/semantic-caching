import threading
import time

from cache import Cache


def wait_for_background_threads():
    for t in threading.enumerate():
        if t is not threading.current_thread() and t.daemon:
            t.join(timeout=5)


def test_config_names_follow_catalog_and_schema(config):
    assert config.VS_INDEX_FULLNAME_CACHE == "cat.sch.cache_vs_index"
    assert config.VS_INDEX_FULLNAME == "cat.sch.databricks_documentation_vs_index"
    assert "last_accessed" in config.VECTOR_SEARCH_INDEX_SCHEMA_CACHE


def test_warm_then_hit_and_miss(config, client):
    cache = Cache(config, client)
    cache.warm_cache()
    assert len(client.index.rows) == 10

    known = next(iter(client.index.rows.values()))["question"]
    hit = cache.get_from_cache(known)
    assert hit["cache_hit"] and hit["answer"] and hit["score"] >= config.SIMILARITY_THRESHOLD

    config.SIMILARITY_THRESHOLD = 1.1  # nothing can reach this
    miss = cache.get_from_cache(known)
    assert not miss["cache_hit"] and miss["answer"] == ""


def test_hit_refreshes_last_accessed(config, client):
    cache = Cache(config, client)
    cache.store_in_cache("what is model serving", "an answer")
    (row,) = client.index.rows.values()
    before = row["last_accessed"]
    time.sleep(0.01)
    assert cache.get_from_cache("what is model serving")["cache_hit"]
    wait_for_background_threads()
    (row,) = client.index.rows.values()
    assert row["last_accessed"] > before
    assert row["created_at"] == before  # creation time is preserved


def _fill(cache, n):
    for i in range(n):
        cache.store_in_cache(f"question number {i}", f"answer {i}")
        time.sleep(0.002)


def test_fifo_evicts_oldest(config, client):
    cache = Cache(config, client)
    _fill(cache, 6)
    removed = cache.evict(strategy="FIFO", max_documents=4, batch_size=1)
    assert len(removed) == 2 and len(client.index.rows) == 4
    remaining = {r["question"] for r in client.index.rows.values()}
    assert remaining == {f"question number {i}" for i in range(2, 6)}


def test_lru_keeps_recently_used(config, client):
    cache = Cache(config, client)
    _fill(cache, 5)
    cache.get_from_cache("question number 0")  # touch the oldest entry; evict() flushes the update
    cache.evict(strategy="LRU", max_documents=4)
    remaining = {r["question"] for r in client.index.rows.values()}
    assert "question number 0" in remaining and "question number 1" not in remaining


def test_no_eviction_within_limit(config, client):
    cache = Cache(config, client)
    _fill(cache, 3)
    assert cache.evict(strategy="FIFO", max_documents=10) == []
    assert cache.get_indexed_row_count() == 3


def test_upsert_retries_until_index_is_registered(config, client, monkeypatch):
    from databricks.sdk.errors import NotFound
    import cache as cache_module
    monkeypatch.setattr(cache_module.time, "sleep", lambda s: None)
    real_upsert = client.vector_search_indexes.upsert_data_vector_index
    calls = {"n": 0}

    def flaky(index_name, inputs_json):
        calls["n"] += 1
        if calls["n"] < 3:
            raise NotFound("Unity Catalog entity does not exist")
        return real_upsert(index_name, inputs_json)

    client.vector_search_indexes.upsert_data_vector_index = flaky
    Cache(config, client).store_in_cache("q", "a")
    assert calls["n"] == 3 and len(client.index.rows) == 1


def test_lookup_treats_unready_index_as_miss(config, client, monkeypatch):
    from databricks.sdk.errors import BadRequest
    import cache as cache_module
    monkeypatch.setattr(cache_module.time, "sleep", lambda s: None)
    c = Cache(config, client)
    c.store_in_cache("what is model serving", "an answer")

    def not_ready(**kwargs):
        raise BadRequest("Vector index cat.sch.cache_vs_index is not ready.")

    client.vector_search_indexes.query_index = not_ready
    result = c.get_from_cache("what is model serving")
    assert result["cache_hit"] is False and result["answer"] == ""


def test_delete_falls_back_to_single_keys(config, client):
    """If the bulk delete removes fewer rows than requested, the rest are deleted one by one."""
    cache = Cache(config, client)
    _fill(cache, 4)
    real_do = client.api_client.do
    client.api_client.do = lambda *a, **k: {"status": "SUCCESS", "result": {"success_row_count": 1}}
    removed = cache.evict(strategy="FIFO", max_documents=1)
    client.api_client.do = real_do
    assert len(removed) == 3 and len(client.index.rows) == 1


def test_wait_for_index_tolerates_brief_not_found(monkeypatch, client):
    from types import SimpleNamespace
    from databricks.sdk.errors import NotFound
    import utils
    monkeypatch.setattr(utils.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def get_index(index_name):
        calls["n"] += 1
        if calls["n"] < 3:
            raise NotFound("Unity Catalog entity does not exist")
        return SimpleNamespace(status=SimpleNamespace(ready=True, detailed_state="ONLINE", message=""))

    client.vector_search_indexes.get_index = get_index
    utils.wait_for_index_to_be_ready(client, "cat.sch.cache_vs_index")
    assert calls["n"] == 3


def test_clear_cache_waits_until_the_index_is_gone(monkeypatch, config, client):
    from types import SimpleNamespace
    from databricks.sdk.errors import NotFound
    import cache as cache_module
    monkeypatch.setattr(cache_module.time, "sleep", lambda s: None)
    state = {"deleted": False, "lookups_after_delete": 0}

    def get_index(index_name):
        if state["deleted"]:
            state["lookups_after_delete"] += 1
            if state["lookups_after_delete"] > 2:  # deletion completes after a moment
                raise NotFound("Unity Catalog entity does not exist")
        return SimpleNamespace(status=SimpleNamespace(ready=True, detailed_state="ONLINE", message=""))

    client.vector_search_indexes.get_index = get_index
    client.vector_search_indexes.delete_index = lambda name: state.update(deleted=True)
    Cache(config, client).clear_cache()
    assert state["lookups_after_delete"] == 3
