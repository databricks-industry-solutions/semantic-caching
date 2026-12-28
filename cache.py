"""Semantic cache on a Mosaic AI Vector Search direct-access index.

Each entry stores a question, its answer and the question's embedding. A new question
is a cache hit when the most similar cached question scores at least
``config.SIMILARITY_THRESHOLD``. Uses the Databricks SDK's default authentication.
"""
import json
import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any, Optional
from uuid import uuid4

import mlflow
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import BadRequest, NotFound
from databricks.sdk.service.vectorsearch import (
    DirectAccessVectorIndexSpec,
    EmbeddingVectorColumn,
    VectorIndexType,
)

import utils

logger = logging.getLogger(__name__)

ENTRY_COLUMNS = ["id", "creator", "question", "answer", "access_level", "created_at", "last_accessed"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _timestamp(value: Any) -> float:
    """Sort key for timestamps returned by Vector Search (ISO strings or epoch numbers)."""
    if value is None or value == "":
        return float("-inf")
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return float("-inf")


def _struct_to_dict(struct) -> dict:
    """Convert a scan_index row (Struct of key/Value entries) to a plain dict."""
    row = {}
    for entry in struct.fields or []:
        v = entry.value
        if v is None:
            row[entry.key] = None
        elif v.string_value is not None:
            row[entry.key] = v.string_value
        elif v.number_value is not None:
            row[entry.key] = v.number_value
        elif v.bool_value is not None:
            row[entry.key] = v.bool_value
        else:
            row[entry.key] = None
    return row


class Cache:
    def __init__(self, config, client: Optional[WorkspaceClient] = None):
        self.config = config
        self.w = client or WorkspaceClient()
        self.index_name = config.VS_INDEX_FULLNAME_CACHE
        self._pending: list[threading.Thread] = []  # background last_accessed updates

    # ------------------------------------------------------------------ lifecycle
    def create_cache(self):
        """Create the Vector Search endpoint (if needed) and the direct-access cache index."""
        utils.create_or_wait_for_endpoint(self.w, self.config.VECTOR_SEARCH_ENDPOINT_NAME)
        if not utils.index_exists(self.w, self.index_name):
            self.w.vector_search_indexes.create_index(
                name=self.index_name,
                endpoint_name=self.config.VECTOR_SEARCH_ENDPOINT_NAME,
                primary_key=self.config.VECTOR_SEARCH_INDEX_CONFIG_CACHE["primary_key"],
                index_type=VectorIndexType.DIRECT_ACCESS,
                direct_access_index_spec=DirectAccessVectorIndexSpec(
                    embedding_vector_columns=[EmbeddingVectorColumn(
                        name=self.config.VECTOR_SEARCH_INDEX_CONFIG_CACHE["embedding_vector_column"],
                        embedding_dimension=self.config.EMBEDDING_DIMENSION)],
                    schema_json=json.dumps(self.config.VECTOR_SEARCH_INDEX_SCHEMA_CACHE),
                ),
            )
        utils.wait_for_index_to_be_ready(self.w, self.index_name)
        logger.info("Cache index %s is ready", self.index_name)

    def clear_cache(self, timeout_minutes: int = 10):
        """Delete the cache index if it exists, and wait until it is gone.

        Deletion is asynchronous: without the wait, a following ``create_cache`` would
        still see the old index, skip creating a new one, and then lose it.
        """
        if not utils.index_exists(self.w, self.index_name):
            logger.info("Cache index %s does not exist", self.index_name)
            return
        self.w.vector_search_indexes.delete_index(self.index_name)
        deadline = time.time() + timeout_minutes * 60
        while utils.index_exists(self.w, self.index_name):
            if time.time() > deadline:
                raise TimeoutError(f"Cache index {self.index_name} still exists after {timeout_minutes} minutes")
            time.sleep(5)
        logger.info("Cache index %s deleted", self.index_name)

    # ------------------------------------------------------------------ embeddings
    def get_embedding(self, text: str) -> list[float]:
        response = self.w.serving_endpoints.query(name=self.config.EMBEDDING_MODEL_SERVING_ENDPOINT_NAME, input=[text])
        return list(response.data[0].embedding)

    def _upsert(self, documents: list[dict], attempts: int = 12):
        """Write rows to the cache index.

        A newly created index can report ready before Unity Catalog has registered it,
        so writes that fail with "does not exist" are retried for up to two minutes.
        """
        if not documents:
            return
        for attempt in range(attempts):
            try:
                self.w.vector_search_indexes.upsert_data_vector_index(self.index_name, json.dumps(documents))
                return
            except NotFound:
                if attempt == attempts - 1:
                    raise
                time.sleep(10)

    # ------------------------------------------------------------------ warm / read / write
    @staticmethod
    def load_data(file_path):
        with open(file_path) as f:
            return [json.loads(line) for line in f if line.strip()]

    def warm_cache(self, batch_size: int = 100):
        """Load pre-answered questions (``data/synthetic_qa.txt``) into the cache."""
        data = Cache.load_data(self.config.CACHE_WARMING_FILE_PATH)
        batch = []
        for idx, item in enumerate(data):
            if "question" not in item or "answer" not in item:
                continue
            now = _now()
            batch.append({
                "id": str(idx), "creator": "system", "question": item["question"], "answer": item["answer"],
                "access_level": 0, "created_at": now, "last_accessed": now,
                "text_vector": self.get_embedding(item["question"]),
            })
            if len(batch) >= batch_size:
                self._upsert(batch)
                batch = []
        self._upsert(batch)
        utils.wait_for_index_to_be_ready(self.w, self.index_name)
        logger.info("Warmed cache %s with %d entries", self.index_name, len(data))

    @mlflow.trace(name="semantic_cache_lookup", span_type="CACHE")
    def get_from_cache(self, question: str, creator: str = "user", access_level: int = 0) -> dict:
        """Look up the most similar cached question.

        Returns ``{"question", "answer", "cache_hit", "score", "id", "available"}``; ``answer``
        is empty on a miss, ``id`` is the matched entry on a hit, and ``available`` is False if
        the cache could not be queried. A hit refreshes the entry's ``last_accessed`` timestamp
        (used by LRU eviction).
        """
        result = {"question": question, "answer": "", "cache_hit": False, "score": None, "id": None, "available": True}
        embedding = self.get_embedding(question)
        response = self._query(embedding)
        if response is None:  # cache temporarily unavailable: answer without it
            result["available"] = False
            return result
        rows = (response.result.data_array or []) if response.result else []
        if not rows:
            return result
        row = rows[0]
        score = float(row[-1])  # the similarity score is the last column
        result["score"] = score
        if score >= self.config.SIMILARITY_THRESHOLD:
            entry = dict(zip(ENTRY_COLUMNS, row[:len(ENTRY_COLUMNS)]))
            result.update(answer=entry["answer"], cache_hit=True, id=entry["id"])
            # Refresh last_accessed in the background so the hit returns immediately
            thread = threading.Thread(target=self._touch, args=(entry,), daemon=True)
            thread.start()
            self._pending = [t for t in self._pending if t.is_alive()] + [thread]
        return result

    def _query(self, embedding: list[float], attempts: int = 6, wait_seconds: float = 5):
        """Find the most similar cache entry.

        A direct-access index can briefly report "not ready" while it ingests new rows.
        Retry for a short while, then return None so the caller treats it as a cache miss.
        """
        for attempt in range(attempts):
            try:
                return self.w.vector_search_indexes.query_index(
                    index_name=self.index_name, columns=ENTRY_COLUMNS, query_vector=embedding, num_results=1)
            except BadRequest as e:
                if "not ready" not in str(e).lower():
                    raise
                if attempt < attempts - 1:
                    time.sleep(wait_seconds)
        logger.warning("Cache index %s is not ready; treating the lookup as a cache miss", self.index_name)
        return None

    def _touch(self, entry: dict):
        """Refresh last_accessed of a cache entry (re-upserts the row with its embedding)."""
        try:
            self._upsert([{
                **{k: entry[k] for k in ENTRY_COLUMNS},
                "access_level": int(entry["access_level"] or 0),
                "last_accessed": _now(),
                "text_vector": self.get_embedding(entry["question"]),
            }])
        except Exception as e:  # never fail a cache hit because of bookkeeping
            logger.warning("Could not update last_accessed for cache entry %s: %s", entry.get("id"), e)

    @mlflow.trace(name="semantic_cache_store", span_type="CACHE")
    def store_in_cache(self, question: str, answer: str, creator: str = "user", access_level: int = 0):
        now = _now()
        self._upsert([{
            "id": str(uuid4()), "creator": creator, "question": question, "answer": answer,
            "access_level": access_level, "created_at": now, "last_accessed": now,
            "text_vector": self.get_embedding(question),
        }])

    def _delete(self, ids: list[str]):
        """Delete cache entries by primary key.

        The keys are sent as a JSON body: the SDK's delete_data_vector_index sends them as
        query parameters, and the service then deletes only the first key. If fewer rows
        than requested are deleted, the rest is deleted one key per call.
        """
        if not ids:
            return
        response = self.w.api_client.do(
            "DELETE", f"/api/2.0/vector-search/indexes/{self.index_name}/delete-data", body={"primary_keys": ids})
        deleted = ((response or {}).get("result") or {}).get("success_row_count", 0)
        if deleted < len(ids):
            for key in ids:
                self.w.vector_search_indexes.delete_data_vector_index(self.index_name, [key])

    def flush(self):
        """Finish pending last_accessed updates and wait until the index has ingested all writes.

        Reads right after writes can return stale rows, so call this before inspecting or evicting.
        """
        for thread in self._pending:
            thread.join(timeout=60)
        self._pending = []
        utils.wait_for_index_to_be_ready(self.w, self.index_name)

    # ------------------------------------------------------------------ eviction
    def list_entries(self, page_size: int = 500) -> list[dict]:
        """Return all cache entries (without embeddings) by scanning the index."""
        entries, last_key = [], None
        while True:
            page = self.w.vector_search_indexes.scan_index(
                self.index_name, last_primary_key=last_key, num_results=page_size)
            rows = [_struct_to_dict(s) for s in (page.data or [])]
            entries.extend({k: r.get(k) for k in ENTRY_COLUMNS} for r in rows)
            if not rows or not page.last_primary_key or page.last_primary_key == last_key:
                return entries
            last_key = page.last_primary_key

    def get_indexed_row_count(self) -> int:
        return len(self.list_entries())

    def evict(self, strategy: str = "FIFO", max_documents: int = 1000, batch_size: int = 100) -> list[str]:
        """Shrink the cache to ``max_documents`` entries.

        - ``FIFO`` removes the entries created first (``created_at``).
        - ``LRU`` removes the entries used least recently (``last_accessed``).

        Returns the IDs of the removed entries.
        """
        sort_column = {"FIFO": "created_at", "LRU": "last_accessed"}.get(strategy)
        if sort_column is None:
            raise ValueError(f"Unknown eviction strategy: {strategy}")
        self.flush()  # make sure recent hits and inserts are visible
        entries = self.list_entries()
        overflow = len(entries) - max_documents
        if overflow <= 0:
            logger.info("Cache size (%d) is within the limit (%d); nothing to evict", len(entries), max_documents)
            return []
        entries.sort(key=lambda e: _timestamp(e.get(sort_column) or e.get("created_at")))
        to_remove = [e["id"] for e in entries[:overflow]]
        for i in range(0, len(to_remove), batch_size):
            self._delete(to_remove[i:i + batch_size])
        utils.wait_for_index_to_be_ready(self.w, self.index_name)
        logger.info("Evicted %d entries from the cache (%s)", len(to_remove), strategy)
        return to_remove
