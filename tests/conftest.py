import json
import math
import os
import sys
from types import SimpleNamespace

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402

mlflow.tracing.disable()


def _embed(text: str) -> list[float]:
    """Deterministic toy embedding: bag of lowercase words hashed into 8 dims, normalized."""
    vec = [0.0] * 8
    for word in text.lower().replace("?", "").split():
        vec[sum(map(ord, word)) % 8] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class FakeIndex:
    """In-memory stand-in for a direct-access Vector Search index."""

    def __init__(self):
        self.rows = {}

    def score(self, a, b):
        dist2 = sum((x - y) ** 2 for x, y in zip(a, b))
        return 1.0 / (1.0 + dist2)


class FakeWorkspaceClient:
    def __init__(self):
        self.index = FakeIndex()
        self.embedding_calls = 0
        idx = self.index

        def query(name, input):
            self.embedding_calls += 1
            return SimpleNamespace(data=[SimpleNamespace(embedding=_embed(input[0]))])

        def query_index(index_name, columns, query_vector, num_results):
            ranked = sorted(idx.rows.values(), key=lambda r: -idx.score(r["text_vector"], query_vector))[:num_results]
            data = [[r.get(c) for c in columns] + [idx.score(r["text_vector"], query_vector)] for r in ranked]
            return SimpleNamespace(result=SimpleNamespace(data_array=data))

        def upsert(index_name, inputs_json):
            for row in json.loads(inputs_json):
                idx.rows[row["id"]] = row

        def scan_index(index_name, last_primary_key=None, num_results=10):
            keys = sorted(idx.rows)
            start = keys.index(last_primary_key) + 1 if last_primary_key else 0
            page = keys[start:start + num_results]
            to_struct = lambda r: SimpleNamespace(fields=[
                SimpleNamespace(key=k, value=SimpleNamespace(string_value=v if isinstance(v, str) else None,
                                                             number_value=v if isinstance(v, (int, float)) else None,
                                                             bool_value=None))
                for k, v in r.items() if k != "text_vector"])
            return SimpleNamespace(data=[to_struct(idx.rows[k]) for k in page],
                                   last_primary_key=page[-1] if page else None)

        def delete(index_name, primary_keys):
            for k in primary_keys:
                idx.rows.pop(k, None)

        def api_do(method, path, body=None, **kwargs):
            assert method == "DELETE" and path.endswith("/delete-data")
            keys = [k for k in body["primary_keys"] if k in idx.rows]
            delete(None, keys)
            return {"status": "SUCCESS", "result": {"success_row_count": len(keys)}}

        self.api_client = SimpleNamespace(do=api_do)
        self.serving_endpoints = SimpleNamespace(query=query)
        def get_index(index_name):
            return SimpleNamespace(status=SimpleNamespace(ready=True, detailed_state="ONLINE", message=""))

        self.vector_search_indexes = SimpleNamespace(
            query_index=query_index, upsert_data_vector_index=upsert, scan_index=scan_index,
            delete_data_vector_index=delete, get_index=get_index)


@pytest.fixture
def client():
    return FakeWorkspaceClient()


@pytest.fixture
def config():
    from config import Config
    return Config(catalog="cat", schema="sch", vector_search_endpoint="vs")
