# Semantic Caching – How to Run

## Prerequisites

- A Databricks workspace with Unity Catalog, **serverless compute**, Mosaic AI Vector Search, Foundation Model APIs and Databricks Apps.
- The Foundation Model endpoints `databricks-claude-sonnet-5-5` (chat model and evaluation judge) and `databricks-gte-large-en` (embeddings). Change them in `config.py` if needed.
- Permission to create a schema (and optionally a catalog), a Vector Search endpoint and a Databricks App.

No cluster, access tokens or secrets are needed. The notebooks and the app use Databricks' default authentication (your identity in notebooks, the app's service principal in the app).

## Run the notebooks

1. Clone this repository into a Databricks [Git folder](https://docs.databricks.com/aws/en/repos/).
2. Attach each notebook to **Serverless** and run them in order:

| Notebook | Creates |
|----------|---------|
| `00_introduction` | – (similarity analysis of the test questions) |
| `01_data_preparation` | Tables `databricks_documentation` and `eval_databricks_documentation`, a STANDARD Vector Search endpoint, the index `databricks_documentation_vs_index` |
| `02_rag_chatbot` | MLflow experiment with traces |
| `03_rag_chatbot_with_cache` | Direct-access index `cache_vs_index` (the semantic cache), warmed with `data/synthetic_qa.txt` |
| `04_evaluate` | Two MLflow evaluation runs (quality, latency, cache hit rate) |
| `05_cache_eviction` | – (evicts entries from the cache) |
| `06_deploy_app` | The Databricks App (`app.py`) |

### Widgets

| Widget | Default | Notebooks |
|--------|---------|-----------|
| `catalog` | `semantic_cache_solacc` | `01`–`06` |
| `schema` | `chatbot_rag` | `01`–`06` |
| `vector_search_endpoint` | `semantic_cache_vs_endpoint` (created if missing) | `01`–`06` |
| `experiment_name` | `semantic_cache_solacc` (in your home folder) | `02`–`04`, `06` |
| `app_name` | `semantic-cache-chatbot` | `06` |

If you can't create catalogs, set `catalog` to an existing catalog where you can create schemas.

## The app

`06_deploy_app` creates a Databricks App with access to the two model endpoints, the two Vector Search indexes and the MLflow experiment, and deploys this folder. Each question is sent to both chatbots; the app shows the two answers side by side with their latency and whether the cache was hit.

To run the app locally: `uv sync`, set `DATABRICKS_CONFIG_PROFILE` and `SC_CATALOG` / `SC_SCHEMA` (see `config.py`), then `uv run streamlit run app.py`.

## Run everything as one job (optional)

The repository includes a [Declarative Automation Bundle](https://docs.databricks.com/aws/en/dev-tools/bundles/) with a serverless job that runs all notebooks and deploys the app:

```bash
databricks bundle deploy --profile <profile> --var catalog=<catalog>
databricks bundle run semantic_caching --profile <profile>
```

Other variables: `schema`, `vector_search_endpoint`, `experiment_name`, `app_name`.

## Dependencies

- **App:** `pyproject.toml` lists the direct dependencies; `uv.lock` pins the full set, which Databricks Apps installs. Change dependencies in `pyproject.toml` and run `uv lock`. `uv.lock` must reference public PyPI (`https://pypi.org/simple`).
- **Notebooks:** install their packages with `%pip` on top of the serverless environment.
- `mcp<2` is pinned because `langchain-mcp-adapters` (imported by `databricks-langchain`) does not work with `mcp` 2.x yet.

## Offline tests

```bash
uv run --group dev pytest
```

The tests cover the cache (hits, misses, LRU timestamps, FIFO and LRU eviction) and the two agents with an in-memory stand-in for Vector Search; no workspace is needed.

## Clean up

Delete the app (**Apps** page), the Vector Search endpoint (**Compute → Vector Search**), and the schema: `DROP SCHEMA <catalog>.<schema> CASCADE`.
