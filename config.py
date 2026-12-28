"""Configuration shared by the notebooks and the Databricks App.

Values come from constructor arguments (the notebooks pass their widget values) or
environment variables (the app gets them from app.yaml / its resources), with the
defaults below as a fallback. Nothing in this file needs to be edited to run the
accelerator in another workspace.
"""
import os


def _env(name, default):
    value = os.getenv(name)
    return value if value else default


class Config:
    def __init__(self, catalog=None, schema=None, vector_search_endpoint=None,
                 llm_endpoint=None, embedding_endpoint=None):
        # Models (Databricks Foundation Model APIs)
        self.LLM_MODEL_SERVING_ENDPOINT_NAME = llm_endpoint or _env("SC_LLM_ENDPOINT", "databricks-claude-sonnet-5-5")
        self.EMBEDDING_MODEL_SERVING_ENDPOINT_NAME = embedding_endpoint or _env("SC_EMBEDDING_ENDPOINT", "databricks-gte-large-en")

        # Unity Catalog location of the tables and Vector Search indexes
        self.CATALOG = catalog or _env("SC_CATALOG", "semantic_cache_solacc")
        self.SCHEMA = schema or _env("SC_SCHEMA", "chatbot_rag")
        self.VECTOR_SEARCH_ENDPOINT_NAME = vector_search_endpoint or _env("SC_VECTOR_SEARCH_ENDPOINT", "semantic_cache_vs_endpoint")

        prefix = f"{self.CATALOG}.{self.SCHEMA}"
        self.SOURCE_TABLE_FULLNAME = f"{prefix}.databricks_documentation"
        self.EVALUATION_TABLE_FULLNAME = f"{prefix}.eval_databricks_documentation"
        # The app receives the index names from its resources (SC_DOCS_INDEX / SC_CACHE_INDEX)
        self.VS_INDEX_FULLNAME = _env("SC_DOCS_INDEX", f"{prefix}.databricks_documentation_vs_index")
        self.VS_INDEX_FULLNAME_CACHE = _env("SC_CACHE_INDEX", f"{prefix}.cache_vs_index")

        # Semantic cache
        self.CACHE_WARMING_FILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "synthetic_qa.txt")
        # Minimum Vector Search similarity score, 1 / (1 + L2 distance^2), for a cache hit.
        # See 00_introduction for how this threshold trades hit rate against precision.
        self.SIMILARITY_THRESHOLD = float(_env("SC_SIMILARITY_THRESHOLD", "0.01"))

        self.EMBEDDING_DIMENSION = 1024
        self.VECTOR_SEARCH_INDEX_SCHEMA_CACHE = {
            "id": "string",
            "creator": "string",
            "question": "string",
            "answer": "string",
            "access_level": "int",
            "created_at": "timestamp",
            "last_accessed": "timestamp",  # updated on every cache hit (LRU eviction)
            "text_vector": "array<float>",
        }
        self.VECTOR_SEARCH_INDEX_CONFIG_CACHE = {
            "primary_key": "id",
            "embedding_dimension": self.EMBEDDING_DIMENSION,
            "embedding_vector_column": "text_vector",
        }

        self.LLM_PROMPT_TEMPLATE = """You are an assistant that answers questions. Use the following pieces of retrieved context to answer the question. Some pieces of context may be irrelevant, in which case you should not use them to form the answer.\n\nContext: {context}"""

        self.INPUT_EXAMPLE = {"input": [{"role": "user", "content": "What is Databricks Model Serving?"}]}
