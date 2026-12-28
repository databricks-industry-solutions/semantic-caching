"""Vector Search helpers built on the Databricks SDK.

All functions use the SDK's default authentication: the notebook user in a notebook,
the app's service principal in the Databricks App. No tokens are passed around.
"""
import time

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound, ResourceAlreadyExists
from databricks.sdk.service.vectorsearch import (
    DeltaSyncVectorIndexSpecRequest,
    EmbeddingSourceColumn,
    EndpointStatusState,
    EndpointType,
    PipelineType,
    VectorIndexType,
)


def vs_endpoint_exists(w: WorkspaceClient, endpoint_name: str) -> bool:
    try:
        w.vector_search_endpoints.get_endpoint(endpoint_name)
        return True
    except NotFound:
        return False


def create_or_wait_for_endpoint(w: WorkspaceClient, endpoint_name: str, timeout_minutes: int = 30):
    """Create a STANDARD Vector Search endpoint if needed and wait until it is online.

    STANDARD endpoints give the low query latency a semantic cache needs.
    """
    if not vs_endpoint_exists(w, endpoint_name):
        print(f"Creating Vector Search endpoint {endpoint_name} (this can take a few minutes)...")
        try:
            w.vector_search_endpoints.create_endpoint(name=endpoint_name, endpoint_type=EndpointType.STANDARD)
        except ResourceAlreadyExists:
            pass
    deadline = time.time() + timeout_minutes * 60
    while time.time() < deadline:
        state = w.vector_search_endpoints.get_endpoint(endpoint_name).endpoint_status.state
        if state == EndpointStatusState.ONLINE:
            return
        if state not in (EndpointStatusState.PROVISIONING, EndpointStatusState.STARTING):
            raise RuntimeError(f"Vector Search endpoint {endpoint_name} is in state {state}")
        time.sleep(15)
    raise TimeoutError(f"Vector Search endpoint {endpoint_name} is not online after {timeout_minutes} minutes")


def index_exists(w: WorkspaceClient, index_name: str) -> bool:
    try:
        w.vector_search_indexes.get_index(index_name)
        return True
    except NotFound:
        return False


def wait_for_index_to_be_ready(w: WorkspaceClient, index_name: str, timeout_minutes: int = 60,
                               not_found_grace_seconds: int = 120):
    """Wait until the index is ready to serve queries (initial sync included).

    A newly created index can take a moment to become visible in Unity Catalog, so
    "not found" is tolerated for ``not_found_grace_seconds``.
    """
    start = time.time()
    deadline = start + timeout_minutes * 60
    while time.time() < deadline:
        try:
            status = w.vector_search_indexes.get_index(index_name).status
        except NotFound:
            if time.time() - start > not_found_grace_seconds:
                raise
            time.sleep(10)
            continue
        if status and status.ready:
            return
        # detailed_state is only reported by newer SDK versions
        state = str(getattr(status, "detailed_state", None) or "")
        if "FAILED" in state.upper():
            raise RuntimeError(f"Index {index_name} failed: {getattr(status, 'message', '')}")
        time.sleep(15)
    raise TimeoutError(f"Index {index_name} is not ready after {timeout_minutes} minutes")


def create_or_sync_delta_sync_index(w: WorkspaceClient, endpoint_name: str, index_name: str, source_table: str,
                                    primary_key: str, text_column: str, embedding_endpoint: str):
    """Create a Delta Sync index with managed embeddings, or sync an existing one."""
    if not index_exists(w, index_name):
        print(f"Creating index {index_name} on endpoint {endpoint_name}...")
        w.vector_search_indexes.create_index(
            name=index_name,
            endpoint_name=endpoint_name,
            primary_key=primary_key,
            index_type=VectorIndexType.DELTA_SYNC,
            delta_sync_index_spec=DeltaSyncVectorIndexSpecRequest(
                source_table=source_table,
                pipeline_type=PipelineType.TRIGGERED,
                embedding_source_columns=[EmbeddingSourceColumn(
                    name=text_column, embedding_model_endpoint_name=embedding_endpoint)],
            ),
        )
    else:
        wait_for_index_to_be_ready(w, index_name)
        print(f"Index {index_name} exists; triggering a sync")
        try:
            w.vector_search_indexes.sync_index(index_name)
        except Exception as e:  # a sync may already be running
            if "already" not in str(e).lower() and "running" not in str(e).lower():
                raise
    wait_for_index_to_be_ready(w, index_name)
    print(f"Index {index_name} is ready")
