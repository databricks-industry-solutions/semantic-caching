"""Shared building blocks of the two chatbots: a LangChain RAG chain and a ResponsesAgent base class.

Authentication uses the Databricks SDK's default credentials (notebook user or the app's
service principal), passed to databricks-langchain through a WorkspaceClient.
"""
from operator import itemgetter
from typing import Optional
from uuid import uuid4

import mlflow
from databricks.sdk import WorkspaceClient
from databricks_langchain import ChatDatabricks
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from mlflow.entities import SpanType
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import ResponsesAgentRequest, ResponsesAgentResponse

# Trace every LangChain step (retrieval, prompt, LLM call) to the active MLflow experiment
mlflow.langchain.autolog()


def format_context(docs) -> str:
    """Keep only the text of the retrieved chunks."""
    return "".join(f"Passage: {d.page_content}\n" for d in docs)


def make_retriever(config, client: WorkspaceClient, k: int = 5):
    """Retrieve the k most relevant documentation chunks from the Vector Search index.

    Queries the index through the Databricks SDK, so it works with any Databricks
    authentication (notebook user, the app's service principal, or a CLI profile).
    """
    @mlflow.trace(name="retrieve_documentation", span_type=SpanType.RETRIEVER)
    def retrieve(question: str) -> list[Document]:
        response = client.vector_search_indexes.query_index(
            index_name=config.VS_INDEX_FULLNAME,
            columns=["id", "content", "url"],
            query_text=question,
            num_results=k,
        )
        rows = (response.result.data_array or []) if response.result else []
        return [Document(page_content=content, metadata={"doc_uri": url, "chunk_id": str(doc_id)})
                for doc_id, content, url, *_ in rows]

    return retrieve


def build_rag_chain(config, client: WorkspaceClient):
    """Retrieve 5 documentation chunks from Vector Search and answer with the LLM."""
    retriever = RunnableLambda(make_retriever(config, client))
    prompt = ChatPromptTemplate.from_messages([
        ("system", config.LLM_PROMPT_TEMPLATE),
        ("user", "{question}"),
    ])
    # No temperature: current Claude models on Databricks reject the parameter
    llm = ChatDatabricks(
        model=config.LLM_MODEL_SERVING_ENDPOINT_NAME,
        max_tokens=500,
        workspace_client=client,
    )
    return (
        {
            "question": itemgetter("question"),
            "context": itemgetter("question") | retriever | RunnableLambda(format_context),
        }
        | prompt
        | llm
        | StrOutputParser()
    )


def _text(content) -> str:
    """Message content can be a string or a list of content parts."""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if isinstance(part, dict))


class RAGAgentBase(ResponsesAgent):
    """ResponsesAgent wrapper: takes the last user message, returns the answer plus custom outputs."""

    def __init__(self, config, client: Optional[WorkspaceClient] = None):
        self.config = config
        self.client = client or WorkspaceClient()
        self.chain = build_rag_chain(config, self.client)

    def answer(self, question: str, user: str) -> tuple[str, dict]:
        raise NotImplementedError

    @mlflow.trace(span_type=SpanType.AGENT)
    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        messages = [m.model_dump() if hasattr(m, "model_dump") else m for m in request.input]
        question = next(_text(m.get("content", "")) for m in reversed(messages) if m.get("role") == "user")
        user = (request.custom_inputs or {}).get("user", "user")
        answer, custom_outputs = self.answer(question, user)
        return ResponsesAgentResponse(
            output=[self.create_text_output_item(text=answer, id=str(uuid4()))],
            custom_outputs=custom_outputs,
        )

    def ask(self, question: str, user: str = "user") -> ResponsesAgentResponse:
        """Convenience wrapper for notebooks and the app."""
        return self.predict(ResponsesAgentRequest(
            input=[{"role": "user", "content": question}], custom_inputs={"user": user}))


def response_text(response: ResponsesAgentResponse) -> str:
    """Text of the first output item of a ResponsesAgentResponse."""
    item = response.output[0]
    content = item.content if hasattr(item, "content") else item["content"]
    return "".join((c["text"] if isinstance(c, dict) else c.text) for c in content)
