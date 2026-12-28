"""Databricks App: compare a standard RAG chatbot with a RAG chatbot that uses a semantic cache.

Both chatbots run in this process (see chain/). The app authenticates as its own service
principal; its resources (app.yaml) grant access to the LLM and embedding endpoints, the two
Vector Search indexes and the MLflow experiment that receives the traces.
"""
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor

import mlflow
import streamlit as st

from chain.chain import StandardRAGAgent
from chain.chain_cache import CachedRAGAgent
from chain.rag import response_text
from config import Config

logger = logging.getLogger(__name__)

st.set_page_config(page_title="Semantic caching for RAG", page_icon="⚡", layout="wide")

EXAMPLES = [
    "How does Databricks' feature Genie automate feature engineering for machine learning models?",
    "What is the role of Databricks' feature Genie in automating feature engineering for machine learning models?",
    "What is Databricks Model Serving?",
    "How can I tune hyperparameters on Databricks?",
]


@st.cache_resource(show_spinner="Loading the chatbots...")
def load_agents():
    if os.getenv("MLFLOW_EXPERIMENT_ID"):
        mlflow.set_tracking_uri("databricks")
        mlflow.set_experiment(experiment_id=os.environ["MLFLOW_EXPERIMENT_ID"])
    else:
        mlflow.tracing.disable()
    config = Config()
    return config, StandardRAGAgent(config), CachedRAGAgent(config)


def timed(agent, question, user):
    start = time.perf_counter()
    response = agent.ask(question, user=user)
    return {
        "answer": response_text(response),
        "seconds": time.perf_counter() - start,
        **(response.custom_outputs or {}),
    }


def ask_both(question, user):
    _, standard, cached = load_agents()
    with ThreadPoolExecutor(max_workers=2) as pool:
        s = pool.submit(timed, standard, question, user)
        c = pool.submit(timed, cached, question, user)
        return s.result(), c.result()


def show_answer(column, title, result):
    with column:
        st.markdown(f"**{title}**")
        if result.get("cache_hit"):
            st.success(f"Cache hit · {result['seconds']:.2f} s · similarity {result['score']:.3f}")
        elif "score" in result:
            score = result.get("score")
            st.info(f"Cache miss · {result['seconds']:.2f} s" + (f" · best similarity {score:.3f}" if score is not None else ""))
        else:
            st.info(f"Full RAG pipeline · {result['seconds']:.2f} s")
        st.markdown(result["answer"])


config, _, _ = load_agents()
# Cache entries are shared by all app users, so they are tagged with a generic creator
# rather than the signed-in user's email.
user = "app_user"
history = st.session_state.setdefault("history", [])

st.title("⚡ Semantic caching for RAG")
st.caption(
    "Each question goes to two chatbots: a standard RAG chain, and the same chain behind a semantic cache "
    f"(Vector Search, similarity threshold {config.SIMILARITY_THRESHOLD}). Rephrase a question you asked before "
    "to see the cache answer it without calling the LLM."
)

with st.sidebar:
    st.subheader("Try these")
    for example in EXAMPLES:
        if st.button(example, use_container_width=True):
            st.session_state["pending"] = example

question = st.chat_input("Ask a question about Databricks") or st.session_state.pop("pending", None)
if question:
    with st.spinner("Asking both chatbots..."):
        try:
            standard_result, cached_result = ask_both(question, user)
            history.append({"question": question, "standard": standard_result, "cached": cached_result})
        except Exception:
            logger.exception("Answering %r failed", question)
            st.error("Something went wrong while answering. Please try again; the app logs have the details.")

with st.sidebar:
    if history:
        st.subheader("This session")
        hits = sum(1 for h in history if h["cached"].get("cache_hit"))
        st.metric("Cache hit rate", f"{hits}/{len(history)}")
        st.metric("Avg latency, standard", f"{sum(h['standard']['seconds'] for h in history) / len(history):.2f} s")
        st.metric("Avg latency, with cache", f"{sum(h['cached']['seconds'] for h in history) / len(history):.2f} s")
    st.caption(f"LLM: `{config.LLM_MODEL_SERVING_ENDPOINT_NAME}`")

for item in reversed(history):
    with st.chat_message("user"):
        st.markdown(item["question"])
    left, right = st.columns(2)
    show_answer(left, "Standard RAG", item["standard"])
    show_answer(right, "RAG with semantic cache", item["cached"])
    st.divider()
