"""Standard RAG chatbot (the benchmark): always retrieves and calls the LLM."""
from chain.rag import RAGAgentBase


class StandardRAGAgent(RAGAgentBase):
    def answer(self, question: str, user: str) -> tuple[str, dict]:
        return self.chain.invoke({"question": question}), {"cache_hit": False}
