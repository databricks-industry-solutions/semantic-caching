"""RAG chatbot with a semantic cache.

1. Look up the most similar previously answered question in the cache.
2. Cache hit: return the cached answer without calling the retriever or the LLM.
3. Cache miss: run the RAG chain, then store the new question/answer pair in the cache.
"""
from cache import Cache
from chain.rag import RAGAgentBase


class CachedRAGAgent(RAGAgentBase):
    def __init__(self, config, client=None):
        super().__init__(config, client)
        self.cache = Cache(config, self.client)

    def answer(self, question: str, user: str) -> tuple[str, dict]:
        hit = self.cache.get_from_cache(question, creator=user)
        if hit["cache_hit"]:
            return hit["answer"], {"cache_hit": True, "score": hit["score"]}
        answer = self.chain.invoke({"question": question})
        if hit["available"]:  # don't add duplicates while the cache is briefly unavailable
            self.cache.store_in_cache(question=question, answer=answer, creator=user)
        return answer, {"cache_hit": False, "score": hit["score"]}
