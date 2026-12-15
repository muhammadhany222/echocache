"""B1: no cache - every request goes to the LLM."""
from common.cache_base import SemanticCache, Decision


class NoCache(SemanticCache):
    def __init__(self, dim: int | None = None): pass
    def lookup(self, qid, text, emb): return Decision(False, None, None, "miss", 0.0)
    def insert(self, qid, text, emb, response=None): pass
