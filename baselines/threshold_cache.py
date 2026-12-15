"""B3: fixed-threshold semantic cache. Reuse iff cosine(query, nearest cached prompt) >= tau."""
from common.cache_base import SemanticCache, Decision, FaissStore, timer


class ThresholdCache(SemanticCache):
    def __init__(self, dim: int, tau: float):
        self.tau, self.store = tau, FaissStore(dim)

    def lookup(self, qid, text, emb):
        t = timer()
        s, i = self.store.search(emb, 1)
        if len(s) == 0:
            return Decision(False, None, None, "miss", t())
        s0, q0 = float(s[0]), self.store.qids[int(i[0])]
        return Decision(s0 >= self.tau, q0, s0, "high" if s0 >= self.tau else "low", t())

    def insert(self, qid, text, emb, response=None):
        self.store.add(qid, text, emb, response)
