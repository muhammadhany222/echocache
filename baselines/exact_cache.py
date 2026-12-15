"""B2: exact-match cache on normalized text."""
from common.cache_base import SemanticCache, Decision, timer
from common.text import normalize


class ExactCache(SemanticCache):
    def __init__(self, dim: int | None = None):
        self.d: dict[str, int] = {}

    def lookup(self, qid, text, emb):
        t = timer(); k = normalize(text)
        if k in self.d:
            return Decision(True, self.d[k], 1.0, "exact", t())
        return Decision(False, None, None, "miss", t())

    def insert(self, qid, text, emb, response=None):
        self.d.setdefault(normalize(text), qid)
