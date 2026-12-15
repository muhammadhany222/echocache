import numpy as np
from baselines.threshold_cache import ThresholdCache
from baselines.exact_cache import ExactCache


def _v(x):
    v = np.asarray(x, dtype="float32"); return v / np.linalg.norm(v)


def test_threshold():
    c = ThresholdCache(3, 0.9)
    assert not c.lookup(0, "a", _v([1, 0, 0])).hit            # empty cache -> miss
    c.insert(0, "a", _v([1, 0, 0]))
    d = c.lookup(1, "a", _v([1, 0, 0])); assert d.hit and abs(d.similarity - 1) < 1e-6 and d.matched_qid == 0
    assert not c.lookup(2, "b", _v([0, 1, 0])).hit


def test_exact():
    c = ExactCache(); c.insert(0, "How are you?", None)
    assert c.lookup(1, "how are you", None).hit and not c.lookup(2, "how old are you", None).hit
