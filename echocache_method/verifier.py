"""Verifiers for borderline matches (task Y2).
Main: cross-encoder trained on STS-B (NOT the Quora cross-encoder -> that one was trained on QQP and would leak labels).
Ablation: LLM-as-judge via the VM's LLM (slow on CPU; use on small samples only)."""
from __future__ import annotations
import numpy as np

DEFAULT_CE = "cross-encoder/stsb-distilroberta-base"


class CrossEncoderVerifier:
    name = "cross_encoder"

    def __init__(self, model_name: str = DEFAULT_CE):
        from sentence_transformers import CrossEncoder
        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def score(self, pairs: list[tuple[str, str]], batch_size: int = 64) -> np.ndarray:
        """Semantic-equivalence score in [0, 1] for each (query, cached_prompt) pair."""
        if not pairs:
            return np.zeros(0, dtype=np.float32)
        return np.asarray(self.model.predict(pairs, batch_size=batch_size, show_progress_bar=False),
                          dtype=np.float32)


JUDGE_PROMPT = ("Do these two requests ask for the same information, so that one answer would correctly "
                "serve both? Reply with only YES or NO.\nRequest A: {a}\nRequest B: {b}")


class LLMJudgeVerifier:
    name = "llm_judge"

    def __init__(self):
        from common.llm_client import ask_llm
        self.ask = ask_llm

    def score(self, pairs, batch_size=None) -> np.ndarray:
        out = []
        for a, b in pairs:
            r = self.ask(JUDGE_PROMPT.format(a=a, b=b), max_tokens=3)
            out.append(1.0 if r.text.strip().upper().startswith("YES") else 0.0)
        return np.asarray(out, dtype=np.float32)


DEFAULT_NLI = "cross-encoder/nli-deberta-v3-small"


class NLIVerifier:
    """Bidirectional entailment: two requests are equivalent if each entails the other.
    score = min(P(entail | a->b), P(entail | b->a)). Trained on SNLI/MultiNLI (no QQP -> no label leakage)."""
    name = "nli"

    def __init__(self, model_name: str = DEFAULT_NLI):
        from sentence_transformers import CrossEncoder
        self.model_name = model_name
        self.model = CrossEncoder(model_name)
        labels = {v.lower(): int(k) for k, v in self.model.model.config.id2label.items()}
        self.ent = labels.get("entailment", 1)

    def _p_entail(self, pairs, batch_size):
        logits = np.asarray(self.model.predict(pairs, batch_size=batch_size, show_progress_bar=False,
                                               apply_softmax=False), dtype=np.float32)
        e = np.exp(logits - logits.max(1, keepdims=True))
        return (e / e.sum(1, keepdims=True))[:, self.ent]

    def score(self, pairs, batch_size: int = 64) -> np.ndarray:
        if not pairs:
            return np.zeros(0, dtype=np.float32)
        fwd = self._p_entail(pairs, batch_size)
        bwd = self._p_entail([(b, a) for a, b in pairs], batch_size)
        return np.minimum(fwd, bwd).astype(np.float32)


def make_verifier(name: str):
    return {"stsb": CrossEncoderVerifier, "nli": NLIVerifier, "llm": LLMJudgeVerifier}[name]()
