"""Shared text normalization (used by the exact-match cache and data prep)."""
import re

_ws = re.compile(r"\s+")


def normalize(t: str) -> str:
    """lowercase, collapse whitespace, strip trailing punctuation. Used for exact-match identity only."""
    return _ws.sub(" ", str(t).lower()).strip().rstrip("?.!, ").strip()
