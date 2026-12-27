import hashlib

import numpy as np

from .config import Settings
from .llm import post
from .text import tokenize


class HashEmbedder:
    """Offline, deterministic baseline. It matches words, not meaning."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                index = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim
                out[row, index] += 1.0
        return _normalize(out)


class APIEmbedder:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.dim = settings.embed_dim

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for start in range(0, len(texts), 64):
            data = post(self.settings, "/embeddings",
                        {"model": self.settings.embed_model, "input": texts[start : start + 64]})
            vectors += [item["embedding"] for item in sorted(data["data"], key=lambda d: d["index"])]
        out = np.array(vectors, dtype=np.float32)
        if out.shape[1] != self.dim:
            raise ValueError(f"EMBED_DIM={self.dim} but the model returned {out.shape[1]}")
        return _normalize(out)


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


def get_embedder(settings: Settings):
    if settings.api_key and settings.embed_model:
        return APIEmbedder(settings)
    return HashEmbedder(settings.embed_dim)
