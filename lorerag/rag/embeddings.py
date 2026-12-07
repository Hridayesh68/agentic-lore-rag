"""Vector embeddings for Qdrant Lore-RAG.

Uses local Ollama `/api/embed` (e.g. `nomic-embed-text`) when available, and
falls back automatically to a deterministic 384-dim local hash embedder so
Qdrant vector search works offline or without pulling an embedding model.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.error
import urllib.request
from typing import Protocol

from lorerag import llm

DEFAULT_EMBED_MODEL = "nomic-embed-text"
FALLBACK_DIM = 384


class Embedder(Protocol):
    dim: int

    def embed(self, text: str) -> list[float]: ...


class LocalHashEmbedder:
    """Fast, zero-dependency 384-dim L2-normalized token+trigram hash embedder."""

    def __init__(self, dim: int = FALLBACK_DIM) -> None:
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9']+", text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec

        # Unigrams (weight 2.0) + character 3-grams for partial/name matching (weight 0.5)
        for tok in tokens:
            h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)
            idx = h % self.dim
            sign = 1.0 if (h >> 8) & 1 else -1.0
            vec[idx] += 2.0 * sign

            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    tri = tok[i : i + 3]
                    th = int(hashlib.blake2b(tri.encode("utf-8"), digest_size=8).hexdigest(), 16)
                    vec[th % self.dim] += 0.5 * (1.0 if (th >> 8) & 1 else -1.0)

        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


class OllamaEmbedder:
    """Calls local Ollama `/api/embed` (with `/api/embeddings` fallback)."""

    def __init__(
        self,
        model: str = DEFAULT_EMBED_MODEL,
        base_url: str = llm.DEFAULT_URL,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._dim: int | None = None

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = len(self.embed("dimension probe"))
        return self._dim

    def embed(self, text: str) -> list[float]:
        payload = json.dumps({"model": self.model, "input": text}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                embs = data.get("embeddings") or []
                if embs and isinstance(embs[0], list):
                    self._dim = len(embs[0])
                    return embs[0]
        except urllib.error.URLError as exc:
            raise llm.OllamaError(f"Ollama embed failed: {exc}") from exc
        raise llm.OllamaError("Unexpected response from Ollama /api/embed")


def get_embedder(
    model: str = DEFAULT_EMBED_MODEL,
    base_url: str = llm.DEFAULT_URL,
    allow_fallback: bool = True,
) -> tuple[Embedder, str]:
    """Return (embedder_instance, backend_name)."""
    ollama_emb = OllamaEmbedder(model=model, base_url=base_url)
    try:
        _ = ollama_emb.dim
        return ollama_emb, f"ollama:{model}"
    except Exception:
        if not allow_fallback:
            raise
        return LocalHashEmbedder(), f"local-hash-{FALLBACK_DIM}d"
