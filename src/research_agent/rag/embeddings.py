from __future__ import annotations

import hashlib
import math
import re
from typing import Sequence

import httpx


TOKEN_RE = re.compile(r"[0-9A-Za-z가-힣_]+")


class LocalHashEmbedder:
    """Zero-dependency bilingual (KR/EN) hashed word + char-trigram embedder.

    Avoids multi-GB local downloads while capturing Korean subwords, tickers, and financial account terms.
    Optionally delegates to Ollama embeddings if `ollama_embed_model` is explicitly configured.
    """

    def __init__(
        self,
        dim: int = 256,
        ollama_base_url: str = "",
        ollama_embed_model: str = "",
    ):
        self.dim = dim
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.ollama_embed_model = ollama_embed_model.strip()

    def _hash_embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = TOKEN_RE.findall(text.lower())
        features: list[str] = []
        for tok in tokens:
            features.append(f"w:{tok}")
            if len(tok) >= 2:
                for i in range(len(tok) - 1):
                    features.append(f"bg:{tok[i : i + 2]}")
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    features.append(f"tg:{tok[i : i + 3]}")

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            weight = 1.5 if feat.startswith("w:") else 0.7
            vec[idx] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [round(v / norm, 6) for v in vec]
        return vec

    def embed(self, text: str) -> list[float]:
        if self.ollama_base_url and self.ollama_embed_model:
            try:
                with httpx.Client(timeout=15.0) as client:
                    resp = client.post(
                        f"{self.ollama_base_url}/api/embeddings",
                        json={"model": self.ollama_embed_model, "prompt": text},
                    )
                    resp.raise_for_status()
                    emb = resp.json().get("embedding")
                    if emb:
                        return [float(x) for x in emb]
            except Exception:
                pass
        return self._hash_embed(text)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)
