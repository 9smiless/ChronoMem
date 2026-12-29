# -*- coding: utf-8 -*-
"""
Embedding 与 Reranker 适配层：
  - SentenceTransformerEmbedder：生产/PAI 推荐（直连本地 BAAI/bge-m3）
  - OpenAIEmbedder：兼容 DashScope / OpenAI Embedding API
  - OfflineHashEmbedder：仅在显式 offline_mock 模式下使用的确定性 CJK+英文哈希向量（严禁静默降级）
  - CrossEncoderReranker：直连本地 BAAI/bge-reranker-v2-m3
"""

from __future__ import annotations

import hashlib
from typing import List, Optional, Sequence

import numpy as np

from chronomem.storage import tokenize_mixed


class BaseEmbedder:
    dim: int

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError

    def encode_one(self, text: str) -> List[float]:
        arr = self.encode([text])
        return arr[0].astype(float).tolist()


class OfflineHashEmbedder(BaseEmbedder):
    """确定性词袋/字符哈希向量，供离线单测与无模型冒烟验证使用。"""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for idx, text in enumerate(texts):
            toks = tokenize_mixed(text)
            if not toks:
                continue
            for tok in toks:
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
                pos = h % self.dim
                sign = 1.0 if (h & 1) == 0 else -1.0
                mat[idx, pos] += sign
            norm = float(np.linalg.norm(mat[idx]))
            if norm > 1e-8:
                mat[idx] /= norm
        return mat


class SentenceTransformerEmbedder(BaseEmbedder):
    """本地 HuggingFace / ModelScope SentenceTransformer（如 BAAI/bge-m3）。"""

    def __init__(self, model_name_or_path: str, device: str = "auto") -> None:
        from sentence_transformers import SentenceTransformer

        kwargs = {}
        if device and device != "auto":
            kwargs["device"] = device
        self.model = SentenceTransformer(model_name_or_path, **kwargs)
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        emb = self.model.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(emb, dtype=np.float32)


class OpenAIEmbedder(BaseEmbedder):
    """OpenAI / DashScope 兼容 Embedding 接口。"""

    def __init__(self, model: str, base_url: str, api_key: str, dim: int = 1024) -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.dim = dim

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        resp = self.client.embeddings.create(model=self.model, input=list(texts))
        vecs = np.asarray([d.embedding for d in resp.data], dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        return vecs / norms


class CrossEncoderReranker:
    """本地 Cross-Encoder 重排器（默认 BAAI/bge-reranker-v2-m3）。"""

    def __init__(self, model_name_or_path: str, device: str = "auto") -> None:
        from sentence_transformers import CrossEncoder

        kwargs = {}
        if device and device != "auto":
            kwargs["device"] = device
        self.model = CrossEncoder(model_name_or_path, **kwargs)

    def score(self, query: str, passages: Sequence[str]) -> List[float]:
        if not passages:
            return []
        pairs = [(query, p) for p in passages]
        raw = self.model.predict(pairs, show_progress_bar=False)
        # Sigmoid 归一化到 (0, 1) 便于和 recency / importance 线性组合
        arr = np.asarray(raw, dtype=np.float64)
        probs = 1.0 / (1.0 + np.exp(-np.clip(arr, -20.0, 20.0)))
        return [float(x) for x in probs]


def build_embedder(backend: str, model: str, dim: int = 1024, device: str = "auto", base_url: str = "", api_key: str = "") -> BaseEmbedder:
    b = (backend or "").strip().lower()
    if b == "offline_hash":
        return OfflineHashEmbedder(dim=dim)
    if b == "sentence_transformers":
        return SentenceTransformerEmbedder(model_name_or_path=model, device=device)
    if b == "openai":
        return OpenAIEmbedder(model=model, base_url=base_url, api_key=api_key, dim=dim)
    raise ValueError(f"不支持的 embed_backend: {backend}")


def build_reranker(enabled: bool, model: str, device: str = "auto") -> Optional[CrossEncoderReranker]:
    if not enabled:
        return None
    return CrossEncoderReranker(model_name_or_path=model, device=device)
