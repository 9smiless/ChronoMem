# -*- coding: utf-8 -*-
"""ChronoMem 全局配置（支持环境变量、PAI 本地模型与离线单测模式）。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class ChronoMemConfig:
    # 存储路径
    sqlite_path: str = "data/chronomem.db"
    milvus_uri: str = "data/chronomem_milvus.db"
    milvus_collection: str = "chronomem_memories"
    vector_backend: str = "milvus"  # "milvus" | "inmemory"

    # 主 LLM（提取 / 消解 / 回答）
    llm_model: str = "qwen3.5-9b-local"
    llm_base_url: str = "http://127.0.0.1:8001/v1"
    llm_api_key: str = "EMPTY"
    llm_temperature: float = 0.0
    llm_timeout_s: float = 60.0
    llm_max_retries: int = 2

    # 独立评测 Judge LLM（留空则复用主 LLM）
    judge_model: Optional[str] = None
    judge_base_url: Optional[str] = None
    judge_api_key: Optional[str] = None

    # Embedding 与 Reranker（默认复用 PAI 本地目录或 ModelScope/HF ID）
    embed_backend: str = "sentence_transformers"  # "sentence_transformers" | "openai" | "offline_hash"
    embed_model: str = "BAAI/bge-m3"
    embed_dim: int = 1024
    embed_device: str = "auto"

    rerank_enabled: bool = True
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_device: str = "auto"

    # 写入流水线开关（便于消融实验独立开关）
    enable_write_gate: bool = True
    enable_reconciliation: bool = True
    enable_temporal_normalization: bool = True
    reconcile_candidate_k: int = 6

    # 检索与重排权重
    dense_top_k: int = 15
    lexical_top_k: int = 15
    entity_hop_top_k: int = 10
    final_top_k: int = 6
    rrf_k: int = 60
    weight_relevance: float = 0.70
    weight_recency: float = 0.18
    weight_importance: float = 0.12
    recency_half_life_days: float = 45.0
    enable_entity_expansion: bool = True
    enable_temporal_routing: bool = True
    enable_abstention_gate: bool = True
    abstention_min_score: float = 0.12
    max_context_tokens: int = 1800

    # Agentic 模式最大工具步数
    agentic_max_steps: int = 5

    # 显式离线模拟开关（仅用于本地单测或无模型烟测，绝不在真实模式静默降级）
    offline_mock: bool = False

    # 额外自定义参数
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls, **overrides) -> "ChronoMemConfig":
        cfg = cls(
            sqlite_path=os.getenv("CHRONOMEM_SQLITE_PATH", "data/chronomem.db"),
            milvus_uri=os.getenv("CHRONOMEM_MILVUS_URI", "data/chronomem_milvus.db"),
            milvus_collection=os.getenv("CHRONOMEM_MILVUS_COLLECTION", "chronomem_memories"),
            vector_backend=os.getenv("CHRONOMEM_VECTOR_BACKEND", "milvus"),
            llm_model=os.getenv("CHRONOMEM_LLM_MODEL", os.getenv("QWEN_MODEL", "qwen3.5-9b-local")),
            llm_base_url=os.getenv(
                "CHRONOMEM_LLM_BASE_URL",
                os.getenv("VLLM_URL", os.getenv("QWEN_BASE_URL", "http://127.0.0.1:8001/v1")),
            ),
            llm_api_key=os.getenv("CHRONOMEM_LLM_API_KEY", os.getenv("QWEN_API_KEY", "EMPTY")),
            judge_model=os.getenv("CHRONOMEM_JUDGE_MODEL") or None,
            judge_base_url=os.getenv("CHRONOMEM_JUDGE_BASE_URL") or None,
            judge_api_key=os.getenv("CHRONOMEM_JUDGE_API_KEY") or None,
            embed_backend=os.getenv("CHRONOMEM_EMBED_BACKEND", "sentence_transformers"),
            embed_model=os.getenv("CHRONOMEM_EMBED_MODEL", "BAAI/bge-m3"),
            embed_dim=int(os.getenv("CHRONOMEM_EMBED_DIM", "1024")),
            embed_device=os.getenv("CHRONOMEM_EMBED_DEVICE", "auto"),
            rerank_enabled=_env_bool("CHRONOMEM_RERANK_ENABLED", True),
            rerank_model=os.getenv("CHRONOMEM_RERANK_MODEL", "BAAI/bge-reranker-v2-m3"),
            rerank_device=os.getenv("CHRONOMEM_RERANK_DEVICE", "auto"),
            offline_mock=_env_bool("CHRONOMEM_OFFLINE_MOCK", False),
        )
        for k, v in overrides.items():
            if hasattr(cfg, k) and v is not None:
                setattr(cfg, k, v)
        if cfg.offline_mock:
            cfg.vector_backend = "inmemory"
            cfg.embed_backend = "offline_hash"
            cfg.embed_dim = 256
            cfg.rerank_enabled = False
        return cfg

    def ensure_parent_dirs(self) -> None:
        if self.sqlite_path != ":memory:":
            Path(self.sqlite_path).parent.mkdir(parents=True, exist_ok=True)
        if self.vector_backend == "milvus" and not self.milvus_uri.startswith("http"):
            Path(self.milvus_uri).parent.mkdir(parents=True, exist_ok=True)
