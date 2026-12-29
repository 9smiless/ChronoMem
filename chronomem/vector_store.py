# -*- coding: utf-8 -*-
"""
向量存储后端：
  - MilvusVectorStore：真实 PyMilvus（支持 Milvus Lite 本地文件库 & Milvus Standalone），支持标量 Metadata Filter
  - InMemoryVectorStore：仅用于显式 --offline-mock 或 inmemory 模式的内存余弦检索（绝不在 milvus 模式下静默降级）
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


class BaseVectorStore:
    def upsert(
        self,
        memory_id: str,
        user_id: str,
        status: str,
        tier: str,
        vector: Sequence[float],
    ) -> None:
        raise NotImplementedError

    def update_status(self, memory_id: str, status: str) -> None:
        raise NotImplementedError

    def delete_user(self, user_id: str) -> None:
        raise NotImplementedError

    def search(
        self,
        user_id: str,
        query_vector: Sequence[float],
        top_k: int = 15,
        include_superseded: bool = False,
    ) -> List[Tuple[str, float]]:
        raise NotImplementedError


class InMemoryVectorStore(BaseVectorStore):
    """线程安全的内存余弦相似度向量存储，支持按 user_id 与 status 精确过滤。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._items: Dict[str, Dict[str, object]] = {}

    def upsert(
        self,
        memory_id: str,
        user_id: str,
        status: str,
        tier: str,
        vector: Sequence[float],
    ) -> None:
        vec = np.asarray(vector, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec = vec / norm
        with self._lock:
            self._items[memory_id] = {
                "user_id": user_id,
                "status": status,
                "tier": tier,
                "vector": vec,
            }

    def update_status(self, memory_id: str, status: str) -> None:
        with self._lock:
            if memory_id in self._items:
                self._items[memory_id]["status"] = status

    def delete_user(self, user_id: str) -> None:
        with self._lock:
            to_del = [k for k, v in self._items.items() if v["user_id"] == user_id]
            for k in to_del:
                del self._items[k]

    def search(
        self,
        user_id: str,
        query_vector: Sequence[float],
        top_k: int = 15,
        include_superseded: bool = False,
    ) -> List[Tuple[str, float]]:
        q = np.asarray(query_vector, dtype=np.float32)
        qn = float(np.linalg.norm(q))
        if qn > 1e-8:
            q = q / qn
        allowed = {"active", "superseded"} if include_superseded else {"active"}
        scored: List[Tuple[str, float]] = []
        with self._lock:
            for mid, item in self._items.items():
                if item["user_id"] != user_id or item["status"] not in allowed:
                    continue
                sim = float(np.dot(q, item["vector"]))  # type: ignore[arg-type]
                if sim > 0.0:
                    scored.append((mid, sim))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


class MilvusVectorStore(BaseVectorStore):
    """生产级 PyMilvus 向量库（默认 Milvus Lite 本地文件，无缝切换集群 URI）。"""

    def __init__(self, uri: str, collection_name: str, dim: int) -> None:
        try:
            from pymilvus import DataType, MilvusClient
        except ImportError as exc:
            raise RuntimeError(
                "已指定 vector_backend='milvus'，但当前环境未安装 pymilvus。"
                "请安装 `pip install \"pymilvus[milvus_lite]\"`，或显式开启 `--offline-mock`。"
            ) from exc

        if not uri.startswith("http"):
            Path(uri).parent.mkdir(parents=True, exist_ok=True)
        self.uri = uri
        self.collection_name = collection_name
        self.dim = dim
        self._lock = threading.RLock()
        self._client = MilvusClient(uri=uri)
        self._ensure_collection(DataType)

    def _ensure_collection(self, DataType) -> None:
        with self._lock:
            if self._client.has_collection(self.collection_name):
                return
            schema = self._client.create_schema(auto_id=False, enable_dynamic_field=False)
            schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
            schema.add_field("user_id", DataType.VARCHAR, max_length=128)
            schema.add_field("status", DataType.VARCHAR, max_length=32)
            schema.add_field("tier", DataType.VARCHAR, max_length=32)
            schema.add_field("vector", DataType.FLOAT_VECTOR, dim=self.dim)

            index_params = self._client.prepare_index_params()
            index_params.add_index(field_name="vector", index_type="AUTOINDEX", metric_type="COSINE")
            self._client.create_collection(
                collection_name=self.collection_name,
                schema=schema,
                index_params=index_params,
            )

    def upsert(
        self,
        memory_id: str,
        user_id: str,
        status: str,
        tier: str,
        vector: Sequence[float],
    ) -> None:
        row = {
            "id": memory_id,
            "user_id": user_id,
            "status": status,
            "tier": tier,
            "vector": [float(x) for x in vector],
        }
        with self._lock:
            self._client.upsert(collection_name=self.collection_name, data=[row])

    def update_status(self, memory_id: str, status: str) -> None:
        with self._lock:
            rows = self._client.get(collection_name=self.collection_name, ids=[memory_id])
            if not rows:
                return
            row = dict(rows[0])
            row["status"] = status
            self._client.upsert(collection_name=self.collection_name, data=[row])

    def delete_user(self, user_id: str) -> None:
        with self._lock:
            safe_uid = user_id.replace('"', '\\"')
            self._client.delete(collection_name=self.collection_name, filter=f'user_id == "{safe_uid}"')

    def search(
        self,
        user_id: str,
        query_vector: Sequence[float],
        top_k: int = 15,
        include_superseded: bool = False,
    ) -> List[Tuple[str, float]]:
        safe_uid = user_id.replace('"', '\\"')
        if include_superseded:
            expr = f'user_id == "{safe_uid}" and (status == "active" or status == "superseded")'
        else:
            expr = f'user_id == "{safe_uid}" and status == "active"'
        with self._lock:
            res = self._client.search(
                collection_name=self.collection_name,
                data=[[float(x) for x in query_vector]],
                filter=expr,
                limit=top_k,
                output_fields=["status", "tier"],
            )
        hits: List[Tuple[str, float]] = []
        if res and res[0]:
            for item in res[0]:
                mid = str(item.get("id", ""))
                score = float(item.get("distance", 0.0))
                if mid:
                    hits.append((mid, score))
        return hits


def build_vector_store(backend: str, milvus_uri: str, collection_name: str, dim: int) -> BaseVectorStore:
    b = (backend or "").strip().lower()
    if b == "inmemory":
        return InMemoryVectorStore()
    if b == "milvus":
        return MilvusVectorStore(uri=milvus_uri, collection_name=collection_name, dim=dim)
    raise ValueError(f"不支持的 vector_backend: {backend}")
