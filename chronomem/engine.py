# -*- coding: utf-8 -*-
"""
ChronoMemEngine 统一门面：
  - 封装 SQLiteMemoryStore + VectorStore (Milvus Lite / InMemory) + Embedder + Reranker + WritePipeline + HybridRetriever
  - 提供同步读写接口 + 异步非阻塞后台写入队列（带按 user_id 隔离的 asyncio.Lock，避免并发覆盖竞态）
  - 提供标准 Pipeline QA 问答接口（附带证据溯源与拒答门控）
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Optional, Sequence

from chronomem.config import ChronoMemConfig
from chronomem.embeddings import BaseEmbedder, CrossEncoderReranker, build_embedder, build_reranker
from chronomem.llm_client import MockLLMClient, OpenAICompatibleLLMClient
from chronomem.retrieval import HybridMemoryRetriever
from chronomem.schemas import AnswerResult, MemoryRecord, MemoryStatus, SearchHit, Turn, WriteReport
from chronomem.storage import SQLiteMemoryStore
from chronomem.vector_store import BaseVectorStore, build_vector_store
from chronomem.write_pipeline import MemoryWritePipeline

ANSWER_SYSTEM_PROMPT = """你是一个具备精准长期记忆能力的专业 AI 助手。
请严格依据下方提供的「已检索记忆证据」回答用户问题，遵守以下铁律：
1. 每条证据都标明了日期和状态（[当前有效] 或 [历史记录]）：
   - 当用户询问“目前/现在”的状态时，只采信最新的 [当前有效] 记忆，严禁被已更新的 [历史记录] 误导；
   - 当用户询问“以前/之前/从哪改到哪/演变过程”时，结合 [历史记录] 与 [当前有效] 完整回答；
   - 当用户询问时间顺序或日期时，严格核对证据中的 YYYY-MM-DD 日期。
2. 严禁编造证据中未提及的细节！如果证据中没有提及相关信息或不足以确认，请直接明确回复：“根据现有长期记忆，未记录相关信息，无法确认。”
3. 回答简洁、准确、直接给出结论。"""


ANSWER_GROUNDED_JSON_SYSTEM_PROMPT = """你是一个具备精准长期记忆与证据核验能力的 AI 助手（MEM_GROUNDED_ANSWER_TASK）。
给定「用户问题」与「已检索记忆证据」，请严格分两步完成：
Step 1（证据充分性核验）：检查证据中是否**明确包含**问题所询问的具体属性/数值/实体/日期。
  - 注意陷阱：即使实体名称在证据中出现（例如提到了某同事或某组件），但证据并未提及问题具体询问的字段（如手机号、合同金额、节点数量、具体数值等），也必须判定 sufficient=false！
  - 若问题问“目前/现在”的状态，只采信 [当前有效] 记录；若问“以前/之前/从哪改到哪/先后顺序”，结合 [历史记录] 与 [当前有效] 核对日期后回答。
Step 2（受控作答）：
  - 若 sufficient=false，answer 必须为：“根据现有长期记忆，未记录相关信息，无法确认。” 且 evidence_ids 为 []。
  - 若 sufficient=true，在 evidence_ids 中列出支撑答案的记忆 ID，并给出简洁准确的 answer。

只返回合法 JSON：
{
  "sufficient": true,
  "evidence_ids": ["mem_xxx"],
  "answer": "基于证据的简洁准确回答"
}"""


class ChronoMemEngine:
    """ChronoMem 核心引擎门面。"""

    def __init__(
        self,
        config: Optional[ChronoMemConfig] = None,
        llm_client: Optional[Any] = None,
        embedder: Optional[BaseEmbedder] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        vector_store: Optional[BaseVectorStore] = None,
    ) -> None:
        self.config = config or ChronoMemConfig.from_env()
        self.config.ensure_parent_dirs()

        self.store = SQLiteMemoryStore(db_path=self.config.sqlite_path)
        self.embedder = embedder or build_embedder(
            backend=self.config.embed_backend,
            model=self.config.embed_model,
            dim=self.config.embed_dim,
            device=self.config.embed_device,
            base_url=self.config.llm_base_url,
            api_key=self.config.llm_api_key,
        )
        self.reranker = reranker if reranker is not None else build_reranker(
            enabled=self.config.rerank_enabled,
            model=self.config.rerank_model,
            device=self.config.rerank_device,
        )
        self.vector_store = vector_store or build_vector_store(
            backend=self.config.vector_backend,
            milvus_uri=self.config.milvus_uri,
            collection_name=self.config.milvus_collection,
            dim=self.embedder.dim,
        )
        if llm_client is not None:
            self.llm = llm_client
        elif self.config.offline_mock:
            self.llm = MockLLMClient()
        else:
            self.llm = OpenAICompatibleLLMClient(
                model=self.config.llm_model,
                base_url=self.config.llm_base_url,
                api_key=self.config.llm_api_key,
                temperature=self.config.llm_temperature,
                timeout_s=self.config.llm_timeout_s,
                max_retries=self.config.llm_max_retries,
            )

        self.writer = MemoryWritePipeline(
            config=self.config,
            store=self.store,
            vector_store=self.vector_store,
            embedder=self.embedder,
            llm_client=self.llm,
        )
        self.retriever = HybridMemoryRetriever(
            config=self.config,
            store=self.store,
            vector_store=self.vector_store,
            embedder=self.embedder,
            reranker=self.reranker,
        )
        self._user_async_locks: Dict[str, asyncio.Lock] = {}

    def close(self) -> None:
        self.store.close()

    def reset_user(self, user_id: str) -> None:
        self.store.clear_user(user_id)
        self.vector_store.delete_user(user_id)

    # ---- 同步读写核心 API ----

    def ingest_turns(self, user_id: str, turns: Sequence[Turn]) -> WriteReport:
        return self.writer.ingest_turns(user_id=user_id, turns=turns)

    async def ingest_turns_async(self, user_id: str, turns: Sequence[Turn]) -> WriteReport:
        """读写分离异步落库：按 user_id 加协程锁防止并发冲突消解竞态。"""
        lock = self._user_async_locks.setdefault(user_id, asyncio.Lock())
        async with lock:
            return await asyncio.to_thread(self.writer.ingest_turns, user_id, list(turns))

    def search(
        self,
        user_id: str,
        query: str,
        top_k: Optional[int] = None,
        reference_date: Optional[str] = None,
        include_superseded: Optional[bool] = None,
    ) -> tuple[List[SearchHit], Any]:
        return self.retriever.search(
            user_id=user_id,
            query=query,
            top_k=top_k,
            reference_date=reference_date,
            force_include_superseded=include_superseded,
        )

    def answer_pipeline(
        self,
        user_id: str,
        question: str,
        reference_date: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> AnswerResult:
        """标准 Pipeline Memory（Mem0 风格增强版）检索与证据回答。"""
        t0 = time.perf_counter()
        hits, intent = self.search(
            user_id=user_id,
            query=question,
            top_k=top_k,
            reference_date=reference_date,
        )
        ret_ms = (time.perf_counter() - t0) * 1000.0

        if self.retriever.should_abstain(question, hits):
            return AnswerResult(
                answer="根据现有长期记忆，未记录相关信息，无法确认。",
                abstained=True,
                mode="pipeline",
                retrieved_hits=hits,
                retrieval_latency_ms=ret_ms,
                total_latency_ms=(time.perf_counter() - t0) * 1000.0,
                intent=intent,
            )

        context = self.retriever.pack_context(hits)
        date_hint = f"当前参考日期: {reference_date}\n" if reference_date else ""
        user_prompt = (
            f"{date_hint}用户问题: {question}\n\n"
            f"已检索记忆证据:\n{context}\n\n"
            "请严格依据上述记忆证据核验并作答；若证据未提及所问的具体属性或不足以确认，请判定 sufficient=false 并拒答。"
        )
        abstain_text = "根据现有长期记忆，未记录相关信息，无法确认。"
        abstain_markers = ("未记录", "没有记录", "未提及", "没有提及", "无法确认", "无相关信息")

        if self.config.enable_abstention_gate:
            try:
                payload, resp = self.llm.chat_json(
                    messages=[
                        {"role": "system", "content": ANSWER_GROUNDED_JSON_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    max_tokens=512,
                )
                sufficient = bool((payload or {}).get("sufficient", False))
                ev_ids = (payload or {}).get("evidence_ids") or []
                ans = str((payload or {}).get("answer", "")).strip()
                if (not sufficient) or (not ev_ids) or (not ans):
                    ans = abstain_text
                    abstained = True
                else:
                    abstained = any(m in ans for m in abstain_markers)
            except Exception:
                resp = self.llm.chat(
                    messages=[
                        {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    max_tokens=512,
                )
                ans = resp.content.strip()
                abstained = any(m in ans for m in abstain_markers)
        else:
            resp = self.llm.chat(
                messages=[
                    {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=512,
            )
            ans = resp.content.strip()
            abstained = any(m in ans for m in abstain_markers)

        return AnswerResult(
            answer=ans,
            abstained=abstained,
            mode="pipeline",
            retrieved_hits=hits,
            retrieval_latency_ms=ret_ms,
            total_latency_ms=(time.perf_counter() - t0) * 1000.0,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            intent=intent,
        )

    def add_manual_memory(
        self,
        user_id: str,
        content: str,
        entities: Optional[Sequence[str]] = None,
        topic_key: str = "",
        event_time: Optional[str] = None,
        tier: str = "semantic",
    ) -> MemoryRecord:
        from chronomem.schemas import MemoryTier

        t = MemoryTier(tier) if tier in {x.value for x in MemoryTier} else MemoryTier.SEMANTIC
        rec = self.store.insert_memory(
            user_id=user_id,
            content=content,
            tier=t,
            entities=entities or [],
            topic_key=topic_key,
            event_time=event_time,
            action_reason="manual_or_tool_add",
        )
        self.writer._upsert_vector(rec)
        return rec

    def forget_memory(self, memory_id: str, reason: str = "user_forget") -> Optional[MemoryRecord]:
        rec = self.store.delete_memory(memory_id, reason=reason)
        if rec:
            self.vector_store.update_status(rec.id, MemoryStatus.DELETED.value)
        return rec

    def get_timeline(self, user_id: str, topic_key: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        return self.store.get_timeline(user_id=user_id, topic_key=topic_key, limit=limit)

    def get_events(self, user_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        return self.store.get_events(user_id=user_id, limit=limit)

    def get_stats(self, user_id: str) -> Dict[str, Any]:
        return self.store.get_stats(user_id=user_id)
