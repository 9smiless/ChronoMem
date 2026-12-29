# -*- coding: utf-8 -*-
"""
5 组严格对照评测基线（同 LLM、同 Embedder、同 Judge、同数据集）：
  - B0_full_context       : 全量历史会话直接拼入 Prompt（参考上限 + Token 成本基线）
  - B1_naive_rag          : 按轮次切块 + 纯向量 Top-K 检索（无原子抽取/无冲突消解/无时间路由）
  - B2_atomic_no_reconcile: 原子抽取 + 混合检索，但关闭冲突消解、时间路由、实体扩展与拒答门控
  - B3_chronomem_pipeline : 完整 ChronoMem Pipeline（Mem0 增强范式）
  - B4_chronomem_agentic  : 完整 ChronoMem Agentic（Letta / MemGPT Tool-Calling 范式）
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from chronomem.config import ChronoMemConfig
from chronomem.embeddings import BaseEmbedder, CrossEncoderReranker
from chronomem.engine import ANSWER_SYSTEM_PROMPT, ChronoMemEngine
from chronomem.langgraph_agent import AgenticMemoryAgent, PipelineMemoryAgent
from chronomem.schemas import AnswerResult, MemoryRecord, MemoryStatus, SearchHit, Turn
from chronomem.vector_store import InMemoryVectorStore


@dataclass
class WriteMetricsSummary:
    turns_total: int = 0
    skipped_by_gate: int = 0
    extracted_facts: int = 0
    added: int = 0
    updated: int = 0
    superseded: int = 0
    deleted: int = 0
    noop: int = 0
    write_prompt_tokens: int = 0
    write_completion_tokens: int = 0
    write_latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        dedup_ratio = (
            round((self.skipped_by_gate + self.noop + self.updated) / max(self.turns_total, 1), 4)
            if self.turns_total
            else 0.0
        )
        return {
            "turns_total": self.turns_total,
            "skipped_by_gate": self.skipped_by_gate,
            "extracted_facts": self.extracted_facts,
            "added": self.added,
            "updated": self.updated,
            "superseded": self.superseded,
            "deleted": self.deleted,
            "noop": self.noop,
            "write_dedup_ratio": dedup_ratio,
            "write_prompt_tokens": self.write_prompt_tokens,
            "write_completion_tokens": self.write_completion_tokens,
            "write_latency_ms": round(self.write_latency_ms, 1),
        }


class BaseMemoryBaseline:
    name: str

    def ingest_user(self, user_obj: Dict[str, Any]) -> WriteMetricsSummary:
        raise NotImplementedError

    def answer(self, user_id: str, question: str, reference_date: Optional[str]) -> AnswerResult:
        raise NotImplementedError

    def close(self) -> None:
        pass


class FullContextBaseline(BaseMemoryBaseline):
    """B0: 把全部历史多轮对话按时间拼进 Prompt。"""

    name = "B0_full_context"

    def __init__(self, llm_client: Any) -> None:
        self.llm = llm_client
        self._transcripts: Dict[str, str] = {}

    def ingest_user(self, user_obj: Dict[str, Any]) -> WriteMetricsSummary:
        uid = user_obj["user_id"]
        lines: List[str] = []
        turns_cnt = 0
        for sess in user_obj.get("sessions", []):
            dt = sess.get("date", "")
            lines.append(f"=== 会话 {sess.get('session_id', '')} ({dt}) ===")
            for t in sess.get("turns", []):
                lines.append(f"{t['role']}: {t['content']}")
                turns_cnt += 1
        self._transcripts[uid] = "\n".join(lines)
        return WriteMetricsSummary(turns_total=turns_cnt)

    def answer(self, user_id: str, question: str, reference_date: Optional[str]) -> AnswerResult:
        t0 = time.perf_counter()
        transcript = self._transcripts.get(user_id, "")
        prompt = (
            f"当前参考日期: {reference_date or ''}\n"
            f"用户问题: {question}\n\n"
            f"已检索记忆证据:\n{transcript}\n\n"
            "请严格依据上述历史对话记录回答；若未提及请明确回复未记录。"
        )
        resp = self.llm.chat(
            messages=[
                {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_tokens=512,
        )
        abstain_markers = ("未记录", "没有记录", "未提及", "没有提及", "无法确认", "无相关信息", "not mentioned", "no record")
        return AnswerResult(
            answer=resp.content.strip(),
            abstained=any(m in resp.content.lower() for m in abstain_markers),
            mode=self.name,
            retrieval_latency_ms=0.0,
            total_latency_ms=(time.perf_counter() - t0) * 1000.0,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
        )


class NaiveVectorRAGBaseline(BaseMemoryBaseline):
    """B1: 按会话轮次直接切块存向量，无抽取、无冲突消解、无时间路由、无拒答门控。"""

    name = "B1_naive_rag"

    def __init__(self, llm_client: Any, embedder: BaseEmbedder, top_k: int = 6) -> None:
        self.llm = llm_client
        self.embedder = embedder
        self.top_k = top_k
        self._vstore = InMemoryVectorStore()
        self._chunks: Dict[str, Dict[str, Any]] = {}

    def ingest_user(self, user_obj: Dict[str, Any]) -> WriteMetricsSummary:
        t0 = time.perf_counter()
        uid = user_obj["user_id"]
        self._vstore.delete_user(uid)
        turns_cnt = 0
        added = 0
        for sess in user_obj.get("sessions", []):
            dt = sess.get("date", "")
            sid = sess.get("session_id", "")
            for idx, t in enumerate(sess.get("turns", [])):
                turns_cnt += 1
                if t["role"] != "user":
                    continue
                cid = f"{uid}_{sid}_{idx}"
                text = f"[{dt}] {t['content']}"
                vec = self.embedder.encode_one(text)
                self._vstore.upsert(cid, uid, "active", "episodic", vec)
                self._chunks[cid] = {"id": cid, "user_id": uid, "date": dt, "text": text}
                added += 1
        return WriteMetricsSummary(
            turns_total=turns_cnt,
            added=added,
            write_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def answer(self, user_id: str, question: str, reference_date: Optional[str]) -> AnswerResult:
        t0 = time.perf_counter()
        q_vec = self.embedder.encode_one(question)
        raw_hits = self._vstore.search(user_id=user_id, query_vector=q_vec, top_k=self.top_k, include_superseded=True)
        ret_ms = (time.perf_counter() - t0) * 1000.0

        hits: List[SearchHit] = []
        lines: List[str] = []
        for cid, sc in raw_hits:
            ch = self._chunks.get(cid)
            if not ch:
                continue
            lines.append(f"- {ch['text']}")
            hits.append(
                SearchHit(
                    record=MemoryRecord(
                        id=cid,
                        user_id=user_id,
                        content=ch["text"],
                        status=MemoryStatus.ACTIVE,
                        event_time=ch["date"],
                        valid_from=ch["date"],
                    ),
                    score=round(sc, 4),
                    relevance_score=round(sc, 4),
                    channels=["dense_naive"],
                )
            )

        ctx = "\n".join(lines) if lines else "（无相关记忆）"
        prompt = (
            f"用户问题: {question}\n\n"
            f"已检索记忆证据:\n{ctx}\n\n"
            "请严格依据上述证据回答用户问题。"
        )
        resp = self.llm.chat(
            messages=[
                {"role": "system", "content": "你是一个问答助手，请基于给定历史片段回答用户问题。"},
                {"role": "user", "content": prompt},
            ],
            max_tokens=512,
        )
        abstain_markers = ("未记录", "没有记录", "未提及", "没有提及", "无法确认", "无相关信息", "not mentioned", "no record")
        return AnswerResult(
            answer=resp.content.strip(),
            abstained=any(m in resp.content.lower() for m in abstain_markers),
            mode=self.name,
            retrieved_hits=hits,
            retrieval_latency_ms=ret_ms,
            total_latency_ms=(time.perf_counter() - t0) * 1000.0,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
        )


class ChronoMemEngineBaseline(BaseMemoryBaseline):
    """封装 B2 (无冲突消解/无时间路由消融)、B3 (Pipeline 完整版)、B4 (Agentic Tool-Calling 完整版)。"""

    def __init__(
        self,
        name: str,
        config: ChronoMemConfig,
        llm_client: Any,
        embedder: BaseEmbedder,
        reranker: Optional[CrossEncoderReranker],
        agent_mode: str = "pipeline",  # "pipeline" | "agentic"
        shared_engine: Optional[ChronoMemEngine] = None,
    ) -> None:
        self.name = name
        self.agent_mode = agent_mode
        self._owns_engine = shared_engine is None
        self.engine = shared_engine or ChronoMemEngine(
            config=config,
            llm_client=llm_client,
            embedder=embedder,
            reranker=reranker,
        )
        self.pipeline_agent = PipelineMemoryAgent(self.engine)
        self.agentic_agent = AgenticMemoryAgent(self.engine)

    def ingest_user(self, user_obj: Dict[str, Any]) -> WriteMetricsSummary:
        uid = user_obj["user_id"]
        self.engine.reset_user(uid)
        summary = WriteMetricsSummary()
        for sess in user_obj.get("sessions", []):
            dt = sess.get("date", "2026-10-01")
            sid = sess.get("session_id", "s0")
            turns = [
                Turn(role=t["role"], content=t["content"], timestamp=dt, session_id=sid)
                for t in sess.get("turns", [])
            ]
            rep = self.engine.ingest_turns(user_id=uid, turns=turns)
            summary.turns_total += rep.turns_processed
            summary.skipped_by_gate += rep.skipped_by_gate
            summary.extracted_facts += rep.extracted_facts
            summary.added += rep.added
            summary.updated += rep.updated
            summary.superseded += rep.superseded
            summary.deleted += rep.deleted
            summary.noop += rep.noop
            summary.write_prompt_tokens += rep.prompt_tokens
            summary.write_completion_tokens += rep.completion_tokens
            summary.write_latency_ms += rep.latency_ms
        return summary

    def answer(self, user_id: str, question: str, reference_date: Optional[str]) -> AnswerResult:
        if self.agent_mode == "agentic":
            res = self.agentic_agent.ask(user_id=user_id, question=question, reference_date=reference_date)
        else:
            res = self.pipeline_agent.ask(user_id=user_id, question=question, reference_date=reference_date)
        res.mode = self.name
        return res

    def close(self) -> None:
        if self._owns_engine:
            self.engine.close()
