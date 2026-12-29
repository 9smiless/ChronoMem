# -*- coding: utf-8 -*-
"""
ChronoMem 标准 MCP Server（FastMCP）：
  将 Agent 长期记忆引擎暴露为可跨项目复用的标准 MCP 工具集，
  可直接挂载至 Tester_Agent_v2（持久化仓库编码规范与 HITL 误报偏好）或任意 MCP 客户端。

运行方式：
    pip install mcp
    python mcp_server.py
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from chronomem.config import ChronoMemConfig
from chronomem.engine import ChronoMemEngine
from chronomem.schemas import Turn


def create_mcp_server(config: Optional[ChronoMemConfig] = None):
    from mcp.server.fastmcp import FastMCP

    engine = ChronoMemEngine(config or ChronoMemConfig.from_env())
    mcp = FastMCP("chronomem-long-term-memory")

    @mcp.tool()
    def memory_search(
        user_id: str,
        query: str,
        top_k: int = 6,
        reference_date: str = "",
        include_superseded: bool = False,
    ) -> Dict[str, Any]:
        """三路混合检索用户长期记忆（Milvus 向量 + SQLite BM25 + 实体 1-hop + 重排衰减）。"""
        hits, intent = engine.search(
            user_id=user_id,
            query=query,
            top_k=top_k,
            reference_date=reference_date or None,
            force_include_superseded=include_superseded if include_superseded else None,
        )
        return {
            "intent": intent.model_dump(),
            "abstain_suggested": engine.retriever.should_abstain(query, hits),
            "hits": [
                {
                    "id": h.record.id,
                    "content": h.record.content,
                    "status": h.record.status.value,
                    "tier": h.record.tier.value,
                    "event_time": h.record.event_time,
                    "score": h.score,
                    "channels": h.channels,
                }
                for h in hits
            ],
        }

    @mcp.tool()
    def memory_ingest_turn(
        user_id: str,
        user_message: str,
        timestamp: str,
        session_id: str = "mcp_session",
        assistant_message: str = "",
    ) -> Dict[str, Any]:
        """写入一轮对话，自动执行写门控、时间归一化与 ADD/UPDATE/SUPERSEDE/NOOP 冲突消解。"""
        turns = [Turn(role="user", content=user_message, timestamp=timestamp, session_id=session_id)]
        if assistant_message:
            turns.append(Turn(role="assistant", content=assistant_message, timestamp=timestamp, session_id=session_id))
        return engine.ingest_turns(user_id=user_id, turns=turns).model_dump()

    @mcp.tool()
    def memory_timeline(user_id: str, topic_key: str = "", limit: int = 30) -> List[Dict[str, Any]]:
        """查看用户的记忆演化时间线（含 active 与被覆盖的 superseded 历史版本链）。"""
        return engine.get_timeline(user_id=user_id, topic_key=topic_key or None, limit=limit)

    @mcp.tool()
    def memory_forget(memory_id: str, reason: str = "mcp_forget") -> Dict[str, Any]:
        """软删除指定 memory_id，并同步更新向量库状态。"""
        rec = engine.forget_memory(memory_id, reason=reason)
        return {"deleted": rec is not None, "memory_id": memory_id}

    @mcp.tool()
    def memory_stats(user_id: str) -> Dict[str, Any]:
        """返回指定用户的长期记忆分层统计、实体数与版本覆盖概览。"""
        return engine.get_stats(user_id)

    @mcp.tool()
    def record_review_preference(
        repo_id: str,
        rule_description: str,
        event_date: str = "2026-12-29",
    ) -> Dict[str, Any]:
        """面向 Tester_Agent_v2 联动：沉淀仓库级代码规范或 HITL 人工误报排除偏好（Procedural Memory）。"""
        rec = engine.add_manual_memory(
            user_id=f"repo:{repo_id}",
            content=rule_description,
            entities=[repo_id],
            topic_key="code_review_rule",
            event_time=event_date,
            tier="procedural",
        )
        return rec.model_dump()

    return mcp


if __name__ == "__main__":
    create_mcp_server().run()
