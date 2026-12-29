# -*- coding: utf-8 -*-
"""ChronoMem 核心数据契约（Pydantic v2）。"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class MemoryTier(str, Enum):
    EPISODIC = "episodic"       # 情景记忆（带时间戳的事件/会话摘要）
    SEMANTIC = "semantic"       # 语义记忆（原子事实、属性、关系、状态）
    PROCEDURAL = "procedural"   # 程序性记忆（长期偏好、规则、代码/沟通约束）


class MemoryStatus(str, Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    DELETED = "deleted"


class MemoryAction(str, Enum):
    ADD = "ADD"
    UPDATE = "UPDATE"
    SUPERSEDE = "SUPERSEDE"
    DELETE = "DELETE"
    NOOP = "NOOP"


class Turn(BaseModel):
    """单轮对话输入。"""

    role: str = Field(..., description="user 或 assistant")
    content: str = Field(..., description="对话文本")
    timestamp: str = Field(..., description="ISO 日期或时间戳，如 2026-10-05 或 2026-10-05T10:30:00")
    session_id: str = Field(default="s1", description="所属会话 ID")
    turn_id: Optional[str] = Field(default=None, description="轮次唯一 ID")


class ExtractedFact(BaseModel):
    """从对话中抽出的单条归一化原子事实。"""

    content: str = Field(..., description="自包含原子事实，已消除指代与相对时间")
    tier: MemoryTier = Field(default=MemoryTier.SEMANTIC)
    entities: List[str] = Field(default_factory=list, description="归一化实体列表")
    topic_key: str = Field(default="", description="细粒度属性/槽位键，如 location / framework / db")
    event_time: Optional[str] = Field(default=None, description="事件真实发生日期 YYYY-MM-DD")
    importance: float = Field(default=0.6, ge=0.0, le=1.0)
    is_negation_or_delete: bool = Field(default=False, description="是否明确表示取消/不再/遗忘")


class ReconciliationDecision(BaseModel):
    """写入前冲突消解状态机决策。"""

    action: MemoryAction
    target_memory_id: Optional[str] = None
    merged_content: Optional[str] = None
    reason: str = ""
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class MemoryRecord(BaseModel):
    """持久化记忆记录（带版本链与双时间轴）。"""

    id: str
    user_id: str
    content: str
    tier: MemoryTier = MemoryTier.SEMANTIC
    status: MemoryStatus = MemoryStatus.ACTIVE
    entities: List[str] = Field(default_factory=list)
    topic_key: str = ""
    event_time: Optional[str] = None       # 事件发生时间 YYYY-MM-DD
    valid_from: str                        # 记录生效时间 ISO
    valid_to: Optional[str] = None         # 被覆盖/删除时间 ISO
    superseded_by: Optional[str] = None    # 版本链指针 -> 新记录 ID
    importance: float = 0.6
    access_count: int = 0
    last_accessed_at: Optional[str] = None
    source_session_id: str = ""
    source_turn_id: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)


class QueryIntent(BaseModel):
    """无标签泄露的检索意图与时间约束分析结果。"""

    rewritten_query: str
    include_superseded: bool = False
    prefer_historical: bool = False
    prefer_procedural: bool = False
    time_start: Optional[str] = None
    time_end: Optional[str] = None
    extracted_entities: List[str] = Field(default_factory=list)
    is_temporal_order_query: bool = False


class SearchHit(BaseModel):
    """带来源通道与多维度分数的检索命中项。"""

    record: MemoryRecord
    score: float
    relevance_score: float = 0.0
    recency_score: float = 0.0
    importance_score: float = 0.0
    channels: List[str] = Field(default_factory=list)  # dense / lexical / entity_1hop / procedural


class WriteReport(BaseModel):
    """单次会话/轮次写入汇总统计。"""

    user_id: str
    session_id: str
    turns_processed: int = 0
    skipped_by_gate: int = 0
    extracted_facts: int = 0
    added: int = 0
    updated: int = 0
    superseded: int = 0
    deleted: int = 0
    noop: int = 0
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    decisions: List[Dict[str, Any]] = Field(default_factory=list)


class AnswerResult(BaseModel):
    """问答或 Agent 响应结果（含证据溯源与观测指标）。"""

    answer: str
    abstained: bool = False
    mode: str = "pipeline"
    retrieved_hits: List[SearchHit] = Field(default_factory=list)
    tool_calls: List[Dict[str, Any]] = Field(default_factory=list)
    retrieval_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    intent: Optional[QueryIntent] = None
