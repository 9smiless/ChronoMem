# -*- coding: utf-8 -*-
"""
异步记忆写入与冲突消解流水线（Write Pipeline）：
  1. Write Gate：规则预过滤无长期价值寒暄，减少写放大与 Token 消耗
  2. 原子化抽取 + 相对时间绝对化归一化（如“昨天 / 上周三 / 三天前” -> 绝对 ISO 日期）
  3. 冲突消解状态机（ADD / UPDATE / SUPERSEDE / DELETE / NOOP）：
     - 基于实体 + 向量 + topic_key 召回已有 active 候选记忆
     - 对状态变更/矛盾事实执行软失效（SUPERSEDE），保留完整版本链
  4. 情景摘要归档（Episodic Summary）
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence

from chronomem.config import ChronoMemConfig
from chronomem.embeddings import BaseEmbedder
from chronomem.schemas import (
    ExtractedFact,
    MemoryAction,
    MemoryRecord,
    MemoryStatus,
    MemoryTier,
    ReconciliationDecision,
    Turn,
    WriteReport,
)
from chronomem.storage import SQLiteMemoryStore
from chronomem.vector_store import BaseVectorStore

_CHITCHAT_RE = re.compile(
    r"^\s*((你好|您好|哈喽|嗨|谢谢|多谢|感谢|好的|好哒|收到|明白|了解|知道了|ok|okay|thanks|thank you|hi|hello|bye|再见|辛苦了|不客气|太好了|没问题|哈哈+|嗯+|哦+)[!！。.,，~～\s]*)+$",
    flags=re.IGNORECASE,
)

_WEEKDAY_MAP = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}


def parse_iso_date(ts: str) -> Optional[datetime]:
    if not ts:
        return None
    m = re.search(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", ts)
    if not m:
        return None
    try:
        return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def resolve_relative_dates(text: str, anchor_date_str: str) -> tuple[str, Optional[str]]:
    """
    将文本中的中英文相对时间表达式（昨天、前天、明天、N天前/后、上周X）显式标注绝对日期 YYYY-MM-DD，
    同时返回最可能的主事件日期，避免后续时间推理歧义。
    """
    anchor = parse_iso_date(anchor_date_str)
    if not anchor:
        return text, None

    resolved_text = text
    detected_event_date: Optional[str] = None

    def _fmt(dt: datetime) -> str:
        return dt.strftime("%Y-%m-%d")

    # 1. 明确 N 天前 / N 天后 / N days ago
    def _repl_days_ago(m: re.Match) -> str:
        nonlocal detected_event_date
        n = int(m.group(1))
        d = _fmt(anchor - timedelta(days=n))
        detected_event_date = detected_event_date or d
        return f"{m.group(0)}({d})"

    def _repl_days_later(m: re.Match) -> str:
        nonlocal detected_event_date
        n = int(m.group(1))
        d = _fmt(anchor + timedelta(days=n))
        detected_event_date = detected_event_date or d
        return f"{m.group(0)}({d})"

    resolved_text = re.sub(r"(\d+)\s*天前", _repl_days_ago, resolved_text)
    resolved_text = re.sub(r"(\d+)\s*天后", _repl_days_later, resolved_text)
    resolved_text = re.sub(r"(\d+)\s*days?\s+ago", _repl_days_ago, resolved_text, flags=re.IGNORECASE)

    # 2. 中文数字天前（三天前/两天前）
    cn_num = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7}
    for ch, val in cn_num.items():
        if f"{ch}天前" in resolved_text:
            d = _fmt(anchor - timedelta(days=val))
            detected_event_date = detected_event_date or d
            resolved_text = resolved_text.replace(f"{ch}天前", f"{ch}天前({d})")
        if f"{ch}天后" in resolved_text:
            d = _fmt(anchor + timedelta(days=val))
            detected_event_date = detected_event_date or d
            resolved_text = resolved_text.replace(f"{ch}天后", f"{ch}天后({d})")

    # 3. 昨天 / 前天 / 今天 / 明天 / 后天 / yesterday / tomorrow
    simple_offsets = [
        ("前天", -2),
        ("昨天", -1),
        ("昨日", -1),
        ("明天", 1),
        ("明日", 1),
        ("后天", 2),
        ("yesterday", -1),
        ("tomorrow", 1),
    ]
    for word, off in simple_offsets:
        if re.search(rf"{re.escape(word)}(?!\(\d{{4}}-\d{{2}}-\d{{2}}\))", resolved_text, flags=re.IGNORECASE):
            d = _fmt(anchor + timedelta(days=off))
            detected_event_date = detected_event_date or d
            resolved_text = re.sub(
                rf"{re.escape(word)}(?!\(\d{{4}}-\d{{2}}-\d{{2}}\))",
                f"{word}({d})",
                resolved_text,
                flags=re.IGNORECASE,
            )

    # 4. 上周X / 下周X
    def _repl_week(m: re.Match) -> str:
        nonlocal detected_event_date
        direction = m.group(1)  # 上 / 下
        wd = _WEEKDAY_MAP[m.group(2)]
        monday_this_week = anchor - timedelta(days=anchor.weekday())
        delta_weeks = -1 if direction == "上" else 1
        target = monday_this_week + timedelta(weeks=delta_weeks, days=wd)
        d = _fmt(target)
        detected_event_date = detected_event_date or d
        return f"{m.group(0)}({d})"

    resolved_text = re.sub(r"([上下])周([一二三四五六日天])(?!\(\d{4}-\d{2}-\d{2}\))", _repl_week, resolved_text)

    # 5. 若文中本身出现显式绝对日期 YYYY-MM-DD，优先作为事件日期
    explicit = re.search(r"(\d{4}-\d{2}-\d{2})", resolved_text)
    if explicit and not detected_event_date:
        detected_event_date = explicit.group(1)

    return resolved_text, (detected_event_date or _fmt(anchor))


EXTRACTION_SYSTEM_PROMPT = """你是一个严谨的 Agent 长期记忆抽取器（MEM_EXTRACTION_TASK）。
给定一段发生于指定日期的多轮对话，请抽取值得跨会话长期保留的「原子事实」。

严格规则：
1. 只抽取用户明确提到的长期信息：个人/团队背景、项目与技术栈选择、架构变更、偏好与规范、时间计划/事件、人物分工、已完成或已取消事项。
2. 过滤无意义的寒暄、泛泛而谈或单纯提问。
3. 每条事实必须自包含（消除“它/那个/这里”等代词），并把所有相对时间（如“昨天/上周/三天前”）结合「会话日期」换算成明确 YYYY-MM-DD 日期写进事实中。
4. tier 分类：
   - procedural：用户的长期偏好、工作规范、输出要求、代码风格约束；
   - episodic：特定日期发生的一次性事件或故障复盘；
   - semantic：客观事实、技术选型、人员角色、地址/配置状态。
5. topic_key：用简短英文 snake_case 标识该事实的属性槽位（如 city / vector_db / llm_model / web_framework / alert_channel / code_style / oncall_schedule / project_lead），便于后续冲突检测。
6. 若用户明确表示“取消/停用/不再/改掉”，请在 content 中写清楚并视情况设置 is_negation_or_delete=true。

只返回合法 JSON，格式如下：
{
  "facts": [
    {
      "content": "自包含原子事实（含明确日期）",
      "tier": "semantic|procedural|episodic",
      "entities": ["实体1", "实体2"],
      "topic_key": "snake_case_slot",
      "event_time": "YYYY-MM-DD",
      "importance": 0.8,
      "is_negation_or_delete": false
    }
  ]
}"""


RECONCILE_SYSTEM_PROMPT = """你是 Agent 长期记忆冲突消解引擎（MEM_RECONCILE_TASK）。
对比「新抽取事实」与「已有活跃候选记忆列表」，输出唯一的更新决策，防止新旧状态混存导致幻觉。

可选 action：
- ADD：全新事实，与已有记忆无重复、无冲突。
- NOOP：已有记忆已完整表达同一事实，无需新增。
- UPDATE：新事实是对某条已有记忆的细节补充（不推翻旧事实），需在 merged_content 给出融合后的完整事实，并指定 target_memory_id。
- SUPERSEDE：新事实与某条已有记忆存在状态更新、切换或矛盾（例如搬家、更换框架/模型/数据库、负责人变更、上线日期调整），必须指定被覆盖的 target_memory_id，系统会软失效旧记录并保留历史版本链。
- DELETE：用户明确表示取消、废弃、停用某条已有记忆，指定 target_memory_id。

只返回合法 JSON：
{
  "action": "ADD|NOOP|UPDATE|SUPERSEDE|DELETE",
  "target_memory_id": "mem_xxx 或 null",
  "merged_content": "仅 UPDATE 时填写，否则 null",
  "reason": "简短中文原因",
  "confidence": 0.9
}"""


class MemoryWritePipeline:
    """实现 Write Gate -> 归一化抽取 -> 冲突消解 -> SQLite+Vector 双写。"""

    def __init__(
        self,
        config: ChronoMemConfig,
        store: SQLiteMemoryStore,
        vector_store: BaseVectorStore,
        embedder: BaseEmbedder,
        llm_client: Any,
    ) -> None:
        self.config = config
        self.store = store
        self.vector_store = vector_store
        self.embedder = embedder
        self.llm = llm_client

    def should_skip_turn(self, turn: Turn) -> bool:
        if not self.config.enable_write_gate:
            return False
        text = (turn.content or "").strip()
        if len(text) < 4:
            return True
        if _CHITCHAT_RE.match(text):
            return True
        # 纯问句且不包含自我陈述时，通常不含可落库事实
        if turn.role == "user" and text.endswith(("?", "？")) and len(text) < 28:
            if not any(k in text for k in ("我", "我们", "项目", "改成", "换成", "已经", "偏好", "用了")):
                return True
        return False

    def ingest_turns(self, user_id: str, turns: Sequence[Turn]) -> WriteReport:
        t0 = time.perf_counter()
        session_id = turns[0].session_id if turns else "s0"
        session_date = (turns[0].timestamp[:10] if turns and turns[0].timestamp else "2026-10-01")
        report = WriteReport(user_id=user_id, session_id=session_id, turns_processed=len(turns))

        kept_turns: List[Turn] = []
        for turn in turns:
            if turn.role == "user" and self.should_skip_turn(turn):
                report.skipped_by_gate += 1
                continue
            kept_turns.append(turn)

        if not any(t.role == "user" for t in kept_turns):
            report.latency_ms = (time.perf_counter() - t0) * 1000.0
            return report

        # 1. 相对时间预处理 + 组装抽取输入
        lines: List[str] = []
        inferred_dates: List[str] = []
        for turn in kept_turns:
            txt = turn.content
            if self.config.enable_temporal_normalization and turn.role == "user":
                txt, ev_date = resolve_relative_dates(txt, turn.timestamp or session_date)
                if ev_date:
                    inferred_dates.append(ev_date)
            lines.append(f"{turn.role}: {txt}")

        user_prompt = f"会话日期: {session_date}\n会话ID: {session_id}\n对话内容:\n" + "\n".join(lines)
        payload, resp = self.llm.chat_json(
            messages=[
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=1024,
        )
        report.prompt_tokens += resp.prompt_tokens
        report.completion_tokens += resp.completion_tokens

        raw_facts = payload.get("facts", []) if isinstance(payload, dict) else []
        facts: List[ExtractedFact] = []
        for item in raw_facts:
            if not isinstance(item, dict) or not str(item.get("content", "")).strip():
                continue
            content = str(item["content"]).strip()
            ev_time = item.get("event_time") or session_date
            if self.config.enable_temporal_normalization:
                content, norm_date = resolve_relative_dates(content, session_date)
                if not parse_iso_date(str(ev_time)):
                    ev_time = norm_date or session_date
            tier_str = str(item.get("tier", "semantic")).lower()
            tier = MemoryTier(tier_str) if tier_str in {t.value for t in MemoryTier} else MemoryTier.SEMANTIC
            facts.append(
                ExtractedFact(
                    content=content,
                    tier=tier,
                    entities=[str(e).strip() for e in (item.get("entities") or []) if str(e).strip()],
                    topic_key=str(item.get("topic_key") or "").strip().lower(),
                    event_time=str(ev_time)[:10] if ev_time else session_date,
                    importance=float(item.get("importance", 0.65) or 0.65),
                    is_negation_or_delete=bool(item.get("is_negation_or_delete", False)),
                )
            )

        report.extracted_facts = len(facts)
        valid_from = f"{session_date}T12:00:00Z" if len(session_date) == 10 else session_date

        # 2. 逐条事实执行冲突消解 + 双写（SQLite + Vector Store）
        for idx, fact in enumerate(facts):
            turn_id = f"{session_id}_f{idx}"
            decision, pt, ct = self._reconcile_fact(user_id, fact)
            report.prompt_tokens += pt
            report.completion_tokens += ct

            action = decision.action
            target_id = decision.target_memory_id
            if action == MemoryAction.NOOP:
                if target_id:
                    self.store.touch_memories([target_id])
                report.noop += 1
            elif action == MemoryAction.UPDATE and target_id:
                merged = decision.merged_content or fact.content
                updated = self.store.update_memory(
                    memory_id=target_id,
                    new_content=merged,
                    new_entities=fact.entities,
                    event_time=fact.event_time,
                    importance=fact.importance,
                    reason=decision.reason or "reconcile_update",
                )
                if updated:
                    self._upsert_vector(updated)
                    report.updated += 1
                else:
                    rec = self._add_new_memory(user_id, fact, valid_from, session_id, turn_id)
                    report.added += 1
                    target_id = rec.id
            elif action == MemoryAction.SUPERSEDE and target_id:
                old_rec, new_rec = self.store.supersede_memory(
                    old_memory_id=target_id,
                    new_content=fact.content,
                    tier=fact.tier,
                    entities=fact.entities,
                    topic_key=fact.topic_key,
                    event_time=fact.event_time,
                    valid_from=valid_from,
                    importance=max(fact.importance, 0.75),
                    source_session_id=session_id,
                    source_turn_id=turn_id,
                    reason=decision.reason or "reconcile_supersede",
                )
                if old_rec and new_rec:
                    self.vector_store.update_status(old_rec.id, MemoryStatus.SUPERSEDED.value)
                    self._upsert_vector(new_rec)
                    report.superseded += 1
                else:
                    rec = self._add_new_memory(user_id, fact, valid_from, session_id, turn_id)
                    report.added += 1
                    target_id = rec.id
            elif action == MemoryAction.DELETE and target_id:
                deleted = self.store.delete_memory(target_id, reason=decision.reason or "reconcile_delete")
                if deleted:
                    self.vector_store.update_status(deleted.id, MemoryStatus.DELETED.value)
                    report.deleted += 1
            else:
                rec = self._add_new_memory(user_id, fact, valid_from, session_id, turn_id)
                report.added += 1
                target_id = rec.id

            report.decisions.append(
                {
                    "fact": fact.content,
                    "topic_key": fact.topic_key,
                    "action": action.value,
                    "target_memory_id": target_id,
                    "reason": decision.reason,
                }
            )

        # 3. 写入会话级情景摘要（Episodic Summary）
        if facts:
            epi_text = f"[{session_date}] " + "；".join(f.content for f in facts[:5])
            self.store.save_episodic_summary(
                user_id=user_id,
                session_id=session_id,
                session_date=session_date,
                summary=epi_text,
                turn_count=len(kept_turns),
            )

        report.latency_ms = (time.perf_counter() - t0) * 1000.0
        return report

    def _find_reconcile_candidates(self, user_id: str, fact: ExtractedFact) -> List[MemoryRecord]:
        cand_map: Dict[str, MemoryRecord] = {}
        # 通道 A：同 topic_key 精确召回（最稳健的槽位冲突检测）
        if fact.topic_key:
            for rec in self.store.list_memories(
                user_id=user_id,
                statuses=[MemoryStatus.ACTIVE],
                topic_key=fact.topic_key,
                limit=self.config.reconcile_candidate_k,
            ):
                cand_map[rec.id] = rec
        # 通道 B：向量近邻召回
        q_vec = self.embedder.encode_one(fact.content)
        dense_hits = self.vector_store.search(
            user_id=user_id,
            query_vector=q_vec,
            top_k=self.config.reconcile_candidate_k,
            include_superseded=False,
        )
        if dense_hits:
            fetched = self.store.get_memories_by_ids([mid for mid, _ in dense_hits])
            for mid, _ in dense_hits:
                if mid in fetched and fetched[mid].status == MemoryStatus.ACTIVE:
                    cand_map[mid] = fetched[mid]
        # 通道 C：关键词 BM25 兜底
        for rec, _ in self.store.search_lexical_bm25(
            user_id=user_id,
            query=fact.content,
            top_k=4,
            include_superseded=False,
        ):
            cand_map[rec.id] = rec

        return list(cand_map.values())[: self.config.reconcile_candidate_k]

    def _reconcile_fact(self, user_id: str, fact: ExtractedFact) -> tuple[ReconciliationDecision, int, int]:
        if not self.config.enable_reconciliation:
            return ReconciliationDecision(action=MemoryAction.ADD, reason="reconciliation_disabled"), 0, 0

        candidates = self._find_reconcile_candidates(user_id, fact)
        if not candidates:
            return ReconciliationDecision(action=MemoryAction.ADD, reason="no_existing_candidates"), 0, 0

        # 精确去重短路，省一次 LLM 调用
        norm_new = re.sub(r"\s+", "", fact.content).lower()
        for c in candidates:
            if re.sub(r"\s+", "", c.content).lower() == norm_new:
                return (
                    ReconciliationDecision(
                        action=MemoryAction.NOOP,
                        target_memory_id=c.id,
                        reason="exact_duplicate_shortcut",
                        confidence=1.0,
                    ),
                    0,
                    0,
                )

        cand_payload = [
            {
                "id": c.id,
                "content": c.content,
                "topic_key": c.topic_key,
                "event_time": c.event_time,
                "tier": c.tier.value,
                "entities": c.entities,
            }
            for c in candidates
        ]
        user_prompt = (
            f"新事实JSON: {json.dumps(fact.model_dump(), ensure_ascii=False)}\n"
            f"已有候选记忆JSON: {json.dumps(cand_payload, ensure_ascii=False)}"
        )
        payload, resp = self.llm.chat_json(
            messages=[
                {"role": "system", "content": RECONCILE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=320,
        )

        act_str = str((payload or {}).get("action", "ADD")).upper()
        action = MemoryAction(act_str) if act_str in {a.value for a in MemoryAction} else MemoryAction.ADD
        target_id = (payload or {}).get("target_memory_id")
        valid_ids = {c.id for c in candidates}
        if target_id not in valid_ids:
            target_id = None
            if action in {MemoryAction.UPDATE, MemoryAction.SUPERSEDE, MemoryAction.DELETE}:
                action = MemoryAction.ADD

        return (
            ReconciliationDecision(
                action=action,
                target_memory_id=target_id,
                merged_content=(payload or {}).get("merged_content"),
                reason=str((payload or {}).get("reason", "")),
                confidence=float((payload or {}).get("confidence", 0.8) or 0.8),
            ),
            resp.prompt_tokens,
            resp.completion_tokens,
        )

    def _add_new_memory(
        self,
        user_id: str,
        fact: ExtractedFact,
        valid_from: str,
        session_id: str,
        turn_id: str,
    ) -> MemoryRecord:
        rec = self.store.insert_memory(
            user_id=user_id,
            content=fact.content,
            tier=fact.tier,
            entities=fact.entities,
            topic_key=fact.topic_key,
            event_time=fact.event_time,
            valid_from=valid_from,
            importance=fact.importance,
            source_session_id=session_id,
            source_turn_id=turn_id,
            action_reason="write_pipeline_add",
        )
        self._upsert_vector(rec)
        return rec

    def _upsert_vector(self, rec: MemoryRecord) -> None:
        text = rec.content
        if rec.entities:
            text = f"{rec.content} | 实体: {' '.join(rec.entities)}"
        vec = self.embedder.encode_one(text)
        self.vector_store.upsert(
            memory_id=rec.id,
            user_id=rec.user_id,
            status=rec.status.value,
            tier=rec.tier.value,
            vector=vec,
        )
