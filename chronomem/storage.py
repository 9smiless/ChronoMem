# -*- coding: utf-8 -*-
"""
SQLite 长期记忆持久化存储层：
  - memories：带双时间轴（event_time / valid_from / valid_to）与版本链（superseded_by）的主表
  - memory_entities：规范化实体邻接表，支持 1-hop 跨会话关系扩展
  - memory_events：完整写入/更新/覆盖/删除审计日志（支持 Diff 时间线回放）
  - episodic_summaries：情景记忆（按会话归档摘要）
  - CJK 友好分词 + BM25（零分过滤）与 SQLite FTS5 双支持
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from chronomem.schemas import MemoryRecord, MemoryStatus, MemoryTier


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def tokenize_mixed(text: str) -> List[str]:
    """中英文混合分词：英文/数字词 + 中文二元组与单字，兼顾精确实体与中文子串检索。"""
    if not text:
        return []
    low = text.lower()
    toks: List[str] = re.findall(r"[a-z0-9][a-z0-9_\-\.]{1,30}", low)
    for seg in re.findall(r"[\u4e00-\u9fff]+", low):
        if len(seg) == 1:
            toks.append(seg)
        else:
            for i in range(len(seg) - 1):
                toks.append(seg[i : i + 2])
            if len(seg) <= 4:
                toks.append(seg)
    return toks


def normalize_entity(entity: str) -> str:
    return re.sub(r"\s+", " ", (entity or "").strip().lower())


class SQLiteMemoryStore:
    """线程安全的 SQLite 长期记忆存储层。"""

    def __init__(self, db_path: str = "data/chronomem.db") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA foreign_keys=ON;

                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tier TEXT NOT NULL DEFAULT 'semantic',
                    status TEXT NOT NULL DEFAULT 'active',
                    entities_json TEXT NOT NULL DEFAULT '[]',
                    topic_key TEXT NOT NULL DEFAULT '',
                    event_time TEXT,
                    valid_from TEXT NOT NULL,
                    valid_to TEXT,
                    superseded_by TEXT,
                    importance REAL NOT NULL DEFAULT 0.6,
                    access_count INTEGER NOT NULL DEFAULT 0,
                    last_accessed_at TEXT,
                    source_session_id TEXT NOT NULL DEFAULT '',
                    source_turn_id TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE INDEX IF NOT EXISTS idx_mem_user_status ON memories(user_id, status);
                CREATE INDEX IF NOT EXISTS idx_mem_user_topic ON memories(user_id, topic_key, status);
                CREATE INDEX IF NOT EXISTS idx_mem_user_event_time ON memories(user_id, event_time);

                CREATE TABLE IF NOT EXISTS memory_entities (
                    memory_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    entity_norm TEXT NOT NULL,
                    entity_raw TEXT NOT NULL,
                    PRIMARY KEY (memory_id, entity_norm),
                    FOREIGN KEY (memory_id) REFERENCES memories(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_ent_user_norm ON memory_entities(user_id, entity_norm);

                CREATE TABLE IF NOT EXISTS memory_events (
                    event_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    memory_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    old_content TEXT,
                    new_content TEXT,
                    reason TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_evt_user_time ON memory_events(user_id, created_at);

                CREATE TABLE IF NOT EXISTS episodic_summaries (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    session_date TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    turn_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_epi_user_date ON episodic_summaries(user_id, session_date);
                """
            )
            # 可选启用 FTS5（所有现代 Python SQLite 均内置）
            try:
                cur.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                        memory_id UNINDEXED,
                        user_id UNINDEXED,
                        tokens
                    );
                    """
                )
                self._fts_enabled = True
            except sqlite3.OperationalError:
                self._fts_enabled = False
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def clear_user(self, user_id: str) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("DELETE FROM memory_entities WHERE user_id = ?", (user_id,))
            cur.execute("DELETE FROM memories WHERE user_id = ?", (user_id,))
            cur.execute("DELETE FROM memory_events WHERE user_id = ?", (user_id,))
            cur.execute("DELETE FROM episodic_summaries WHERE user_id = ?", (user_id,))
            if self._fts_enabled:
                cur.execute("DELETE FROM memories_fts WHERE user_id = ?", (user_id,))
            self._conn.commit()

    # ---- CRUD 与版本链操作 ----

    def insert_memory(
        self,
        user_id: str,
        content: str,
        tier: MemoryTier = MemoryTier.SEMANTIC,
        entities: Optional[Sequence[str]] = None,
        topic_key: str = "",
        event_time: Optional[str] = None,
        valid_from: Optional[str] = None,
        importance: float = 0.6,
        source_session_id: str = "",
        source_turn_id: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        action_reason: str = "new_fact",
    ) -> MemoryRecord:
        mem_id = f"mem_{uuid.uuid4().hex[:12]}"
        now = valid_from or utc_now_iso()
        ent_list = list(dict.fromkeys([e.strip() for e in (entities or []) if e and e.strip()]))
        rec = MemoryRecord(
            id=mem_id,
            user_id=user_id,
            content=content.strip(),
            tier=tier,
            status=MemoryStatus.ACTIVE,
            entities=ent_list,
            topic_key=topic_key.strip(),
            event_time=event_time,
            valid_from=now,
            importance=float(max(0.0, min(1.0, importance))),
            access_count=0,
            last_accessed_at=now,
            source_session_id=source_session_id,
            source_turn_id=source_turn_id,
            metadata=metadata or {},
        )
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO memories (
                    id, user_id, content, tier, status, entities_json, topic_key,
                    event_time, valid_from, valid_to, superseded_by, importance,
                    access_count, last_accessed_at, source_session_id, source_turn_id, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.id,
                    rec.user_id,
                    rec.content,
                    rec.tier.value,
                    rec.status.value,
                    json.dumps(rec.entities, ensure_ascii=False),
                    rec.topic_key,
                    rec.event_time,
                    rec.valid_from,
                    rec.valid_to,
                    rec.superseded_by,
                    rec.importance,
                    rec.access_count,
                    rec.last_accessed_at,
                    rec.source_session_id,
                    rec.source_turn_id,
                    json.dumps(rec.metadata, ensure_ascii=False),
                ),
            )
            self._sync_entities_and_fts(cur, rec)
            self._log_event(cur, user_id, rec.id, "ADD", None, rec.content, action_reason, now)
            self._conn.commit()
        return rec

    def update_memory(
        self,
        memory_id: str,
        new_content: str,
        new_entities: Optional[Sequence[str]] = None,
        event_time: Optional[str] = None,
        importance: Optional[float] = None,
        reason: str = "merge_update",
    ) -> Optional[MemoryRecord]:
        with self._lock:
            old = self.get_memory(memory_id)
            if not old:
                return None
            now = utc_now_iso()
            merged_entities = list(dict.fromkeys(old.entities + [e.strip() for e in (new_entities or []) if e and e.strip()]))
            updated_time = event_time or old.event_time
            updated_imp = max(old.importance, importance) if importance is not None else old.importance
            cur = self._conn.cursor()
            cur.execute(
                """
                UPDATE memories
                SET content = ?, entities_json = ?, event_time = ?, importance = ?, last_accessed_at = ?
                WHERE id = ?
                """,
                (
                    new_content.strip(),
                    json.dumps(merged_entities, ensure_ascii=False),
                    updated_time,
                    updated_imp,
                    now,
                    memory_id,
                ),
            )
            rec = self.get_memory(memory_id)
            assert rec is not None
            self._sync_entities_and_fts(cur, rec)
            self._log_event(cur, rec.user_id, rec.id, "UPDATE", old.content, rec.content, reason, now)
            self._conn.commit()
            return rec

    def supersede_memory(
        self,
        old_memory_id: str,
        new_content: str,
        tier: MemoryTier = MemoryTier.SEMANTIC,
        entities: Optional[Sequence[str]] = None,
        topic_key: Optional[str] = None,
        event_time: Optional[str] = None,
        valid_from: Optional[str] = None,
        importance: float = 0.75,
        source_session_id: str = "",
        source_turn_id: str = "",
        reason: str = "conflict_superseded",
    ) -> Tuple[Optional[MemoryRecord], Optional[MemoryRecord]]:
        """软失效旧记录并建立版本链（old.superseded_by -> new.id），保留完整历史时间线。"""
        with self._lock:
            old = self.get_memory(old_memory_id)
            if not old:
                return None, None
            ts = valid_from or utc_now_iso()
            new_rec = self.insert_memory(
                user_id=old.user_id,
                content=new_content,
                tier=tier or old.tier,
                entities=entities if entities else old.entities,
                topic_key=topic_key if topic_key is not None and topic_key != "" else old.topic_key,
                event_time=event_time,
                valid_from=ts,
                importance=max(importance, old.importance),
                source_session_id=source_session_id,
                source_turn_id=source_turn_id,
                metadata={"supersedes": old.id},
                action_reason=reason,
            )
            cur = self._conn.cursor()
            cur.execute(
                """
                UPDATE memories
                SET status = ?, valid_to = ?, superseded_by = ?
                WHERE id = ?
                """,
                (MemoryStatus.SUPERSEDED.value, ts, new_rec.id, old.id),
            )
            self._log_event(cur, old.user_id, old.id, "SUPERSEDE", old.content, new_rec.content, reason, ts)
            self._conn.commit()
            return self.get_memory(old.id), new_rec

    def delete_memory(self, memory_id: str, reason: str = "user_forget") -> Optional[MemoryRecord]:
        with self._lock:
            old = self.get_memory(memory_id)
            if not old:
                return None
            now = utc_now_iso()
            cur = self._conn.cursor()
            cur.execute(
                "UPDATE memories SET status = ?, valid_to = ? WHERE id = ?",
                (MemoryStatus.DELETED.value, now, memory_id),
            )
            self._log_event(cur, old.user_id, old.id, "DELETE", old.content, None, reason, now)
            self._conn.commit()
            return self.get_memory(memory_id)

    def touch_memories(self, memory_ids: Sequence[str]) -> None:
        if not memory_ids:
            return
        now = utc_now_iso()
        with self._lock:
            cur = self._conn.cursor()
            cur.executemany(
                "UPDATE memories SET access_count = access_count + 1, last_accessed_at = ? WHERE id = ?",
                [(now, mid) for mid in memory_ids],
            )
            self._conn.commit()

    def save_episodic_summary(
        self,
        user_id: str,
        session_id: str,
        session_date: str,
        summary: str,
        turn_count: int = 0,
    ) -> str:
        eid = f"epi_{uuid.uuid4().hex[:10]}"
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO episodic_summaries (id, user_id, session_id, session_date, summary, turn_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (eid, user_id, session_id, session_date, summary.strip(), turn_count, utc_now_iso()),
            )
            self._conn.commit()
        return eid

    # ---- 查询接口 ----

    def get_memory(self, memory_id: str) -> Optional[MemoryRecord]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
            return self._row_to_record(row) if row else None

    def get_memories_by_ids(self, memory_ids: Sequence[str]) -> Dict[str, MemoryRecord]:
        if not memory_ids:
            return {}
        placeholders = ",".join("?" for _ in memory_ids)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM memories WHERE id IN ({placeholders})", list(memory_ids)
            ).fetchall()
            return {r["id"]: self._row_to_record(r) for r in rows}

    def list_memories(
        self,
        user_id: str,
        statuses: Optional[Sequence[MemoryStatus]] = None,
        tiers: Optional[Sequence[MemoryTier]] = None,
        topic_key: Optional[str] = None,
        time_start: Optional[str] = None,
        time_end: Optional[str] = None,
        limit: int = 200,
    ) -> List[MemoryRecord]:
        clauses = ["user_id = ?"]
        params: List[Any] = [user_id]
        if statuses:
            ph = ",".join("?" for _ in statuses)
            clauses.append(f"status IN ({ph})")
            params.extend([s.value for s in statuses])
        if tiers:
            ph = ",".join("?" for _ in tiers)
            clauses.append(f"tier IN ({ph})")
            params.extend([t.value for t in tiers])
        if topic_key:
            clauses.append("topic_key = ?")
            params.append(topic_key)
        if time_start:
            clauses.append("(event_time IS NOT NULL AND event_time >= ?)")
            params.append(time_start)
        if time_end:
            clauses.append("(event_time IS NOT NULL AND event_time <= ?)")
            params.append(time_end)
        sql = f"""
            SELECT * FROM memories
            WHERE {' AND '.join(clauses)}
            ORDER BY COALESCE(event_time, valid_from) DESC, valid_from DESC
            LIMIT ?
        """
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [self._row_to_record(r) for r in rows]

    def search_lexical_bm25(
        self,
        user_id: str,
        query: str,
        top_k: int = 15,
        include_superseded: bool = False,
        time_start: Optional[str] = None,
        time_end: Optional[str] = None,
    ) -> List[Tuple[MemoryRecord, float]]:
        """零分过滤 CJK+英文 BM25 检索，不依赖外部 C 扩展。"""
        statuses = [MemoryStatus.ACTIVE, MemoryStatus.SUPERSEDED] if include_superseded else [MemoryStatus.ACTIVE]
        candidates = self.list_memories(
            user_id=user_id,
            statuses=statuses,
            time_start=time_start,
            time_end=time_end,
            limit=2000,
        )
        if not candidates:
            return []
        q_toks = tokenize_mixed(query)
        if not q_toks:
            return []

        docs_toks = {r.id: Counter(tokenize_mixed(r.content + " " + " ".join(r.entities))) for r in candidates}
        n = len(candidates)
        avgdl = sum(sum(c.values()) for c in docs_toks.values()) / max(n, 1)
        df: Counter = Counter()
        for c in docs_toks.values():
            for w in c:
                df[w] += 1

        k1, b = 1.5, 0.75
        q_counts = Counter(w for w in q_toks if w in df)
        scored: List[Tuple[MemoryRecord, float]] = []
        for rec in candidates:
            doc = docs_toks[rec.id]
            dl = sum(doc.values())
            score = 0.0
            for w, _ in q_counts.items():
                tf = doc[w]
                if tf == 0:
                    continue
                idf = math.log(1.0 + (n - df[w] + 0.5) / (df[w] + 0.5))
                score += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / max(avgdl, 1.0)))
            if score > 0.0:
                scored.append((rec, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def expand_entities_1hop(
        self,
        user_id: str,
        seed_entities: Sequence[str],
        include_superseded: bool = False,
        top_k: int = 10,
    ) -> List[Tuple[MemoryRecord, float]]:
        """实体 1-hop 邻接表扩展：通过共享实体召回跨会话关联记忆。"""
        norms = [normalize_entity(e) for e in seed_entities if normalize_entity(e)]
        if not norms:
            return []
        statuses = [MemoryStatus.ACTIVE.value, MemoryStatus.SUPERSEDED.value] if include_superseded else [MemoryStatus.ACTIVE.value]
        e_ph = ",".join("?" for _ in norms)
        s_ph = ",".join("?" for _ in statuses)
        sql = f"""
            SELECT m.*, COUNT(DISTINCT me.entity_norm) AS hit_entities
            FROM memory_entities me
            JOIN memories m ON m.id = me.memory_id
            WHERE me.user_id = ?
              AND me.entity_norm IN ({e_ph})
              AND m.status IN ({s_ph})
            GROUP BY m.id
            ORDER BY hit_entities DESC, m.importance DESC, COALESCE(m.event_time, m.valid_from) DESC
            LIMIT ?
        """
        with self._lock:
            rows = self._conn.execute(sql, [user_id, *norms, *statuses, top_k]).fetchall()
            return [(self._row_to_record(r), float(r["hit_entities"]) / max(len(norms), 1)) for r in rows]

    def get_timeline(self, user_id: str, topic_key: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        """返回按时间排序的完整记忆演化时间线（含 active 与 superseded 版本链）。"""
        recs = self.list_memories(
            user_id=user_id,
            statuses=[MemoryStatus.ACTIVE, MemoryStatus.SUPERSEDED, MemoryStatus.DELETED],
            topic_key=topic_key,
            limit=limit,
        )
        recs.sort(key=lambda r: (r.event_time or r.valid_from, r.valid_from))
        return [r.model_dump() for r in recs]

    def get_events(self, user_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM memory_events WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_stats(self, user_id: str) -> Dict[str, Any]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) as cnt FROM memories WHERE user_id = ? GROUP BY status",
                (user_id,),
            ).fetchall()
            by_status = {r["status"]: r["cnt"] for r in rows}
            tier_rows = self._conn.execute(
                "SELECT tier, COUNT(*) as cnt FROM memories WHERE user_id = ? AND status = 'active' GROUP BY tier",
                (user_id,),
            ).fetchall()
            by_tier = {r["tier"]: r["cnt"] for r in tier_rows}
            ent_cnt = self._conn.execute(
                "SELECT COUNT(DISTINCT entity_norm) FROM memory_entities WHERE user_id = ?",
                (user_id,),
            ).fetchone()[0]
            epi_cnt = self._conn.execute(
                "SELECT COUNT(*) FROM episodic_summaries WHERE user_id = ?",
                (user_id,),
            ).fetchone()[0]
            return {
                "user_id": user_id,
                "by_status": by_status,
                "active_by_tier": by_tier,
                "distinct_entities": ent_cnt,
                "episodic_summaries": epi_cnt,
                "total_memories": sum(by_status.values()),
            }

    # ---- 内部辅助 ----

    def _sync_entities_and_fts(self, cur: sqlite3.Cursor, rec: MemoryRecord) -> None:
        cur.execute("DELETE FROM memory_entities WHERE memory_id = ?", (rec.id,))
        for ent in rec.entities:
            norm = normalize_entity(ent)
            if norm:
                cur.execute(
                    "INSERT OR REPLACE INTO memory_entities (memory_id, user_id, entity_norm, entity_raw) VALUES (?, ?, ?, ?)",
                    (rec.id, rec.user_id, norm, ent),
                )
        if self._fts_enabled:
            cur.execute("DELETE FROM memories_fts WHERE memory_id = ?", (rec.id,))
            cur.execute(
                "INSERT INTO memories_fts (memory_id, user_id, tokens) VALUES (?, ?, ?)",
                (rec.id, rec.user_id, " ".join(tokenize_mixed(rec.content + " " + " ".join(rec.entities)))),
            )

    @staticmethod
    def _log_event(
        cur: sqlite3.Cursor,
        user_id: str,
        memory_id: str,
        action: str,
        old_content: Optional[str],
        new_content: Optional[str],
        reason: str,
        created_at: str,
    ) -> None:
        cur.execute(
            """
            INSERT INTO memory_events (event_id, user_id, memory_id, action, old_content, new_content, reason, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (f"evt_{uuid.uuid4().hex[:10]}", user_id, memory_id, action, old_content, new_content, reason, created_at),
        )

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            id=row["id"],
            user_id=row["user_id"],
            content=row["content"],
            tier=MemoryTier(row["tier"]),
            status=MemoryStatus(row["status"]),
            entities=json.loads(row["entities_json"] or "[]"),
            topic_key=row["topic_key"] or "",
            event_time=row["event_time"],
            valid_from=row["valid_from"],
            valid_to=row["valid_to"],
            superseded_by=row["superseded_by"],
            importance=float(row["importance"]),
            access_count=int(row["access_count"]),
            last_accessed_at=row["last_accessed_at"],
            source_session_id=row["source_session_id"] or "",
            source_turn_id=row["source_turn_id"] or "",
            metadata=json.loads(row["metadata_json"] or "{}"),
        )
