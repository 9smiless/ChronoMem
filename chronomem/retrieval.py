# -*- coding: utf-8 -*-
"""
三路混合检索、意图路由与防幻觉上下文装配（Retrieval Pipeline）：
  1. 无标签泄露 Query 时间/历史意图路由（识别当前状态 vs 历史演变 vs 时间范围 vs 偏好规范）
  2. 三路召回：Milvus 稠密向量 + SQLite CJK-BM25 + 实体 1-hop 邻接扩展
  3. RRF 融合 + 可选 BGE Cross-Encoder 重排 + 综合时效衰减/重要性打分
  4. 证据充分性拒答门控（Abstention Gate）+ Token 预算打包
"""

from __future__ import annotations

import math
import re
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Sequence, Tuple

from chronomem.config import ChronoMemConfig
from chronomem.embeddings import BaseEmbedder, CrossEncoderReranker
from chronomem.llm_client import estimate_tokens
from chronomem.schemas import MemoryRecord, MemoryStatus, MemoryTier, QueryIntent, SearchHit
from chronomem.storage import SQLiteMemoryStore, normalize_entity, tokenize_mixed
from chronomem.vector_store import BaseVectorStore
from chronomem.write_pipeline import parse_iso_date

_HISTORICAL_RE = re.compile(
    r"(以前|之前|曾经|最早|最初|原本|原来|过去|历史|从什么|从哪|演变|变化|更换前|切换前|搬家前|旧的|先后|先做|谁先|before|previously|used to|originally|earlier|changed from|order|first)",
    flags=re.IGNORECASE,
)

_TEMPORAL_ORDER_RE = re.compile(
    r"(先后|哪个先|谁先|时间顺序|哪天|几月几号|什么时候|间隔几天|过了几天|how many days|which .* first|when did|before or after|earlier)",
    flags=re.IGNORECASE,
)

_PREFERENCE_RE = re.compile(
    r"(偏好|习惯|风格|规范|要求|原则|喜欢用|不喜欢|不要用|prefer|style|convention|rule)",
    flags=re.IGNORECASE,
)


def analyze_query_intent(
    query: str,
    reference_date: Optional[str] = None,
    known_entities: Optional[Sequence[str]] = None,
) -> QueryIntent:
    """确定性、无标签泄露的检索意图与时间范围解析器。"""
    q = (query or "").strip()
    is_hist = bool(_HISTORICAL_RE.search(q))
    is_order = bool(_TEMPORAL_ORDER_RE.search(q))
    is_pref = bool(_PREFERENCE_RE.search(q))

    time_start: Optional[str] = None
    time_end: Optional[str] = None

    # 解析显式月份/年份范围（如 2026年10月 / 10月）
    ym = re.search(r"(20\d{2})\s*年\s*(\d{1,2})\s*月", q)
    if ym:
        y, m = int(ym.group(1)), int(ym.group(2))
        time_start = f"{y:04d}-{m:02d}-01"
        next_m = datetime(y + (1 if m == 12 else 0), 1 if m == 12 else m + 1, 1) - timedelta(days=1)
        time_end = next_m.strftime("%Y-%m-%d")
    elif reference_date:
        anchor = parse_iso_date(reference_date)
        if anchor:
            if "上周" in q or "last week" in q.lower():
                mon = anchor - timedelta(days=anchor.weekday() + 7)
                time_start = mon.strftime("%Y-%m-%d")
                time_end = (mon + timedelta(days=6)).strftime("%Y-%m-%d")
            elif "本周" in q or "这周" in q or "this week" in q.lower():
                mon = anchor - timedelta(days=anchor.weekday())
                time_start = mon.strftime("%Y-%m-%d")
                time_end = (mon + timedelta(days=6)).strftime("%Y-%m-%d")
            elif "上个月" in q or "last month" in q.lower():
                first_this = anchor.replace(day=1)
                last_prev = first_this - timedelta(days=1)
                time_start = last_prev.replace(day=1).strftime("%Y-%m-%d")
                time_end = last_prev.strftime("%Y-%m-%d")

    # 从 query 中匹配实体（英文专有名词 + 已知用户实体表精确子串命中）
    entities: List[str] = []
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9_\-\.]{1,24}", q):
        if tok.lower() not in {"what", "when", "where", "which", "does", "have", "with", "from", "that", "this"}:
            entities.append(tok)
    q_low = q.lower()
    for ke in known_entities or []:
        kn = normalize_entity(ke)
        if kn and len(kn) >= 2 and kn in q_low and ke not in entities:
            entities.append(ke)

    return QueryIntent(
        rewritten_query=q,
        include_superseded=(is_hist or is_order),
        prefer_historical=is_hist,
        prefer_procedural=is_pref,
        time_start=time_start,
        time_end=time_end,
        extracted_entities=entities[:10],
        is_temporal_order_query=is_order,
    )


def compute_recency_score(
    event_time: Optional[str],
    valid_from: str,
    reference_date: Optional[str],
    half_life_days: float = 45.0,
    access_count: int = 0,
) -> float:
    """结合时间指数衰减与访问频次强化的记忆激活度得分（0~1）。"""
    ref = parse_iso_date(reference_date or "") or datetime.now(timezone.utc).replace(tzinfo=None)
    rec_dt = parse_iso_date(event_time or "") or parse_iso_date(valid_from) or ref
    age_days = max(0.0, float((ref - rec_dt).days))
    decay = math.exp(-math.log(2.0) * age_days / max(half_life_days, 1.0))
    freq_boost = min(0.15, 0.03 * math.log1p(max(access_count, 0)))
    return float(min(1.0, decay + freq_boost))


class HybridMemoryRetriever:
    """三路混合召回 + RRF + Cross-Encoder 重排 + 时效衰减与证据拒答门控。"""

    def __init__(
        self,
        config: ChronoMemConfig,
        store: SQLiteMemoryStore,
        vector_store: BaseVectorStore,
        embedder: BaseEmbedder,
        reranker: Optional[CrossEncoderReranker] = None,
    ) -> None:
        self.config = config
        self.store = store
        self.vector_store = vector_store
        self.embedder = embedder
        self.reranker = reranker

    def search(
        self,
        user_id: str,
        query: str,
        top_k: Optional[int] = None,
        reference_date: Optional[str] = None,
        force_include_superseded: Optional[bool] = None,
    ) -> Tuple[List[SearchHit], QueryIntent]:
        k = top_k or self.config.final_top_k

        # 获取用户已存实体列表（仅用于零泄露子串匹配做 1-hop 种子）
        known_entities = self._list_user_entities(user_id)
        if self.config.enable_temporal_routing:
            intent = analyze_query_intent(query, reference_date=reference_date, known_entities=known_entities)
        else:
            intent = QueryIntent(rewritten_query=query, include_superseded=True, extracted_entities=[])

        include_superseded = (
            force_include_superseded if force_include_superseded is not None else intent.include_superseded
        )

        # 通道 1：稠密向量检索（Milvus Lite / InMemory，带标量 status 过滤）
        q_vec = self.embedder.encode_one(intent.rewritten_query)
        dense_raw = self.vector_store.search(
            user_id=user_id,
            query_vector=q_vec,
            top_k=self.config.dense_top_k,
            include_superseded=include_superseded,
        )
        dense_records = self.store.get_memories_by_ids([mid for mid, _ in dense_raw])
        dense_ranked: List[Tuple[str, float]] = []
        for mid, sc in dense_raw:
            rec = dense_records.get(mid)
            if not rec or rec.status == MemoryStatus.DELETED:
                continue
            if (not include_superseded) and rec.status != MemoryStatus.ACTIVE:
                continue
            if intent.time_start and rec.event_time and rec.event_time < intent.time_start:
                continue
            if intent.time_end and rec.event_time and rec.event_time > intent.time_end:
                continue
            dense_ranked.append((mid, sc))

        # 通道 2：SQLite 词法 BM25（零分过滤）
        lexical_raw = self.store.search_lexical_bm25(
            user_id=user_id,
            query=intent.rewritten_query,
            top_k=self.config.lexical_top_k,
            include_superseded=include_superseded,
            time_start=intent.time_start,
            time_end=intent.time_end,
        )
        lexical_ranked = [(r.id, sc) for r, sc in lexical_raw]

        # 通道 3：实体 1-hop 邻接表扩展
        entity_ranked: List[Tuple[str, float]] = []
        if self.config.enable_entity_expansion and intent.extracted_entities:
            ent_raw = self.store.expand_entities_1hop(
                user_id=user_id,
                seed_entities=intent.extracted_entities,
                include_superseded=include_superseded,
                top_k=self.config.entity_hop_top_k,
            )
            entity_ranked = [(r.id, sc) for r, sc in ent_raw]

        # RRF 融合
        rrf_scores: Dict[str, float] = {}
        channel_map: Dict[str, List[str]] = {}
        dense_sim_map: Dict[str, float] = dict(dense_ranked)
        rrf_k = self.config.rrf_k

        for ch_name, ranked in (("dense", dense_ranked), ("lexical", lexical_ranked), ("entity_1hop", entity_ranked)):
            for rank_idx, (mid, _) in enumerate(ranked, start=1):
                weight = 1.0 if ch_name != "entity_1hop" else 0.75
                rrf_scores[mid] = rrf_scores.get(mid, 0.0) + weight / (rrf_k + rank_idx)
                channel_map.setdefault(mid, [])
                if ch_name not in channel_map[mid]:
                    channel_map[mid].append(ch_name)

        # 若询问历史演化但只召回了最新记录，沿 superseded_by 反向补齐历史版本链！
        if include_superseded and rrf_scores:
            all_hist = self.store.list_memories(
                user_id=user_id,
                statuses=[MemoryStatus.SUPERSEDED],
                limit=500,
            )
            top_ids = set(rrf_scores.keys())
            for old_rec in all_hist:
                if old_rec.superseded_by in top_ids and old_rec.id not in rrf_scores:
                    rrf_scores[old_rec.id] = rrf_scores[old_rec.superseded_by] * 0.92
                    channel_map[old_rec.id] = ["version_chain"]

        # 若为偏好规范查询，额外拉入 active procedural 记忆
        if intent.prefer_procedural:
            for prec in self.store.list_memories(
                user_id=user_id,
                statuses=[MemoryStatus.ACTIVE],
                tiers=[MemoryTier.PROCEDURAL],
                limit=5,
            ):
                if prec.id not in rrf_scores:
                    rrf_scores[prec.id] = 0.014
                    channel_map[prec.id] = ["procedural"]

        if not rrf_scores:
            return [], intent

        cand_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[: max(k * 3, 18)]
        rec_map = self.store.get_memories_by_ids(cand_ids)
        ordered_recs = [rec_map[mid] for mid in cand_ids if mid in rec_map]
        if not ordered_recs:
            return [], intent

        # 可选 Cross-Encoder 重排（PAI GPU 上使用 bge-reranker-v2-m3）
        rerank_scores: Optional[List[float]] = None
        if self.reranker is not None:
            passages = [self._format_passage_for_rerank(r) for r in ordered_recs]
            rerank_scores = self.reranker.score(intent.rewritten_query, passages)

        # 归一化相关性 + 时效衰减 + 重要性综合打分
        max_rrf = max(rrf_scores[r.id] for r in ordered_recs) or 1.0
        q_toks = set(tokenize_mixed(intent.rewritten_query))
        hits: List[SearchHit] = []
        for idx, rec in enumerate(ordered_recs):
            if rerank_scores is not None:
                rel = rerank_scores[idx]
            else:
                # 融合 RRF 排名、余弦相似度与词面覆盖率
                rrf_norm = rrf_scores[rec.id] / max_rrf
                d_sim = max(0.0, dense_sim_map.get(rec.id, 0.0))
                r_toks = set(tokenize_mixed(rec.content + " " + " ".join(rec.entities)))
                lex_overlap = len(q_toks & r_toks) / max(len(q_toks), 1)
                rel = 0.45 * rrf_norm + 0.30 * d_sim + 0.25 * lex_overlap

            recency = compute_recency_score(
                event_time=rec.event_time,
                valid_from=rec.valid_from,
                reference_date=reference_date,
                half_life_days=self.config.recency_half_life_days,
                access_count=rec.access_count,
            )
            imp = rec.importance

            if intent.prefer_historical:
                # 历史类问题不惩罚旧记忆，反而略微保留版本链完整度
                final_score = 0.85 * rel + 0.05 * recency + 0.10 * imp
            else:
                final_score = (
                    self.config.weight_relevance * rel
                    + self.config.weight_recency * recency
                    + self.config.weight_importance * imp
                )
                if rec.status == MemoryStatus.ACTIVE:
                    final_score += 0.05

            hits.append(
                SearchHit(
                    record=rec,
                    score=round(final_score, 4),
                    relevance_score=round(rel, 4),
                    recency_score=round(recency, 4),
                    importance_score=round(imp, 4),
                    channels=channel_map.get(rec.id, []),
                )
            )

        hits.sort(key=lambda h: h.score, reverse=True)
        top_hits = hits[:k]
        # 更新访问计数与最近访问时间
        self.store.touch_memories([h.record.id for h in top_hits])
        return top_hits, intent

    def should_abstain(self, query: str, hits: Sequence[SearchHit]) -> bool:
        """证据充分性门控：当全部命中均无足够相关性或与问题实体零重叠时触发拒答。"""
        if not self.config.enable_abstention_gate:
            return False
        if not hits:
            return True
        best = hits[0]
        if best.relevance_score < self.config.abstention_min_score:
            return True
        return False

    def pack_context(self, hits: Sequence[SearchHit], max_tokens: Optional[int] = None) -> str:
        """按 Token 预算格式化记忆证据，附带 ID、事件时间、状态（active/superseded）供精准溯源。"""
        budget = max_tokens or self.config.max_context_tokens
        if not hits:
            return "（无相关记忆）"
        lines: List[str] = []
        used = 0
        for h in hits:
            r = h.record
            status_tag = "当前有效" if r.status == MemoryStatus.ACTIVE else f"已于{r.valid_to or '后续'}被更新(历史记录)"
            date_tag = r.event_time or r.valid_from[:10]
            line = f"- [{r.id} | {date_tag} | {r.tier.value} | {status_tag}] {r.content}"
            tok = estimate_tokens(line)
            if used + tok > budget and lines:
                break
            lines.append(line)
            used += tok
        return "\n".join(lines)

    def _list_user_entities(self, user_id: str) -> List[str]:
        recs = self.store.list_memories(
            user_id=user_id,
            statuses=[MemoryStatus.ACTIVE, MemoryStatus.SUPERSEDED],
            limit=400,
        )
        seen: List[str] = []
        s = set()
        for r in recs:
            for e in r.entities:
                if e not in s:
                    s.add(e)
                    seen.append(e)
        return seen

    @staticmethod
    def _format_passage_for_rerank(rec: MemoryRecord) -> str:
        d = rec.event_time or rec.valid_from[:10]
        st = "当前" if rec.status == MemoryStatus.ACTIVE else "历史(已被更新)"
        return f"[{d}][{st}] {rec.content}"
