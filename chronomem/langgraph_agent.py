# -*- coding: utf-8 -*-
"""
双范式记忆 Agent（LangGraph 编排）：
  1. PipelineMemoryAgent（Mem0 范式）：LangGraph StateGraph 确定性三节点流水线
     [retrieve_memory] -> [generate_answer] -> [optional memorize_turn]
  2. AgenticMemoryAgent（Letta / MemGPT 范式）：LangGraph ReAct Tool-Calling 循环
     LLM 自主决定何时调用 memory_search / memory_timeline / memory_add / memory_forget，
     可与 Pipeline 范式在同一套 Benchmark 上做准确率、工具步数、延迟与 Token 成本对照！
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional, TypedDict

from chronomem.engine import ChronoMemEngine
from chronomem.schemas import AnswerResult, SearchHit, Turn

AGENTIC_SYSTEM_PROMPT = """你是一个具备自主长期记忆管理能力的 AI Agent（Letta/MemGPT 范式）。
你可以自主决定调用以下长期记忆工具来查询或维护用户的跨会话记忆：
- memory_search：按查询词检索用户的当前有效记忆（也可设置 include_superseded=true 查历史）。
- memory_timeline：查看用户的记忆演化时间线与版本覆盖历史（涉及“以前/之前/从哪改到哪/先后顺序/何时”时强烈建议调用）。
- memory_add：当用户在当前消息中陈述了新的长期事实时，主动写入记忆。
- memory_forget：当用户要求忘记某条记忆时删除。

行为铁律：
1. 回答任何依赖个人历史背景的问题前，必须先调用 memory_search 或 memory_timeline 检索证据，禁止凭空猜测。
2. 若工具返回“未找到相关记忆”或证据明显不包含答案，请直接回答：“根据现有长期记忆，未记录相关信息，无法确认。”
3. 注意分辨 [当前有效] 与 [已更新历史记录]：问当前状态只看当前有效；问历史变更或先后顺序结合时间线回答。
4. 拿到充分证据后立即停止调用工具，直接输出简洁准确的最终回答。"""

MEMORY_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "memory_search",
            "description": "检索用户的长期记忆（三路混合检索 + 重排）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索查询语句"},
                    "top_k": {"type": "integer", "description": "返回条数，默认 6", "default": 6},
                    "include_superseded": {
                        "type": "boolean",
                        "description": "是否包含已被新事实覆盖的历史记录，默认 false",
                        "default": False,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_timeline",
            "description": "获取用户按时间排序的记忆演化时间线（含版本覆盖链 active + superseded），适合历史对比与时间顺序问题。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "用于筛选相关主题或实体的关键词（可为空）"},
                    "topic_key": {"type": "string", "description": "可选属性槽位，如 city / vector_db / llm_model"},
                    "limit": {"type": "integer", "description": "最大返回条数，默认 12", "default": 12},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_add",
            "description": "写入一条新的长期记忆（如用户刚刚告知的新偏好或变更）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {"type": "string", "description": "完整自包含的原子事实"},
                    "topic_key": {"type": "string", "description": "可选槽位键"},
                    "event_time": {"type": "string", "description": "可选日期 YYYY-MM-DD"},
                },
                "required": ["content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_forget",
            "description": "将指定 memory_id 标记为已遗忘/删除。",
            "parameters": {
                "type": "object",
                "properties": {
                    "memory_id": {"type": "string", "description": "待删除记忆 ID"},
                },
                "required": ["memory_id"],
            },
        },
    },
]


class PipelineGraphState(TypedDict, total=False):
    user_id: str
    question: str
    reference_date: Optional[str]
    session_id: str
    auto_memorize: bool
    hits: List[SearchHit]
    intent: Any
    retrieval_latency_ms: float
    result: AnswerResult


class PipelineMemoryAgent:
    """基于 LangGraph StateGraph 的 Pipeline 记忆 Agent（Mem0 范式）。"""

    def __init__(self, engine: ChronoMemEngine) -> None:
        self.engine = engine
        self._graph = self._build_graph()

    def _build_graph(self):
        from langgraph.graph import END, START, StateGraph

        builder = StateGraph(PipelineGraphState)
        builder.add_node("retrieve_and_answer", self._node_retrieve_and_answer)
        builder.add_node("memorize_turn", self._node_memorize_turn)
        builder.add_edge(START, "retrieve_and_answer")
        builder.add_conditional_edges(
            "retrieve_and_answer",
            lambda s: "memorize_turn" if s.get("auto_memorize") else END,
            {"memorize_turn": "memorize_turn", END: END},
        )
        builder.add_edge("memorize_turn", END)
        return builder.compile()

    def _node_retrieve_and_answer(self, state: PipelineGraphState) -> Dict[str, Any]:
        res = self.engine.answer_pipeline(
            user_id=state["user_id"],
            question=state["question"],
            reference_date=state.get("reference_date"),
        )
        return {
            "hits": res.retrieved_hits,
            "intent": res.intent,
            "retrieval_latency_ms": res.retrieval_latency_ms,
            "result": res,
        }

    def _node_memorize_turn(self, state: PipelineGraphState) -> Dict[str, Any]:
        res: AnswerResult = state["result"]
        ts = state.get("reference_date") or "2026-12-29"
        sid = state.get("session_id") or "live"
        self.engine.ingest_turns(
            user_id=state["user_id"],
            turns=[
                Turn(role="user", content=state["question"], timestamp=ts, session_id=sid),
                Turn(role="assistant", content=res.answer, timestamp=ts, session_id=sid),
            ],
        )
        return {}

    def ask(
        self,
        user_id: str,
        question: str,
        reference_date: Optional[str] = None,
        auto_memorize: bool = False,
        session_id: str = "live",
    ) -> AnswerResult:
        out = self._graph.invoke(
            {
                "user_id": user_id,
                "question": question,
                "reference_date": reference_date,
                "auto_memorize": auto_memorize,
                "session_id": session_id,
            }
        )
        return out["result"]


class AgenticGraphState(TypedDict, total=False):
    user_id: str
    question: str
    reference_date: Optional[str]
    messages: List[Dict[str, Any]]
    step: int
    max_steps: int
    tool_calls_log: List[Dict[str, Any]]
    collected_hits: List[SearchHit]
    retrieval_latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    final_answer: str


class AgenticMemoryAgent:
    """基于 LangGraph ReAct 循环的 Agentic 记忆 Agent（Letta / MemGPT 范式）。"""

    def __init__(self, engine: ChronoMemEngine, max_steps: Optional[int] = None) -> None:
        self.engine = engine
        self.max_steps = max_steps or engine.config.agentic_max_steps
        self._graph = self._build_graph()

    def _build_graph(self):
        from langgraph.graph import END, START, StateGraph

        builder = StateGraph(AgenticGraphState)
        builder.add_node("reason", self._node_reason)
        builder.add_node("execute_tools", self._node_execute_tools)
        builder.add_edge(START, "reason")
        builder.add_conditional_edges(
            "reason",
            self._should_continue,
            {"execute_tools": "execute_tools", END: END},
        )
        builder.add_edge("execute_tools", "reason")
        return builder.compile()

    def _should_continue(self, state: AgenticGraphState) -> str:
        from langgraph.graph import END

        if state.get("final_answer"):
            return END
        msgs = state.get("messages") or []
        last = msgs[-1] if msgs else {}
        if last.get("tool_calls") and state.get("step", 0) < state.get("max_steps", self.max_steps):
            return "execute_tools"
        return END

    def _node_reason(self, state: AgenticGraphState) -> Dict[str, Any]:
        step = state.get("step", 0)
        max_steps = state.get("max_steps", self.max_steps)
        allow_tools = step < max_steps - 1
        resp = self.engine.llm.chat(
            messages=state["messages"],
            max_tokens=512,
            tools=MEMORY_TOOL_SCHEMAS if allow_tools else None,
        )
        pt = state.get("prompt_tokens", 0) + resp.prompt_tokens
        ct = state.get("completion_tokens", 0) + resp.completion_tokens

        new_messages = list(state["messages"])
        if resp.tool_calls and allow_tools:
            oai_tool_calls = [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                    },
                }
                for tc in resp.tool_calls
            ]
            new_messages.append({"role": "assistant", "content": resp.content or "", "tool_calls": oai_tool_calls})
            return {
                "messages": new_messages,
                "step": step + 1,
                "prompt_tokens": pt,
                "completion_tokens": ct,
            }

        answer = (resp.content or "").strip() or "根据现有长期记忆，未记录相关信息，无法确认。"
        new_messages.append({"role": "assistant", "content": answer})
        return {
            "messages": new_messages,
            "step": step + 1,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "final_answer": answer,
        }

    def _node_execute_tools(self, state: AgenticGraphState) -> Dict[str, Any]:
        user_id = state["user_id"]
        ref_date = state.get("reference_date")
        new_messages = list(state["messages"])
        last = new_messages[-1]
        tool_calls = last.get("tool_calls") or []
        logs = list(state.get("tool_calls_log") or [])
        hits_acc = list(state.get("collected_hits") or [])
        ret_ms = float(state.get("retrieval_latency_ms", 0.0))

        for tc in tool_calls:
            fn_name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}

            t0 = time.perf_counter()
            obs, new_hits = self._dispatch_tool(user_id, fn_name, args, ref_date)
            elapsed = (time.perf_counter() - t0) * 1000.0
            ret_ms += elapsed
            hits_acc.extend(new_hits)
            logs.append({"tool": fn_name, "arguments": args, "latency_ms": round(elapsed, 2), "hits": len(new_hits)})
            new_messages.append({"role": "tool", "tool_call_id": tc["id"], "content": obs})

        return {
            "messages": new_messages,
            "tool_calls_log": logs,
            "collected_hits": hits_acc,
            "retrieval_latency_ms": ret_ms,
        }

    def _dispatch_tool(
        self,
        user_id: str,
        name: str,
        args: Dict[str, Any],
        reference_date: Optional[str],
    ) -> tuple[str, List[SearchHit]]:
        if name == "memory_search":
            query = str(args.get("query", "")).strip()
            top_k = int(args.get("top_k", 6) or 6)
            inc_sup = args.get("include_superseded")
            hits, _ = self.engine.search(
                user_id=user_id,
                query=query,
                top_k=min(max(top_k, 1), 15),
                reference_date=reference_date,
                include_superseded=inc_sup if isinstance(inc_sup, bool) else None,
            )
            if not hits or self.engine.retriever.should_abstain(query, hits):
                return "NO_MEMORY_FOUND: 未检索到足够相关的长期记忆。", hits
            return self.engine.retriever.pack_context(hits), hits

        if name == "memory_timeline":
            query = str(args.get("query", "")).strip()
            topic_key = args.get("topic_key") or None
            limit = int(args.get("limit", 12) or 12)
            # 先按混合检索（强制开启历史版本链）找最相关记忆，再补充同 topic 时间线
            if query:
                hits, _ = self.engine.search(
                    user_id=user_id,
                    query=query,
                    top_k=min(max(limit, 4), 15),
                    reference_date=reference_date,
                    include_superseded=True,
                )
                if hits:
                    # 按时间正序输出便于模型判断先后顺序与演变过程
                    ordered = sorted(hits, key=lambda h: (h.record.event_time or h.record.valid_from))
                    return self.engine.retriever.pack_context(ordered), ordered
            timeline = self.engine.get_timeline(user_id=user_id, topic_key=topic_key, limit=limit)
            if not timeline:
                return "NO_MEMORY_FOUND: 暂无历史记忆时间线。", []
            lines = [
                f"- [{item['id']} | {item.get('event_time') or item['valid_from'][:10]} | {item['status']}] {item['content']}"
                for item in timeline
            ]
            return "\n".join(lines), []

        if name == "memory_add":
            content = str(args.get("content", "")).strip()
            if not content:
                return "ERROR: content 不能为空。", []
            rec = self.engine.add_manual_memory(
                user_id=user_id,
                content=content,
                topic_key=str(args.get("topic_key", "")),
                event_time=args.get("event_time") or reference_date,
            )
            return f"OK: 已写入长期记忆 {rec.id}: {rec.content}", []

        if name == "memory_forget":
            mid = str(args.get("memory_id", "")).strip()
            rec = self.engine.forget_memory(mid)
            if not rec:
                return f"NOT_FOUND: 未找到记忆 {mid}", []
            return f"OK: 已遗忘记忆 {mid}", []

        return f"ERROR: 未知工具 {name}", []

    def ask(
        self,
        user_id: str,
        question: str,
        reference_date: Optional[str] = None,
    ) -> AnswerResult:
        t0 = time.perf_counter()
        date_prefix = f"[当前日期: {reference_date}] " if reference_date else ""
        init_state: AgenticGraphState = {
            "user_id": user_id,
            "question": question,
            "reference_date": reference_date,
            "messages": [
                {"role": "system", "content": AGENTIC_SYSTEM_PROMPT},
                {"role": "user", "content": f"{date_prefix}{question}"},
            ],
            "step": 0,
            "max_steps": self.max_steps,
            "tool_calls_log": [],
            "collected_hits": [],
            "retrieval_latency_ms": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "final_answer": "",
        }
        out = self._graph.invoke(init_state)
        ans = (out.get("final_answer") or "").strip() or "根据现有长期记忆，未记录相关信息，无法确认。"
        abstain_markers = ("未记录", "没有记录", "未提及", "没有提及", "无法确认", "无相关信息")
        # 去重 collected_hits
        seen = set()
        dedup_hits: List[SearchHit] = []
        for h in out.get("collected_hits") or []:
            if h.record.id not in seen:
                seen.add(h.record.id)
                dedup_hits.append(h)

        return AnswerResult(
            answer=ans,
            abstained=any(m in ans for m in abstain_markers),
            mode="agentic",
            retrieved_hits=dedup_hits,
            tool_calls=out.get("tool_calls_log") or [],
            retrieval_latency_ms=float(out.get("retrieval_latency_ms", 0.0)),
            total_latency_ms=(time.perf_counter() - t0) * 1000.0,
            prompt_tokens=int(out.get("prompt_tokens", 0)),
            completion_tokens=int(out.get("completion_tokens", 0)),
        )
